#include <mpi.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include "problem.h"
#include "gpu_geometry.h"

using Clock = std::chrono::steady_clock;

static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static void cuda_check(cudaError_t error, const char *call) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(error));
}

#define CUDA(call) cuda_check((call), #call)

constexpr int threads = 256;
constexpr int warp = 32;
constexpr int warps = threads / warp;

struct Block {
    int first, count;
};

static Block split_axis(int intervals, int parts, int coord) {
    const int short_count = intervals / parts;
    const int long_start = parts - intervals % parts;
    const int offset = coord * short_count + std::max(0, coord - long_start);
    return Block{offset + 1, short_count + (coord >= long_start) - (coord == parts - 1)};
}

static void choose_dims(int m, int n, int ranks, int dims[2]) {
    double best = 1e100;
    for (int px = 1; px <= ranks; ++px) {
        if (ranks % px) continue;
        const int py = ranks / px;
        if (m / px < 2 || n / py < 2) continue;
        const int xmin = m / px + 1, xmax = xmin + (m % px != 0);
        const int ymin = n / py + 1, ymax = ymin + (n % py != 0);
        if (xmax > 2LL * ymin || ymax > 2LL * xmin) continue;
        const double score = std::fabs(std::log(double(xmax) / ymin))
                           + std::fabs(std::log(double(ymax) / xmin));
        if (score < best) {
            best = score;
            dims[0] = px;
            dims[1] = py;
        }
    }
    if (best == 1e100) throw std::runtime_error("No admissible rectangular decomposition");
}

struct Face {
    int peer, tag, length, from, to, stride, offset;
};

struct Faces {
    Face list[4];
    int count, length;
};

struct Domain {
    Grid grid;
    MPI_Comm comm;
    Block x, y;
    Faces faces{};
    int dims[2], rank, ranks, ld;
    size_t count;
    double ix, iy;

    Domain(int m, int n) : grid(m, n) {
        MPI_Comm_size(MPI_COMM_WORLD, &ranks);
        choose_dims(m, n, ranks, dims);
        int periods[2] = {}, coords[2], peers[4];
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm);
        MPI_Comm_rank(comm, &rank);
        MPI_Cart_coords(comm, rank, 2, coords);
        MPI_Cart_shift(comm, 0, 1, &peers[0], &peers[1]);
        MPI_Cart_shift(comm, 1, 1, &peers[2], &peers[3]);
        x = split_axis(m, dims[0], coords[0]);
        y = split_axis(n, dims[1], coords[1]);
        ld = ((y.count + 2 + warp - 1) / warp) * warp;
        count = size_t(x.count + 2) * ld;
        if (count > INT_MAX) throw std::runtime_error("Local grid exceeds the range of CUDA indices");
        ix = 1.0 / (grid.h1 * grid.h1);
        iy = 1.0 / (grid.h2 * grid.h2);
        add_face(peers[0], 0, y.count, ld + 1, 1, 1);
        add_face(peers[1], 1, y.count, x.count * ld + 1, (x.count + 1) * ld + 1, 1);
        add_face(peers[2], 2, x.count, ld + 1, ld, ld);
        add_face(peers[3], 3, x.count, ld + y.count, ld + y.count + 1, ld);
    }

    ~Domain() { MPI_Comm_free(&comm); }

    void add_face(int peer, int tag, int length, int from, int to, int stride) {
        if (peer == MPI_PROC_NULL) return;
        faces.list[faces.count++] = Face{peer, tag, length, from, to, stride, faces.length};
        faces.length += length;
    }
};

template <class T, bool Pinned = false>
class Buffer {
    T *ptr = nullptr;
public:
    explicit Buffer(size_t count) {
        if (count == 0) return;
        if (Pinned) {
            CUDA(cudaMallocHost(reinterpret_cast<void **>(&ptr), count * sizeof(T)));
        } else {
            CUDA(cudaMalloc(reinterpret_cast<void **>(&ptr), count * sizeof(T)));
        }
    }

    ~Buffer() {
        if (!ptr) return;
        if (Pinned) cudaFreeHost(ptr);
        else cudaFree(ptr);
    }

    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
    T *get() const { return ptr; }
};

class Stream {
    cudaStream_t handle;
public:
    Stream() { CUDA(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
    operator cudaStream_t() const { return handle; }
};

enum Phase {
    ZERO, BUILD, STENCIL, EDGES, UPDATE, DIRECTION, REDUCE, NORM,
    PACK, UNPACK, HALO_D2H, HALO_H2D, SCALAR_D2H, OUTPUT_D2H, HALO_GAP,
    MPI_HALO, MPI_GLOBAL, SOLVE, NPHASE
};

static const char *phase_name[] = {
    "zero_gpu", "coeff_init", "ap_interior", "ap_edges", "update_wr", "update_p",
    "reduce_gpu", "norm_gpu", "pack", "unpack", "halo_d2h", "halo_h2d", "scalar_d2h",
    "output_d2h", "halo_exposed", "mpi_halo", "mpi_global", "compute"
};
static_assert(sizeof(phase_name) / sizeof(phase_name[0]) == NPHASE, "phase names");

class Profile {
    cudaEvent_t starts[MPI_HALO], ends[MPI_HALO];
    bool pending[MPI_HALO] = {};
public:
    double time[NPHASE] = {};

    Profile() {
        for (int phase = 0; phase < MPI_HALO; ++phase) {
            CUDA(cudaEventCreate(&starts[phase]));
            CUDA(cudaEventCreate(&ends[phase]));
        }
    }

    ~Profile() {
        for (int phase = 0; phase < MPI_HALO; ++phase) {
            cudaEventDestroy(starts[phase]);
            cudaEventDestroy(ends[phase]);
        }
    }

    void start(Phase phase, cudaStream_t stream) {
        CUDA(cudaEventRecord(starts[phase], stream));
    }

    void end(Phase phase, cudaStream_t stream) {
        CUDA(cudaEventRecord(ends[phase], stream));
        pending[phase] = true;
    }

    cudaEvent_t ready(Phase phase) const { return ends[phase]; }

    void collect() {
        for (int phase = 0; phase < MPI_HALO; ++phase) {
            if (!pending[phase]) continue;
            float ms;
            CUDA(cudaEventElapsedTime(&ms, starts[phase], ends[phase]));
            time[phase] += ms * 0.001;
            pending[phase] = false;
        }
    }
};

struct Sums {
    double first, second;
};

__device__ inline void save_warp(Sums sum, Sums *output) {
    for (int shift = warp / 2; shift > 0; shift /= 2) {
        sum.first += __shfl_down_sync(0xffffffffu, sum.first, shift);
        sum.second += __shfl_down_sync(0xffffffffu, sum.second, shift);
    }
    if (threadIdx.x % warp == 0)
        output[blockIdx.x * warps + threadIdx.x / warp] = sum;
}

__global__ void fold_warps(const Sums *input, int count, Sums *output) {
    Sums sum{0.0, 0.0};
    for (int k = threadIdx.x; k < count; k += blockDim.x) {
        sum.first += input[k].first;
        sum.second += input[k].second;
    }
    save_warp(sum, output);
}

__global__ void build_fields(int nx, int ny, int ld, int first_x, int first_y, int m, int n,
                             double hx, double hy, double ix, double iy, double penalty,
                             double *d, double *inv, double *r, double *w, double *p, Sums *partials) {
    Sums sum{0.0, 0.0};
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < nx * ny; id += blockDim.x * gridDim.x) {
        const int i = id / ny, j = id % ny;
        const int cell = (i + 1) * ld + j + 1;
        double diagonal, rhs;
        gpu_coeffs(first_x + i, first_y + j, m, n, hx, hy, ix, iy, penalty, diagonal, rhs);
        d[cell] = diagonal;
        inv[cell] = 1.0 / diagonal;
        r[cell] = rhs;
        w[cell] = 0.0;
        p[cell] = rhs * inv[cell];
        sum.first += p[cell] * rhs;
    }
    save_warp(sum, partials);
}

template <bool Unpack>
__global__ void transfer_faces(Faces faces, double *p, double *packed) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= faces.length) return;
    for (int i = 0; i < faces.count; ++i) {
        const Face f = faces.list[i];
        if (id >= f.offset + f.length) continue;
        const int k = id - f.offset;
        if (Unpack) p[f.to + k * f.stride] = packed[id];
        else packed[id] = p[f.from + k * f.stride];
        return;
    }
}

template <bool Edges>
__global__ void apply_operator(int nx, int ny, int ld, int m, int n, int start,
                              double ix, double iy, const double *__restrict__ diagonal,
                              const double *__restrict__ p, double *__restrict__ q, Sums *partials) {
    const int count = Edges ? 2 * ny + 2 * (nx - 2) : m * n;
    Sums sum{0.0, 0.0};
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < count; id += blockDim.x * gridDim.x) {
        int i, j;
        if (!Edges) {
            i = id / n + start;
            j = id % n + start;
        } else if (id < 2 * ny) {
            i = id < ny ? 1 : nx;
            j = id % ny + 1;
        } else {
            const int side = id - 2 * ny;
            i = side / 2 + 2;
            j = side % 2 == 0 ? 1 : ny;
        }
        const int k = i * ld + j;
        const double pk = p[k];
        const double value = diagonal[k] * pk - ix * (p[k - ld] + p[k + ld])
                                             - iy * (p[k - 1] + p[k + 1]);
        q[k] = value;
        sum.first += pk * value;
        sum.second += pk * pk;
    }
    save_warp(sum, partials);
}

__global__ void update_wr(int nx, int ny, int ld, double alpha,
                          const double *__restrict__ inv, const double *__restrict__ p,
                          const double *__restrict__ q, double *__restrict__ r, double *__restrict__ w,
                          Sums *partials) {
    Sums sum{0.0, 0.0};
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < nx * ny; id += blockDim.x * gridDim.x) {
        const int k = (id / ny + 1) * ld + id % ny + 1;
        const double residual = r[k] - alpha * q[k];
        w[k] += alpha * p[k];
        r[k] = residual;
        sum.first += residual * residual * inv[k];
    }
    save_warp(sum, partials);
}

__global__ void update_direction(int nx, int ny, int ld, double beta,
                                 const double *__restrict__ inv, const double *__restrict__ r,
                                 double *__restrict__ p) {
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < nx * ny; id += blockDim.x * gridDim.x) {
        const int k = (id / ny + 1) * ld + id % ny + 1;
        p[k] = r[k] * inv[k] + beta * p[k];
    }
}

__global__ void solution_norm(int nx, int ny, int ld, const double *w, Sums *partials) {
    Sums sum{0.0, 0.0};
    for (int id = blockIdx.x * blockDim.x + threadIdx.x; id < nx * ny; id += blockDim.x * gridDim.x) {
        const double value = w[(id / ny + 1) * ld + id % ny + 1];
        sum.first += value * value;
    }
    save_warp(sum, partials);
}

static int blocks_for(int elements, int cap) {
    return std::min(cap, 1 + (elements - 1) / threads);
}

class Solver {
    const Domain &s;
    Profile &profile;
    const int nx, ny, blocks, edge_blocks;
    const bool overlap;
    Stream compute, halo;
    Buffer<double> d, inv, r, w, p, q;
    Buffer<Sums> partial, reduced;
    Buffer<Sums, true> host_sums;
    Buffer<double> send, recv;
    Buffer<double, true> host_send, host_recv;
    MPI_Request requests[8];

    Sums reduce(int count) {
        profile.start(REDUCE, compute);
        fold_warps<<<1, threads, 0, compute>>>(partial.get(), count, reduced.get());
        profile.end(REDUCE, compute);
        profile.start(SCALAR_D2H, compute);
        CUDA(cudaMemcpyAsync(host_sums.get(), reduced.get(), warps * sizeof(Sums),
                             cudaMemcpyDeviceToHost, compute));
        profile.end(SCALAR_D2H, compute);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(compute));
        profile.collect();
        double local[2] = {0.0, 0.0}, global[2];
        for (int i = 0; i < warps; ++i) {
            local[0] += host_sums.get()[i].first;
            local[1] += host_sums.get()[i].second;
        }
        const auto start = Clock::now();
        MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, s.comm);
        profile.time[MPI_GLOBAL] += seconds(start);
        return Sums{global[0], global[1]};
    }

    void start_halo() {
        const auto start = Clock::now();
        for (int i = 0; i < s.faces.count; ++i) {
            const Face &f = s.faces.list[i];
            MPI_Irecv(host_recv.get() + f.offset, f.length, MPI_DOUBLE, f.peer, f.tag ^ 1,
                      s.comm, &requests[i]);
        }
        profile.time[MPI_HALO] += seconds(start);
        const int count = s.faces.length;
        profile.start(PACK, halo);
        transfer_faces<false><<<blocks_for(count, INT_MAX), threads, 0, halo>>>(s.faces, p.get(), send.get());
        profile.end(PACK, halo);
        profile.start(HALO_D2H, halo);
        CUDA(cudaMemcpyAsync(host_send.get(), send.get(), count * sizeof(double),
                             cudaMemcpyDeviceToHost, halo));
        profile.end(HALO_D2H, halo);
    }

    void finish_halo() {
        CUDA(cudaEventSynchronize(profile.ready(HALO_D2H)));
        const auto start = Clock::now();
        for (int i = 0; i < s.faces.count; ++i) {
            const Face &f = s.faces.list[i];
            MPI_Isend(host_send.get() + f.offset, f.length, MPI_DOUBLE, f.peer, f.tag, s.comm,
                      &requests[s.faces.count + i]);
        }
        MPI_Waitall(2 * s.faces.count, requests, MPI_STATUSES_IGNORE);
        profile.time[MPI_HALO] += seconds(start);
        const int count = s.faces.length;
        profile.start(HALO_H2D, halo);
        CUDA(cudaMemcpyAsync(recv.get(), host_recv.get(), count * sizeof(double),
                             cudaMemcpyHostToDevice, halo));
        profile.end(HALO_H2D, halo);
        profile.start(UNPACK, halo);
        transfer_faces<true><<<blocks_for(count, INT_MAX), threads, 0, halo>>>(s.faces, p.get(), recv.get());
        profile.end(UNPACK, halo);
        CUDA(cudaStreamWaitEvent(compute, profile.ready(UNPACK), 0));
        profile.end(HALO_GAP, compute);
    }

    Sums apply() {
        if (s.faces.count > 0) start_halo();
        if (overlap) {
            profile.start(STENCIL, compute);
            apply_operator<false><<<blocks, threads, 0, compute>>>(
                nx, ny, s.ld, nx - 2, ny - 2, 2, s.ix, s.iy, d.get(), p.get(), q.get(), partial.get());
            profile.end(STENCIL, compute);
        }
        if (s.faces.count > 0) {
            profile.start(HALO_GAP, compute);
            finish_halo();
        }
        if (overlap) {
            profile.start(EDGES, compute);
            apply_operator<true><<<edge_blocks, threads, 0, compute>>>(
                nx, ny, s.ld, 0, 0, 0, s.ix, s.iy, d.get(), p.get(), q.get(), partial.get() + blocks * warps);
            profile.end(EDGES, compute);
        } else {
            profile.start(STENCIL, compute);
            apply_operator<false><<<blocks, threads, 0, compute>>>(
                nx, ny, s.ld, nx, ny, 1, s.ix, s.iy, d.get(), p.get(), q.get(), partial.get());
            profile.end(STENCIL, compute);
        }
        return reduce((blocks + (overlap ? edge_blocks : 0)) * warps);
    }

public:
    Solver(const Domain &domain, int cap, Profile &profile_)
        : s(domain), profile(profile_), nx(s.x.count), ny(s.y.count), blocks(blocks_for(nx * ny, cap)),
          edge_blocks(blocks_for(2 * nx + 2 * ny, cap)), overlap(s.faces.count > 0 && nx > 2 && ny > 2),
          d(s.count), inv(s.count), r(s.count), w(s.count), p(s.count), q(s.count),
          partial((blocks + edge_blocks) * warps), reduced(warps), host_sums(warps),
          send(s.faces.length), recv(s.faces.length), host_send(s.faces.length), host_recv(s.faces.length) {}

    Result solve(double delta, int budget) {
        profile.start(ZERO, compute);
        CUDA(cudaMemsetAsync(p.get(), 0, s.count * sizeof(double), compute));
        profile.end(ZERO, compute);
        profile.start(BUILD, compute);
        build_fields<<<blocks, threads, 0, compute>>>(nx, ny, s.ld, s.x.first, s.y.first, s.grid.M, s.grid.N,
            s.grid.h1, s.grid.h2, s.ix, s.iy, 1.0 / (s.grid.eps * s.grid.eps),
            d.get(), inv.get(), r.get(), w.get(), p.get(), partial.get());
        profile.end(BUILD, compute);
        double zr = reduce(blocks * warps).first;
        if (zr == 0.0) return Result{0, 0.0};

        Result result{0, 0.0};
        const int limit = budget > 0 ? budget : (s.grid.M - 1) * (s.grid.N - 1);
        for (int it = 0; it < limit; ++it) {
            const auto scalars = apply();
            if (!(scalars.first > 0.0) || !std::isfinite(scalars.first))
                throw std::runtime_error("CG lost positive definiteness");
            const double alpha = zr / scalars.first;
            profile.start(UPDATE, compute);
            update_wr<<<blocks, threads, 0, compute>>>(
                nx, ny, s.ld, alpha, inv.get(), p.get(), q.get(), r.get(), w.get(), partial.get());
            profile.end(UPDATE, compute);
            const double new_zr = reduce(blocks * warps).first;
            const double diff = std::fabs(alpha) * std::sqrt(scalars.second * s.grid.h1 * s.grid.h2);
            if (!std::isfinite(diff) || !std::isfinite(new_zr)) throw std::runtime_error("Nonfinite iteration");
            result = Result{it + 1, diff};
            if ((budget == 0 && diff < delta) || new_zr == 0.0 || it + 1 == limit) break;
            profile.start(DIRECTION, compute);
            update_direction<<<blocks, threads, 0, compute>>>(nx, ny, s.ld, new_zr / zr, inv.get(), r.get(), p.get());
            profile.end(DIRECTION, compute);
            CUDA(cudaGetLastError());
            if (s.faces.count > 0)
                CUDA(cudaStreamWaitEvent(halo, profile.ready(DIRECTION), 0));
            zr = new_zr;
        }
        return result;
    }

    double norm() {
        profile.start(NORM, compute);
        solution_norm<<<blocks, threads, 0, compute>>>(nx, ny, s.ld, w.get(), partial.get());
        profile.end(NORM, compute);
        return std::sqrt(reduce(blocks * warps).first * s.grid.h1 * s.grid.h2);
    }

    void save(const char *path) {
        const Grid &g = s.grid;
        const int limit = 4000000;
        if (1LL * (g.M - 1) * (g.N - 1) > limit)
            throw std::runtime_error("Solution export is intended for grids with up to 4000000 internal nodes");
        Buffer<double, true> local(size_t(nx) * ny);
        profile.start(OUTPUT_D2H, compute);
        CUDA(cudaMemcpy2DAsync(local.get(), ny * sizeof(double), w.get() + s.ld + 1, s.ld * sizeof(double),
                               ny * sizeof(double), nx, cudaMemcpyDeviceToHost, compute));
        profile.end(OUTPUT_D2H, compute);
        CUDA(cudaStreamSynchronize(compute));
        profile.collect();
        if (s.rank != 0) {
            MPI_Send(local.get(), nx * ny, MPI_DOUBLE, 0, 10, s.comm);
            return;
        }
        System output(g);
        std::vector<double> received;
        for (int rank = 0; rank < s.ranks; ++rank) {
            int coord[2];
            MPI_Cart_coords(s.comm, rank, 2, coord);
            const Block x = split_axis(g.M, s.dims[0], coord[0]);
            const Block y = split_axis(g.N, s.dims[1], coord[1]);
            if (rank > 0) {
                received.resize(size_t(x.count) * y.count);
                MPI_Recv(received.data(), int(received.size()), MPI_DOUBLE, rank, 10, s.comm, MPI_STATUS_IGNORE);
            }
            const double *data = rank == 0 ? local.get() : received.data();
            for (int i = 0; i < x.count; ++i)
                std::copy_n(data + i * y.count, y.count,
                            output.B.get() + (x.first + i) * output.ld + y.first);
        }
        if (!write_solution(path, output, output.B.get())) throw std::runtime_error("Could not save solution");
    }
};

static long positive(const char *value, long upper) {
    errno = 0;
    char *end;
    const long number = std::strtol(value, &end, 10);
    if (errno || end == value || *end || number < 1 || number > upper)
        throw std::runtime_error(std::string("Invalid integer: ") + value);
    return number;
}

static int select_device() {
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local);
    int local_rank, local_count, visible;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_count);
    CUDA(cudaGetDeviceCount(&visible));
    if (visible == 0 || (visible != 1 && local_count > visible))
        throw std::runtime_error("One visible GPU per local rank is required");
    const int device = visible == 1 ? 0 : local_rank;
    CUDA(cudaSetDevice(device));
    char id[32] = {};
    CUDA(cudaDeviceGetPCIBusId(id, sizeof id, device));
    std::vector<char> all_ids(local_count * sizeof id);
    MPI_Allgather(id, sizeof id, MPI_CHAR, all_ids.data(), sizeof id, MPI_CHAR, local);
    for (int i = 0; i < local_count; ++i)
        if (i != local_rank && std::string(id) == all_ids.data() + i * sizeof id)
            throw std::runtime_error("Several MPI ranks selected the same physical GPU");
    MPI_Comm_free(&local);
    return device;
}

int main(int argc, char **argv) {
    const auto begin = Clock::now();
    MPI_Init(&argc, &argv);
    const double mpi_init = seconds(begin);
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        if (argc < 3 || argc > 5)
            throw std::runtime_error("Usage: main_gpu M N [delta [out_file]]; HPC_STEPS=N for fixed iterations");
        const int m = positive(argv[1], INT_MAX - 64), n = positive(argv[2], INT_MAX - 64);
        if (m < 2 || n < 2 || 1LL * (m - 1) * (n - 1) > INT_MAX - (1 << 22))
            throw std::runtime_error("Grid must contain at least one interior node and fit signed CUDA indices");
        char *end = nullptr;
        const double delta = argc >= 4 ? std::strtod(argv[3], &end) : 1e-6;
        if ((end && (end == argv[3] || *end)) || !std::isfinite(delta) || delta <= 0.0)
            throw std::runtime_error("Delta must be finite and positive");
        const char *steps = std::getenv("HPC_STEPS");
        const int budget = steps ? positive(steps, (m - 1) * (n - 1)) : 0;
        Clock::time_point teardown;
        {
            Domain system(m, n);
            const int device = select_device();
            cudaDeviceProp properties;
            CUDA(cudaGetDeviceProperties(&properties, device));
            CUDA(cudaFree(nullptr));
            size_t free_before, total_memory;
            CUDA(cudaMemGetInfo(&free_before, &total_memory));
            const size_t field_bytes = 6 * system.count * sizeof(double);
            if (field_bytes > free_before) throw std::runtime_error("Grid exceeds available device memory");
            Profile profile;
            teardown = [&]() {
                Solver solver(system, properties.multiProcessorCount * 24, profile);
                char host[MPI_MAX_PROCESSOR_NAME];
                int host_length;
                MPI_Get_processor_name(host, &host_length);
                std::printf("DEVICE rank=%d host=%s device=%d cc=%d.%d field_bytes=%zu free_bytes=%zu total_bytes=%zu\n",
                            rank, host, device, properties.major, properties.minor, field_bytes, free_before, total_memory);
                const double init = seconds(begin);
                MPI_Barrier(system.comm);
                const auto start = Clock::now();
                const Result result = solver.solve(delta, budget);
                profile.time[SOLVE] = seconds(start);
                const double norm = solver.norm();
                if (argc == 5) solver.save(argv[4]);
                double phases[NPHASE], max_init;
                MPI_Reduce(profile.time, phases, NPHASE, MPI_DOUBLE, MPI_MAX, 0, system.comm);
                MPI_Reduce(&init, &max_init, 1, MPI_DOUBLE, MPI_MAX, 0, system.comm);
                if (rank == 0) {
                    std::printf("RESULT mode=gpu ranks=%d M=%d N=%d iters=%d time=%.9f diff=%.6e norm=%.12e\n",
                                system.ranks, m, n, result.iters, phases[SOLVE], result.diff, norm);
                    std::printf("PROFILE mode=gpu init=%.9f", max_init);
                    for (int phase = 0; phase < NPHASE; ++phase)
                        std::printf(" %s=%.9f", phase_name[phase], phases[phase]);
                    std::printf("\n");
                }
                return Clock::now();
            }();
        }
        MPI_Finalize();
        std::printf("TOTAL mode=gpu rank=%d mpi_init=%.9f finish=%.9f wall=%.9f\n",
                    rank, mpi_init, seconds(teardown), seconds(begin));
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "Rank %d: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}

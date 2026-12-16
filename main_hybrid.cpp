#include <mpi.h>
#include <omp.h>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <vector>
#include "problem.h"

struct Block {
    int first, count;
};

static Block split_axis(int intervals, int parts, int coord) {
    int remainder = intervals % parts;
    int length = intervals / parts + (coord >= parts - remainder);
    int offset = coord * (intervals / parts) + std::max(0, coord - (parts - remainder));
    return Block{offset + 1, length - (coord == parts - 1)};
}

static void choose_dims(int M, int N, int size, int dims[2]) {
    double best = 1e100;
    for (int px = 1; px <= size; ++px) {
        if (size % px) continue;
        int py = size / px;
        if (M / px < 2 || N / py < 2) continue;
        int xmin = M / px + 1, xmax = xmin + (M % px != 0);
        int ymin = N / py + 1, ymax = ymin + (N % py != 0);
        if (xmax > 2LL * ymin || ymax > 2LL * xmin) continue;
        double score = std::fabs(std::log((double)xmax / ymin))
                     + std::fabs(std::log((double)ymax / xmin));
        if (score < best) { best = score; dims[0] = px; dims[1] = py; }
    }
    if (best == 1e100)
        throw std::runtime_error("No nonempty rectangular decomposition with domain aspect ratio in [1/2, 2]; change grid or process count");
}

struct LocalSystem {
    Grid g;
    MPI_Comm comm;
    MPI_Datatype column;
    int rank, size, dims[2], coords[2], left, right, down, up;
    Block x, y;
    int nx, ny, ld;
    size_t n;
    double ih1, ih2, hh, diag_const, inv_const;
    std::vector<int> first_variable;
    Field D, iD, B;

    explicit LocalSystem(const Grid &grid) : g(grid) {
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        choose_dims(g.M, g.N, size, dims);
        int periods[2] = {0, 0};
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm);
        MPI_Comm_rank(comm, &rank);
        MPI_Cart_coords(comm, rank, 2, coords);
        MPI_Cart_shift(comm, 0, 1, &left, &right);
        MPI_Cart_shift(comm, 1, 1, &down, &up);
        x = split_axis(g.M, dims[0], coords[0]);
        y = split_axis(g.N, dims[1], coords[1]);
        nx = x.count; ny = y.count; ld = ny + 2;
        n = (size_t)(nx + 2) * ld;
        ih1 = 1.0 / (g.h1 * g.h1); ih2 = 1.0 / (g.h2 * g.h2); hh = g.h1 * g.h2;
        diag_const = 2.0 * ih1 + 2.0 * ih2;
        inv_const = 1.0 / diag_const;
        first_variable.assign(nx + 1, ny + 1);
        D.reset(new double[n]); iD.reset(new double[n]); B.reset(new double[n]);
        MPI_Type_vector(nx, 1, ld, MPI_DOUBLE, &column);
        MPI_Type_commit(&column);
    }

    ~LocalSystem() {
        MPI_Type_free(&column);
        MPI_Comm_free(&comm);
    }
};

static void build_system(LocalSystem &s) {
#pragma omp parallel for schedule(static)
    for (int i = 1; i <= s.nx; ++i)
        for (int j = 1; j <= s.ny; ++j) {
            size_t k = (size_t)i * s.ld + j;
            coeffs(s.g, s.x.first + i - 1, s.y.first + j - 1, s.D[k], s.B[k]);
            s.iD[k] = 1.0 / s.D[k];
            if (s.D[k] != s.diag_const && j < s.first_variable[i]) s.first_variable[i] = j;
        }
}

static double global_sum(const LocalSystem &s, double value) {
    double sum;
    MPI_Allreduce(&value, &sum, 1, MPI_DOUBLE, MPI_SUM, s.comm);
    return sum;
}

static void start_halo(const LocalSystem &s, double *p, MPI_Request requests[8]) {
    double *first_row = p + s.ld + 1;
    double *last_row = p + (size_t)s.nx * s.ld + 1;
    MPI_Irecv(last_row + s.ld, s.ny, MPI_DOUBLE, s.right, 0, s.comm, &requests[0]);
    MPI_Irecv(p + 1, s.ny, MPI_DOUBLE, s.left, 1, s.comm, &requests[1]);
    MPI_Irecv(first_row + s.ny, 1, s.column, s.up, 2, s.comm, &requests[2]);
    MPI_Irecv(first_row - 1, 1, s.column, s.down, 3, s.comm, &requests[3]);
    MPI_Isend(first_row, s.ny, MPI_DOUBLE, s.left, 0, s.comm, &requests[4]);
    MPI_Isend(last_row, s.ny, MPI_DOUBLE, s.right, 1, s.comm, &requests[5]);
    MPI_Isend(first_row, 1, s.column, s.down, 2, s.comm, &requests[6]);
    MPI_Isend(first_row + s.ny - 1, 1, s.column, s.up, 3, s.comm, &requests[7]);
}

template<bool Constant>
static void apply_row(const double *__restrict p, double *__restrict q,
                      const double *__restrict diag, double diag_const, size_t ld,
                      double ih1, double ih2, int begin, int end, double &pq, double &pp) {
    double local_pq = 0.0, local_pp = 0.0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
    for (int j = begin; j < end; ++j) {
        size_t k = ld + j;
        double v = p[k];
        double d = Constant ? diag_const : diag[j];
        double av = d * v - ih1 * (p[k + ld] + p[k - ld])
                          - ih2 * (p[k + 1] + p[k - 1]);
        q[j] = av;
        local_pq += v * av;
        local_pp += v * v;
    }
    pq += local_pq;
    pp += local_pp;
}

template<bool Constant>
static double update_row(double alpha, const double *__restrict p, const double *__restrict q,
                         double *__restrict w, double *__restrict r,
                         const double *__restrict inv_diag, double inv_const, int begin, int end) {
    double zr = 0.0;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
    for (int j = begin; j < end; ++j) {
        w[j] += alpha * p[j];
        double v = r[j] - alpha * q[j];
        r[j] = v;
        zr += v * v * (Constant ? inv_const : inv_diag[j]);
    }
    return zr;
}

struct DotProducts {
    double pq, pp, zr;
    double padding[29];
};

static void apply_columns(const LocalSystem &s, const double *p, double *q,
                          int i, int begin, int end, double &pq, double &pp) {
    const size_t row = (size_t)i * s.ld;
    const int mid = std::max(begin, std::min(end, s.first_variable[i]));
    const double *prev = p + row - s.ld;
    apply_row<true>(prev, q + row, nullptr, s.diag_const, s.ld, s.ih1, s.ih2,
                    begin, mid, pq, pp);
    apply_row<false>(prev, q + row, s.D.get() + row, 0.0, s.ld, s.ih1, s.ih2,
                     mid, end, pq, pp);
}

static Result solve_cg(const LocalSystem &s, double delta, double *__restrict w,
                       double *__restrict r, double *__restrict p, double *__restrict q,
                       int &threads) {
    const int limit = (s.g.M - 1) * (s.g.N - 1);
    const int fixed = fixed_benchmark_steps(limit);
    const int maxit = fixed ? fixed : limit;
    const double *__restrict inv_diag = s.iD.get();
    const double *__restrict rhs = s.B.get();
    const bool exchange = (s.size > 1);
    std::vector<DotProducts> partial(omp_get_max_threads());
    double zr = 0.0, alpha = 0.0, beta = 0.0, pp_global = 0.0;
    Result result{0, 0.0};
    bool done = false;
    const char *error = nullptr;

#pragma omp parallel
    {
        const int tid = omp_get_thread_num(), nt = omp_get_num_threads();
        const int first = 1 + (s.nx / nt) * tid + std::min(tid, s.nx % nt);
        const int last = first + s.nx / nt + (tid < s.nx % nt);
        DotProducts &mine = partial[tid];
        double local_zr = 0.0;
        for (int i = first; i < last; ++i)
            for (int j = 1; j <= s.ny; ++j) {
                size_t k = (size_t)i * s.ld + j;
                r[k] = rhs[k];
                p[k] = r[k] * inv_diag[k];
                local_zr += r[k] * p[k];
            }
        mine.zr = local_zr;
#pragma omp barrier
#pragma omp master
        {
            threads = nt;
            double sum = 0.0;
            for (int t = 0; t < nt; ++t) sum += partial[t].zr;
            zr = global_sum(s, sum);
            done = zr == 0.0;
        }
#pragma omp barrier

        for (int it = 0; it < maxit && !done; ++it) {
            double pq = 0.0, pp = 0.0;
            if (exchange) {
                MPI_Request requests[8];
#pragma omp master
                start_halo(s, p, requests);
                for (int i = std::max(2, first); i < std::min(s.nx, last); ++i) {
                    if (s.ny > 2) apply_columns(s, p, q, i, 2, s.ny, pq, pp);
                }
#pragma omp master
                MPI_Waitall(8, requests, MPI_STATUSES_IGNORE);
#pragma omp barrier
                for (int i = first; i < last; ++i) {
                    if (i == 1 || i == s.nx || s.ny <= 2) {
                        apply_columns(s, p, q, i, 1, s.ny + 1, pq, pp);
                    } else {
                        apply_columns(s, p, q, i, 1, 2, pq, pp);
                        apply_columns(s, p, q, i, s.ny, s.ny + 1, pq, pp);
                    }
                }
            } else {
                for (int i = first; i < last; ++i)
                    apply_columns(s, p, q, i, 1, s.ny + 1, pq, pp);
            }
            mine.pq = pq;
            mine.pp = pp;
#pragma omp barrier
#pragma omp master
            {
                double local[2] = {0.0, 0.0}, global[2];
                for (int t = 0; t < nt; ++t) {
                    local[0] += partial[t].pq;
                    local[1] += partial[t].pp;
                }
                MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, s.comm);
                if (!(global[0] > 0.0) || !std::isfinite(global[0]) || !std::isfinite(zr)) {
                    error = "CG breakdown: invalid scalar product";
                    done = true;
                } else {
                    alpha = zr / global[0];
                    pp_global = global[1];
                }
            }
#pragma omp barrier
            if (done) break;

            local_zr = 0.0;
            for (int i = first; i < last; ++i) {
                size_t row = (size_t)i * s.ld;
                int mid = s.first_variable[i];
                local_zr += update_row<true>(alpha, p + row, q + row, w + row, r + row,
                                             nullptr, s.inv_const, 1, mid);
                local_zr += update_row<false>(alpha, p + row, q + row, w + row, r + row,
                                              inv_diag + row, 0.0, mid, s.ny + 1);
            }
            mine.zr = local_zr;
#pragma omp barrier
#pragma omp master
            {
                double sum = 0.0;
                for (int t = 0; t < nt; ++t) sum += partial[t].zr;
                double zr_new = global_sum(s, sum);
                double diff = std::fabs(alpha) * std::sqrt(pp_global * s.hh);
                if (!std::isfinite(diff) || !std::isfinite(zr_new)) {
                    error = "CG breakdown: non-finite iterate";
                    done = true;
                } else if ((fixed ? it + 1 == maxit : diff < delta) || zr_new == 0.0) {
                    result = Result{it + 1, diff};
                    done = true;
                } else {
                    beta = zr_new / zr;
                    zr = zr_new;
                }
            }
#pragma omp barrier
            if (done) break;

            for (int i = first; i < last; ++i) {
                size_t row = (size_t)i * s.ld;
                int mid = s.first_variable[i];
                for (int j = 1; j < mid; ++j) {
                    size_t k = row + j;
                    p[k] = r[k] * s.inv_const + beta * p[k];
                }
                for (int j = mid; j <= s.ny; ++j) {
                    size_t k = row + j;
                    p[k] = r[k] * inv_diag[k] + beta * p[k];
                }
            }
#pragma omp barrier
        }
    }
    if (error) throw std::runtime_error(error);
    if (!done) throw std::runtime_error("CG did not converge within the number of unknowns");
    return result;
}

static double norm_E(const LocalSystem &s, const double *w) {
    double sum = 0.0;
#pragma omp parallel for schedule(static) reduction(+:sum)
    for (int i = 1; i <= s.nx; ++i)
        for (int j = 1; j <= s.ny; ++j) {
            double v = w[(size_t)i * s.ld + j]; sum += v * v;
        }
    return std::sqrt(global_sum(s, sum) * s.hh);
}

static bool save_solution(const char *path, const LocalSystem &s, const double *w) {
    std::vector<double> packed((size_t)s.nx * s.ny);
    for (int i = 0; i < s.nx; ++i)
        std::copy(w + (size_t)(i + 1) * s.ld + 1,
                  w + (size_t)(i + 1) * s.ld + s.ny + 1, packed.data() + (size_t)i * s.ny);
    std::vector<double> full;
    if (s.rank == 0) {
        full.resize((size_t)(s.g.M - 1) * (s.g.N - 1));
        for (int rank = 0; rank < s.size; ++rank) {
            int coords[2];
            MPI_Cart_coords(s.comm, rank, 2, coords);
            Block x = split_axis(s.g.M, s.dims[0], coords[0]);
            Block y = split_axis(s.g.N, s.dims[1], coords[1]);
            if (rank != 0) {
                packed.resize((size_t)x.count * y.count);
                MPI_Recv(packed.data(), (int)packed.size(), MPI_DOUBLE, rank, 4, s.comm, MPI_STATUS_IGNORE);
            }
            for (int i = 0; i < x.count; ++i)
                std::copy(packed.data() + (size_t)i * y.count,
                          packed.data() + (size_t)(i + 1) * y.count,
                          full.data() + (size_t)(x.first + i - 1) * (s.g.N - 1) + y.first - 1);
        }
    } else {
        MPI_Send(packed.data(), (int)packed.size(), MPI_DOUBLE, 0, 4, s.comm);
    }
    int ok = 1;
    if (s.rank == 0) {
        FILE *fp = std::fopen(path, "w");
        if (!fp) { std::perror(path); ok = 0; }
        else {
            for (int i = 0; i <= s.g.M; ++i) {
                for (int j = 0; j <= s.g.N; ++j) {
                    bool edge = i == 0 || i == s.g.M || j == 0 || j == s.g.N;
                    double v = edge ? v0(s.g.x(i), s.g.y(j))
                                    : full[(size_t)(i - 1) * (s.g.N - 1) + j - 1];
                    if (std::fprintf(fp, "%.6f %.6f %.10e\n", s.g.x(i), s.g.y(j), v) < 0) ok = 0;
                }
                if (std::fprintf(fp, "\n") < 0) ok = 0;
            }
            if (std::fclose(fp) != 0) ok = 0;
            if (!ok) std::fprintf(stderr, "Cannot write solution: %s\n", path);
        }
    }
    MPI_Bcast(&ok, 1, MPI_INT, 0, s.comm);
    return ok != 0;
}

static int parse_size(const char *text) {
    char *end;
    errno = 0;
    long value = std::strtol(text, &end, 10);
    if (errno || end == text || *end || value < 2 || value > INT_MAX - 2)
        throw std::runtime_error("M and N must be integers >= 2 within the supported range");
    return (int)value;
}

static int run(int argc, char **argv) {
    if (argc < 3 || argc > 5) throw std::runtime_error("Usage: OMP_NUM_THREADS=T main_hybrid M N [delta] [out_file]");
    int M = parse_size(argv[1]), N = parse_size(argv[2]);
    if ((long long)(M - 1) * (N - 1) > INT_MAX)
        throw std::runtime_error("Too many unknowns for MPI integer counts");
    double delta = 1e-6;
    if (argc > 3) {
        char *end;
        errno = 0;
        delta = std::strtod(argv[3], &end);
        if (errno || end == argv[3] || *end || !std::isfinite(delta) || delta <= 0.0)
            throw std::runtime_error("delta must be finite and positive");
    }
    if (!std::getenv("OMP_NUM_THREADS")) omp_set_num_threads(1);
    omp_set_dynamic(0);
    LocalSystem s{Grid(M, N)};
    Field w(new double[s.n]), r(new double[s.n]), p(new double[s.n]), q(new double[s.n]);
#pragma omp parallel for schedule(static)
    for (int i = 0; i <= s.nx + 1; ++i) {
        size_t row = (size_t)i * s.ld;
        std::fill_n(w.get() + row, s.ld, 0.0);
        std::fill_n(p.get() + row, s.ld, 0.0);
    }

    int threads = 0;
    MPI_Barrier(s.comm);
    double t0 = MPI_Wtime();
    build_system(s);
    Result res = solve_cg(s, delta, w.get(), r.get(), p.get(), q.get(), threads);
    double elapsed = MPI_Wtime() - t0, time;
    MPI_Reduce(&elapsed, &time, 1, MPI_DOUBLE, MPI_MAX, 0, s.comm);
    int min_threads, max_threads;
    MPI_Allreduce(&threads, &min_threads, 1, MPI_INT, MPI_MIN, s.comm);
    MPI_Allreduce(&threads, &max_threads, 1, MPI_INT, MPI_MAX, s.comm);
    if (min_threads != max_threads)
        throw std::runtime_error("OpenMP team sizes differ between MPI ranks");
    double norm = norm_E(s, w.get());
    if (s.rank == 0)
        std::printf("RESULT mode=hybrid processes=%d threads=%d dims=%dx%d M=%d N=%d "
                    "iters=%d time=%.6f diff=%.3e norm=%.10e\n",
                    s.size, threads, s.dims[0], s.dims[1], M, N, res.iters, time, res.diff, norm);
    return argc > 4 && !save_solution(argv[4], s, w.get()) ? 1 : 0;
}

int main(int argc, char **argv) {
    int thread_support;
    if (MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &thread_support) != MPI_SUCCESS) {
        std::fprintf(stderr, "MPI initialization failed\n");
        return 1;
    }
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (thread_support < MPI_THREAD_FUNNELED) {
        if (rank == 0) std::fprintf(stderr, "MPI_THREAD_FUNNELED is unavailable\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    int status = 0;
    try { status = run(argc, argv); }
    catch (const std::exception &e) {
        std::fprintf(stderr, "Rank %d: %s\n", rank, e.what());
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return status;
}

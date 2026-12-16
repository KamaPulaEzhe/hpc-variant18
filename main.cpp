#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include "problem.h"

using namespace std;

static Field new_field(const System &s) {
    Field a(new double[s.n]);
    double *x = a.get();
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    for (int j = 0; j <= N; ++j) x[j] = x[M * ld + j] = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 0; j <= N; ++j) x[i * ld + j] = 0.0;
    return a;
}

static void build_system(System &s) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    double *D = s.D.get(), *iD = s.iD.get(), *B = s.B.get();
    for (int j = 0; j <= N; ++j) D[j] = iD[j] = B[j] = D[M * ld + j] = iD[M * ld + j] = B[M * ld + j] = 0.0;
    for (int i = 1; i < M; ++i) {
        D[i * ld] = iD[i * ld] = B[i * ld] = D[i * ld + N] = iD[i * ld + N] = B[i * ld + N] = 0.0;
        for (int j = 1; j < N; ++j) {
            int k = i * ld + j;
            coeffs(s.g, i, j, D[k], B[k]);
            iD[k] = 1.0 / D[k];
        }
    }
}

static void init_cg(const System &s, double *r, double *p, double *zr) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    const double *iD = s.iD.get(), *B = s.B.get();
    double a = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            int k = i * ld + j;
            r[k] = B[k]; p[k] = r[k] * iD[k]; a += p[k] * r[k];
        }
    *zr += a;
}

static void apply_A(const System &s, const double *p, double *q, double *pq, double *pp) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    const double ih1 = s.ih1, ih2 = s.ih2;
    const double *D = s.D.get();
    double a = 0.0, b = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            int k = i * ld + j;
            q[k] = D[k] * p[k] - ih1 * (p[k + ld] + p[k - ld]) - ih2 * (p[k + 1] + p[k - 1]);
            a += p[k] * q[k]; b += p[k] * p[k];
        }
    *pq += a;
    *pp += b;
}

static void update(const System &s, double alpha, const double *p, const double *q,
                   double *w, double *r, double *zr) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    const double *iD = s.iD.get();
    double a = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            int k = i * ld + j;
            w[k] += alpha * p[k];
            r[k] -= alpha * q[k];
            a += r[k] * r[k] * iD[k];
        }
    *zr += a;
}

static void update_p(const System &s, double beta, const double *r, double *p) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    const double *iD = s.iD.get();
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) { int k = i * ld + j; p[k] = r[k] * iD[k] + beta * p[k]; }
}

struct CpuProfile {
    typedef chrono::steady_clock Clock;
    enum Phase { INIT_CG, APPLY, UPDATE, DIRECTION, NORM, SAVE, COUNT };
    double elapsed[COUNT] = {};

    static Clock::time_point start() {
#ifdef HPC_GPU_BENCH
        return Clock::now();
#else
        return Clock::time_point();
#endif
    }

    void stop(Phase phase, Clock::time_point begin) {
#ifdef HPC_GPU_BENCH
        elapsed[phase] += chrono::duration<double>(Clock::now() - begin).count();
#else
        (void)phase;
        (void)begin;
#endif
    }
};

static Result solve_cg(const System &s, double delta, double *w, double *r, double *p, double *q,
                       CpuProfile &profile) {
    const int limit = (s.g.M - 1) * (s.g.N - 1);
    const int fixed = fixed_benchmark_steps(limit);
    const int maxit = fixed ? fixed : limit;
    double zr = 0.0, pq = 0.0, pp = 0.0, zr_new = 0.0;
    Result res = {0, 0.0};

    auto t0 = CpuProfile::start();
    init_cg(s, r, p, &zr);
    profile.stop(CpuProfile::INIT_CG, t0);
    double zr_t = zr, diff = 0.0;
    int it;
    for (it = 1; it <= maxit; ++it) {
        pq = 0.0; pp = 0.0; zr_new = 0.0;
        t0 = CpuProfile::start();
        apply_A(s, p, q, &pq, &pp);
        profile.stop(CpuProfile::APPLY, t0);
        double alpha = zr_t / pq;
        t0 = CpuProfile::start();
        update(s, alpha, p, q, w, r, &zr_new);
        profile.stop(CpuProfile::UPDATE, t0);
        diff = fabs(alpha) * sqrt(pp * s.hh);
        if (fixed ? it == maxit : diff < delta) break;
        double beta = zr_new / zr_t;
        zr_t = zr_new;
        t0 = CpuProfile::start();
        update_p(s, beta, r, p);
        profile.stop(CpuProfile::DIRECTION, t0);
    }
    res.iters = (it > maxit) ? maxit : it;
    res.diff = diff;
    return res;
}

static double norm_E(const System &s, const double *w) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    double sum = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) sum += w[i * ld + j] * w[i * ld + j];
    return sqrt(sum * s.hh);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s M N [delta] [out_file]\n", argv[0]);
        return 1;
    }
    int M = atoi(argv[1]), N = atoi(argv[2]);
    double delta = (argc > 3) ? atof(argv[3]) : 1e-6;
    const char *out = (argc > 4) ? argv[4] : nullptr;
    if (M < 2 || N < 2) { fprintf(stderr, "M, N must be >= 2\n"); return 1; }

    using Clock = chrono::steady_clock;
    const auto begin = CpuProfile::start();
    CpuProfile profile;
    double coeff, setup;
    CpuProfile::Clock::time_point teardown;
    {
        System s{Grid(M, N)};
        Field w = new_field(s), r = new_field(s), p = new_field(s), q = new_field(s);
        auto t0 = Clock::now();
        setup = chrono::duration<double>(t0 - begin).count();
        build_system(s);
        coeff = chrono::duration<double>(Clock::now() - t0).count();
        Result res = solve_cg(s, delta, w.get(), r.get(), p.get(), q.get(), profile);
        const double time = chrono::duration<double>(Clock::now() - t0).count();
        auto phase = CpuProfile::start();
        const double norm = norm_E(s, w.get());
        profile.stop(CpuProfile::NORM, phase);

        printf("RESULT mode=seq threads=1 M=%d N=%d iters=%d time=%.6f diff=%.3e norm=%.10e\n",
               M, N, res.iters, time, res.diff, norm);

        phase = CpuProfile::start();
        if (out && !write_solution(out, s, w.get())) { perror(out); return 1; }
        profile.stop(CpuProfile::SAVE, phase);
        teardown = CpuProfile::start();
    }
#ifdef HPC_GPU_BENCH
    printf("PROFILE mode=seq init=%.9f coeff_init=%.9f init_cg=%.9f ap_interior=%.9f update_wr=%.9f"
           " update_p=%.9f norm_cpu=%.9f save=%.9f mpi_halo=0 mpi_global=0 halo_d2h=0 halo_h2d=0\n",
           setup, coeff, profile.elapsed[CpuProfile::INIT_CG], profile.elapsed[CpuProfile::APPLY],
           profile.elapsed[CpuProfile::UPDATE], profile.elapsed[CpuProfile::DIRECTION],
           profile.elapsed[CpuProfile::NORM], profile.elapsed[CpuProfile::SAVE]);
    const auto finish = Clock::now();
    printf("TOTAL mode=seq rank=0 finish=%.9f wall=%.9f\n",
           chrono::duration<double>(finish - teardown).count(), chrono::duration<double>(finish - begin).count());
#else
    (void)coeff;
    (void)setup;
    (void)teardown;
#endif
    return 0;
}

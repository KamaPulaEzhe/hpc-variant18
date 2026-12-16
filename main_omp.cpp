#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <omp.h>
#include "problem.h"

using namespace std;

static Field new_field(const System &s) {
    Field a(new double[s.n]);
    double *x = a.get();
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    for (int j = 0; j <= N; ++j) x[j] = x[M * ld + j] = 0.0;
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i)
        for (int j = 0; j <= N; ++j) x[i * ld + j] = 0.0;
    return a;
}

static void build_system(System &s) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    double *D = s.D.get(), *iD = s.iD.get(), *B = s.B.get();
    for (int j = 0; j <= N; ++j) D[j] = iD[j] = B[j] = D[M * ld + j] = iD[M * ld + j] = B[M * ld + j] = 0.0;
    #pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i) {
        D[i * ld] = iD[i * ld] = B[i * ld] = D[i * ld + N] = iD[i * ld + N] = B[i * ld + N] = 0.0;
        for (int j = 1; j < N; ++j) {
            int k = i * ld + j;
            coeffs(s.g, i, j, D[k], B[k]);
            iD[k] = 1.0 / D[k];
        }
    }
}

enum { PQ, PP, ZR };

struct Partials {
    Field buf;
    explicit Partials(int nt) : buf(new double[(size_t)(nt + 1) * 32]) {}
    double *slot(int t) const { return buf.get() + (size_t)t * 32 + 16; }
    double sum(int idx, int nt) const {
        double s = 0.0;
        for (int t = 0; t < nt; ++t) s += slot(t)[idx];
        return s;
    }
};

static void init_cg(const System &s, double *r, double *p, double *my) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    const double *iD = s.iD.get(), *B = s.B.get();
    double a = 0.0;
    #pragma omp for schedule(static) nowait
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            int k = i * ld + j;
            r[k] = B[k]; p[k] = r[k] * iD[k]; a += p[k] * r[k];
        }
    my[ZR] = a;
    #pragma omp barrier
}

static void apply_A(const System &s, const double *p, double *q, double *my) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    const double ih1 = s.ih1, ih2 = s.ih2;
    const double *D = s.D.get();
    double a = 0.0, b = 0.0;
    #pragma omp for schedule(static) nowait
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            int k = i * ld + j;
            q[k] = D[k] * p[k] - ih1 * (p[k + ld] + p[k - ld]) - ih2 * (p[k + 1] + p[k - 1]);
            a += p[k] * q[k]; b += p[k] * p[k];
        }
    my[PQ] = a;
    my[PP] = b;
    #pragma omp barrier
}

static void update(const System &s, double alpha, const double *p, const double *q,
                   double *w, double *r, double *my) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    const double *iD = s.iD.get();
    double a = 0.0;
    #pragma omp for schedule(static) nowait
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            int k = i * ld + j;
            w[k] += alpha * p[k];
            r[k] -= alpha * q[k];
            a += r[k] * r[k] * iD[k];
        }
    my[ZR] = a;
    #pragma omp barrier
}

static void update_p(const System &s, double beta, const double *r, double *p) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    const double *iD = s.iD.get();
    #pragma omp for schedule(static)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) { int k = i * ld + j; p[k] = r[k] * iD[k] + beta * p[k]; }
}

static Result solve_cg(const System &s, double delta, double *w, double *r, double *p, double *q) {
    const int limit = (s.g.M - 1) * (s.g.N - 1);
    const int fixed = fixed_benchmark_steps(limit);
    const int maxit = fixed ? fixed : limit;
    Partials part(omp_get_max_threads());
    Result res = {0, 0.0};

    #pragma omp parallel
    {
        const int nt = omp_get_num_threads();
        double *my = part.slot(omp_get_thread_num());
        init_cg(s, r, p, my);
        double zr = part.sum(ZR, nt), diff = 0.0;
        int it;
        for (it = 1; it <= maxit; ++it) {
            apply_A(s, p, q, my);
            double alpha = zr / part.sum(PQ, nt);
            update(s, alpha, p, q, w, r, my);
            diff = fabs(alpha) * sqrt(part.sum(PP, nt) * s.hh);
            if (fixed ? it == maxit : diff < delta) break;
            double zr_new = part.sum(ZR, nt);
            double beta = zr_new / zr;
            zr = zr_new;
            update_p(s, beta, r, p);
        }
        #pragma omp master
        { res.iters = (it > maxit) ? maxit : it; res.diff = diff; }
    }
    return res;
}

static double norm_E(const System &s, const double *w) {
    const int M = s.g.M, N = s.g.N, ld = s.ld;
    double sum = 0.0;
    #pragma omp parallel for schedule(static) reduction(+:sum)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) sum += w[i * ld + j] * w[i * ld + j];
    return sqrt(sum * s.hh);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s M N T [delta] [out_file]\n", argv[0]);
        return 1;
    }
    int M = atoi(argv[1]), N = atoi(argv[2]), T = atoi(argv[3]);
    double delta = (argc > 4) ? atof(argv[4]) : 1e-6;
    const char *out = (argc > 5) ? argv[5] : nullptr;
    if (M < 2 || N < 2 || T < 1) { fprintf(stderr, "M, N must be >= 2, T >= 1\n"); return 1; }
    omp_set_num_threads(T);

    System s{Grid(M, N)};
    Field w = new_field(s), r = new_field(s), p = new_field(s), q = new_field(s);

    double t0 = omp_get_wtime();
    build_system(s);
    Result res = solve_cg(s, delta, w.get(), r.get(), p.get(), q.get());
    double t = omp_get_wtime() - t0;

    printf("RESULT mode=omp threads=%d M=%d N=%d iters=%d time=%.6f diff=%.3e norm=%.10e\n",
           T, M, N, res.iters, t, res.diff, norm_E(s, w.get()));

    if (out && !write_solution(out, s, w.get())) { perror(out); return 1; }
    return 0;
}

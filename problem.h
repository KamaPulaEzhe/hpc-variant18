#pragma once
#include <cmath>
#include <cstdio>
#include <algorithm>
#include <memory>

#ifdef HPC_GPU_BENCH
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#endif

inline int fixed_benchmark_steps(int limit) {
#ifdef HPC_GPU_BENCH
    const char *text = std::getenv("HPC_STEPS");
    if (text) {
        char *end;
        errno = 0;
        const long count = std::strtol(text, &end, 10);
        if (errno || end == text || *end || count < 1 || count > limit)
            throw std::runtime_error("HPC_STEPS must be a positive integer within the iteration limit");
        return int(count);
    }
#else
    (void)limit;
#endif
    return 0;
}

const double A1 = -1.0, B1 = 1.0, A2 = -1.0, B2 = 1.0;
const double XC = 1.0, YC = 1.0, R = 1.0;

inline double f(double, double) { return 1.0; }
inline double v0(double x, double y) { return std::sin(x + y); }

inline double G(double u) {
    double s = std::sqrt(std::max(0.0, R * R - u * u));
    double t = std::max(-1.0, std::min(1.0, u / R));
    return 0.5 * (u * s + R * R * std::asin(t));
}

inline double rect_disk_area(double x0, double x1, double y0, double y1) {
    double u0 = std::max(x0 - XC, -R), u1 = std::min(x1 - XC, R);
    double c0 = y0 - YC, c1 = y1 - YC;
    if (u0 >= u1 || c0 >= R || c1 <= -R) return 0.0;

    double br[6] = {u0, u1};
    int nb = 2;
    double cs[2] = {c0, c1};
    for (int m = 0; m < 2; ++m)
        if (std::fabs(cs[m]) < R) {
            double t = std::sqrt(R * R - cs[m] * cs[m]);
            if (t > u0 && t < u1) br[nb++] = t;
            if (-t > u0 && -t < u1) br[nb++] = -t;
        }
    std::sort(br, br + nb);

    double area = 0.0;
    for (int k = 0; k + 1 < nb; ++k) {
        double a = br[k], b = br[k + 1];
        if (b <= a) continue;
        double um = 0.5 * (a + b);
        double sm = std::sqrt(R * R - um * um);
        bool top_c = sm > c1, bot_c = -sm < c0;
        if ((top_c ? c1 : sm) <= (bot_c ? c0 : -sm)) continue;
        double Is = G(b) - G(a);
        area += (top_c ? c1 * (b - a) : Is) - (bot_c ? c0 * (b - a) : -Is);
    }
    return area;
}

struct Grid {
    int M, N;
    double h1, h2, eps;
    Grid(int M_, int N_) : M(M_), N(N_), h1((B1 - A1) / M_), h2((B2 - A2) / N_) {
        double h = std::max(h1, h2);
        eps = h * h;
    }
    double x(int i) const { return A1 + i * h1; }
    double y(int j) const { return A2 + j * h2; }
};

inline void coeffs(const Grid &g, int i, int j, double &D, double &B) {
    double x = g.x(i), y = g.y(j), cell = g.h1 * g.h2;
    double hole = rect_disk_area(x - 0.5 * g.h1, x + 0.5 * g.h1, y - 0.5 * g.h2, y + 0.5 * g.h2);
    double frac = std::max(0.0, 1.0 - hole / cell);
    double Q = (1.0 - frac) / (g.eps * g.eps);
    double ih1 = 1.0 / (g.h1 * g.h1), ih2 = 1.0 / (g.h2 * g.h2);

    D = 2.0 * ih1 + 2.0 * ih2 + Q;
    B = frac * f(x, y) + Q * v0(x, y);
    if (i == 1)       B += ih1 * v0(g.x(0), y);
    if (i == g.M - 1) B += ih1 * v0(g.x(g.M), y);
    if (j == 1)       B += ih2 * v0(x, g.y(0));
    if (j == g.N - 1) B += ih2 * v0(x, g.y(g.N));
}

typedef std::unique_ptr<double[]> Field;

struct System {
    Grid g;
    int ld;
    double ih1, ih2, hh;
    size_t n;
    Field D, iD, B;
    explicit System(const Grid &g_)
        : g(g_), ld(g_.N + 1),
          ih1(1.0 / (g_.h1 * g_.h1)), ih2(1.0 / (g_.h2 * g_.h2)), hh(g_.h1 * g_.h2),
          n((size_t)(g_.M + 1) * ld), D(new double[n]), iD(new double[n]), B(new double[n]) {}
};

struct Result {
    int iters;
    double diff;
};

inline bool write_solution(const char *path, const System &s, const double *w) {
    FILE *fp = std::fopen(path, "w");
    if (!fp) return false;
    const Grid &g = s.g;
    for (int i = 0; i <= g.M; ++i) {
        for (int j = 0; j <= g.N; ++j) {
            bool bnd = (i == 0 || i == g.M || j == 0 || j == g.N);
            double val = bnd ? v0(g.x(i), g.y(j)) : w[i * s.ld + j];
            std::fprintf(fp, "%.6f %.6f %.10e\n", g.x(i), g.y(j), val);
        }
        std::fprintf(fp, "\n");
    }
    std::fclose(fp);
    return true;
}

#pragma once
#include <cmath>

#ifdef __CUDACC__
#define GRID_HD __host__ __device__
#else
#define GRID_HD
#endif

static GRID_HD inline double disk_integral(double x) {
    return 0.5 * (x * sqrt(fmax(0.0, 1.0 - x * x)) + asin(fmin(1.0, fmax(-1.0, x))));
}

static GRID_HD inline double disk_fraction(double x, double y, double hx, double hy) {
    const double x0 = x - 0.5 * hx - 1.0, x1 = x + 0.5 * hx - 1.0;
    const double y0 = y - 0.5 * hy - 1.0, y1 = y + 0.5 * hy - 1.0;
    if (x1 * x1 + y1 * y1 >= 1.0) return 0.0;
    if (x0 * x0 + y0 * y0 <= 1.0) return 1.0;

    const double low = fmax(x0, -1.0), high = x1;
    double cuts[4] = {low, high};
    int count = 2;
    const double edges[2] = {y0, y1};
    for (int side = 0; side < 2; ++side) {
        const double c = edges[side];
        if (c <= -1.0) continue;
        const double intersection = -sqrt(fmax(0.0, 1.0 - c * c));
        if (intersection > low && intersection < high) cuts[count++] = intersection;
    }
    for (int i = 1; i < count; ++i) {
        const double next = cuts[i];
        int j = i;
        for (; j > 0 && cuts[j - 1] > next; --j) cuts[j] = cuts[j - 1];
        cuts[j] = next;
    }
    double area = 0.0;
    for (int i = 1; i < count; ++i) {
        const double a = cuts[i - 1], b = cuts[i], mid = 0.5 * (a + b);
        const double lower_circle = -sqrt(fmax(0.0, 1.0 - mid * mid));
        if (y1 <= lower_circle) continue;
        const double upper = y1 * (b - a);
        const double lower = lower_circle < y0 ? y0 * (b - a) : disk_integral(a) - disk_integral(b);
        area += upper - lower;
    }
    return fmax(0.0, fmin(1.0, area / (hx * hy)));
}

static GRID_HD inline void gpu_coeffs(int i, int j, int m, int n, double hx, double hy,
                                     double ix, double iy, double penalty, double &diag, double &rhs) {
    const double x = -1.0 + i * hx, y = -1.0 + j * hy;
    const double fraction = disk_fraction(x, y, hx, hy);
    const double q = fraction * penalty;
    diag = 2.0 * ix + 2.0 * iy + q;
    rhs = fraction == 0.0 ? 1.0 : 1.0 - fraction + q * sin(x + y);
    if (i == 1) rhs += ix * sin(y - 1.0);
    if (i == m - 1) rhs += ix * sin(y + 1.0);
    if (j == 1) rhs += iy * sin(x - 1.0);
    if (j == n - 1) rhs += iy * sin(x + 1.0);
}

#undef GRID_HD

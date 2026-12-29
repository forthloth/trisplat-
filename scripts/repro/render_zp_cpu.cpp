// Front-to-back compositing of projected, depth-sorted Gaussian footprints.
#include <algorithm>
#include <cmath>

namespace {
// Match the 16-pixel tile boundaries, then bound work by the alpha cutoff.
// Beyond four marginal standard deviations even unit opacity is below 1/255.
struct Range {
    int lo, hi;
    Range(float center, float variance, float radius, int side) {
        const float support = 4 * std::sqrt(variance);
        const float first = 16 * std::floor((center - radius) / 16);
        const float last = 16 * std::floor((center + radius + 15) / 16);
        lo = int(std::clamp(std::max(first, std::floor(center - support)), 0.f, float(side)));
        hi = int(std::clamp(std::min(last, std::ceil(center + support) + 1), 0.f, float(side)));
    }
};

template<typename Record>
void rasterize(int count, int side, const float* row, float* rgba, Record record) {
    for (int i = 0; i < count; ++i, row += 9) {
        const float x = row[0], y = row[1];
        const float xx = row[2], xy = row[3], yy = row[4];
        const float det = xx * yy - xy * xy;
        if (!(det > 0 && xx > 0 && yy > 0)) continue;
        const float mid = (xx + yy) / 2;
        const float major = mid + std::sqrt(std::max(0.1f, mid * mid - det));
        const float radius = std::ceil(3 * std::sqrt(major));
        const Range columns(x, xx, radius, side), rows(y, yy, radius, side);
        const float a = -0.5f * yy / det, b = xy / det, c = -0.5f * xx / det;
        for (int v = rows.lo; v < rows.hi; ++v) {
            const float dy = v - y;
            float* pixel = rgba + 4 * (v * side + columns.lo);
            for (int u = columns.lo; u < columns.hi; ++u, pixel += 4) {
                float& transmission = pixel[3];
                if (!transmission) continue;
                const float dx = u - x;
                const float exponent = a * dx * dx + b * dx * dy + c * dy * dy;
                if (exponent < -6 || exponent > 0) continue;
                const float alpha = std::min(0.99f, row[5] * std::exp(exponent));
                if (alpha < 1.f / 255) continue;
                const float remaining = transmission * (1 - alpha);
                if (remaining < 1e-4f) {
                    // The last splat is skipped, with no background on RE10K.
                    transmission = 0;
                    continue;
                }
                for (int channel = 0; channel < 3; ++channel)
                    pixel[channel] += row[6 + channel] * (alpha * transmission);
                record(i, v * side + u, alpha * transmission);
                transmission = remaining;
            }
        }
    }
}
}

extern "C" void blend(int count, int side, const float* row, float* rgba) {
    rasterize(count, side, row, rgba, [](int, int, float) {});
}

// Each projected splat contributes one sparse column, in depth-sorted order.
extern "C" int blend_weights(int count, int side, const float* row, float* rgba,
                             int capacity, int* offsets, int* pixels, float* weights) {
    std::fill_n(offsets, count + 1, 0);
    int total = 0;
    rasterize(count, side, row, rgba, [&](int i, int pixel, float weight) {
        if (total < capacity) {
            pixels[total] = pixel;
            weights[total] = weight;
        }
        ++total;
        ++offsets[i + 1];
    });
    for (int i = 0; i < count; ++i) offsets[i + 1] += offsets[i];
    return total;
}

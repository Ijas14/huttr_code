#pragma once

#include <cmath>
#include <cstdint>

namespace apex::mi300x {

inline constexpr int kUFP8MinExp = -18;
inline constexpr int kUFP8MaxCode = 255;
inline constexpr float kUFP8MinProb = 1.0f / static_cast<float>(1ULL << 18);
inline constexpr float kUFP8MaxProb = 1.0f;

static_assert(kUFP8MinProb > 0.0f, "uFP8 minimum probability floor must be strictly positive");
static_assert(kUFP8MaxProb == 1.0f, "uFP8 maximum probability must be 1.0");
static_assert(kUFP8MaxCode == 255, "uFP8 must use all 256 uint8 codes");

/**
 * @brief Decode uint8 uFP8 code [0..255] onto [2^-18, 1.0].
 * Formula: 2^(-18 * (255 - code) / 255). Code 0 decodes to 2^-18 (never 0.0).
 */
inline float DecodeUFP8(uint8_t code) noexcept {
    if (code == 0) return kUFP8MinProb;
    if (code == 255) return 1.0f;
    return std::exp2f(-18.0f * static_cast<float>(255 - static_cast<int>(code)) / 255.0f);
}

/**
 * @brief Encode probability p in [2^-18, 1.0] into uint8 uFP8 code [0..255].
 */
inline uint8_t EncodeUFP8(float p) noexcept {
    if (std::isnan(p) || p <= kUFP8MinProb) return 0;
    if (p >= 1.0f) return 255;
    const float c = 255.0f * (1.0f + std::log2f(p) * (1.0f / 18.0f));
    const int code = static_cast<int>(c + 0.5f);
    return static_cast<uint8_t>(code < 0 ? 0 : (code > 255 ? 255 : code));
}

/**
 * @brief Populate a 256-entry float32 decode lookup table.
 */
inline void BuildUFP8Table(float out[256]) noexcept {
    for (int i = 0; i < 256; ++i) {
        out[i] = DecodeUFP8(static_cast<uint8_t>(i));
    }
}

} // namespace apex::mi300x

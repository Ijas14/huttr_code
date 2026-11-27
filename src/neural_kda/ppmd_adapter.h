#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <valarray>
#include <memory>
#include <cassert>
#include "models/ppmd.h"
#include "common.h"

namespace PPMD {
extern bool mmap_to_disk;
}

namespace apex::neural_kda {

/**
 * @brief Streaming PPMd Prior Adapter.
 * Wraps Vladimir Ivanov's PPMD::PPMD in-memory session (64 MB heap, 0 disk I/O).
 * Provides exact 205-symbol normalized probability distribution as the authentic
 * prior for TransformerOpt.
 */
class PPMDAdapter {
public:
    explicit PPMDAdapter(int order = 25, int memory_mb = 64, int cutoff = 0)
        : vocab_((PPMD::mmap_to_disk = false, MakeFrozenVocab())),
          cur_byte_(0),
          memory_mb_(memory_mb > 0 ? memory_mb : 64),
          cutoff_(cutoff),
          ppmd_(order > 0 ? order : 25, memory_mb_, cur_byte_, vocab_, cutoff_) {
        PPMD::mmap_to_disk = false;
    }

    int GetMemoryMB() const noexcept { return memory_mb_; }
    int GetCutoff() const noexcept { return cutoff_; }

    // Get current probability distribution over the 205-symbol vocabulary
    inline void Predict(float probs_out[VOCAB_SIZE]) {
        ppmd_.FillVocab205Probs(kFrozenVocab205, probs_out);
    }

    // Update PPMD state with observed raw byte (ByteStepOnly skips unused 256-way valarray normalization)
    inline void UpdateRawByte(uint8_t raw_byte) {
        cur_byte_ = raw_byte;
        ppmd_.ByteStepOnly();
    }

    // Update PPMD state with token (token -> raw byte)
    inline void UpdateToken(uint8_t token) {
        assert(token < VOCAB_SIZE);
        uint8_t raw_byte = kFrozenVocab205[token];
        UpdateRawByte(raw_byte);
    }

private:
    static inline std::vector<bool> MakeFrozenVocab() {
        std::vector<bool> v(256, false);
        for (int i = 0; i < VOCAB_SIZE; ++i) {
            v[kFrozenVocab205[i]] = true;
        }
        return v;
    }

    std::vector<bool> vocab_;
    unsigned int cur_byte_;
    int memory_mb_;
    int cutoff_;
    PPMD::PPMD ppmd_;
};

} // namespace apex::neural_kda

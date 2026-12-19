// engine/metal/src/nemochonk/nc_draft.h - Zero-weight O(1) suffix/prompt-lookup n-gram drafter.
// Strictly lossless when paired with greedy/exact multi-token verification.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nc {

class SuffixDrafter {
public:
    static constexpr size_t kTableBits = 19;                  // 524,288 slots (~4 MiB)
    static constexpr size_t kTableSize = size_t(1) << kTableBits;
    static constexpr size_t kTableMask = kTableSize - 1;
    static constexpr int kMinN = 3;
    static constexpr int kMaxN = 5;

    SuffixDrafter() : slots_(kTableSize) {}

    void reset() {
        ++gen_;
        if (gen_ == 0) {
            std::fill(slots_.begin(), slots_.end(), Slot{});
            gen_ = 1;
        }
        indexed_ = 0;
    }

    // Incrementally index tokens up to tokens.size() - 1 (leaving the current last token's suffix to query).
    void sync(const std::vector<int32_t>& tokens) {
        const size_t n = tokens.size();
        if (n < indexed_) reset();
        if (n < (size_t)kMinN) return;
        for (size_t end = std::max<size_t>(indexed_, (size_t)(kMinN - 1)); end + 1 < n; ++end) {
            for (int len = kMinN; len <= kMaxN; ++len) {
                if (end + 1 < (size_t)len) break;
                const uint64_t h = hash_span(tokens.data() + end + 1 - (size_t)len, len);
                Slot& s = slots_[h & kTableMask];
                s.gen = gen_;
                s.pos = (int32_t)end;
            }
        }
        indexed_ = n - 1;
    }

    // Propose up to max_draft tokens following the longest exact suffix match in {5, 4, 3, 2}.
    // Also indexes newly completed positions up to n - 2 before querying.
    size_t propose(const std::vector<int32_t>& tokens, size_t max_draft, int32_t eos_id,
                   std::vector<int32_t>& out) {
        out.clear();
        if (max_draft == 0) return 0;
        const size_t n = tokens.size();
        if (n < (size_t)kMinN + 1) return 0;
        sync(tokens);

        for (int len = kMaxN; len >= kMinN; --len) {
            if (n < (size_t)len) continue;
            const size_t q_start = n - (size_t)len;
            const uint64_t h = hash_span(tokens.data() + q_start, len);
            const Slot& s = slots_[h & kTableMask];
            if (s.gen != gen_ || s.pos < len - 1) continue;
            const size_t m_end = (size_t)s.pos;
            if (m_end + 1 >= n) continue; // strictly earlier occurrence

            // Verify exact token equality (immune to hash collisions)
            const size_t m_start = m_end + 1 - (size_t)len;
            bool eq = true;
            for (int j = 0; j < len; ++j) {
                if (tokens[m_start + (size_t)j] != tokens[q_start + (size_t)j]) { eq = false; break; }
            }
            if (!eq) continue;

            // Emit up to max_draft continuation tokens (allow repeating self-continuation up to n + out.size())
            out.reserve(max_draft);
            for (size_t j = 0; j < max_draft; ++j) {
                const size_t src = m_end + 1 + j;
                int32_t tok = 0;
                if (src < n) tok = tokens[src];
                else if (src - n < out.size()) tok = out[src - n];
                else break;
                out.push_back(tok);
                if (tok == eos_id) break;
            }
            if (!out.empty()) return out.size();
        }
        return 0;
    }

private:
    struct Slot {
        uint32_t gen = 0;
        int32_t pos = -1;
    };

    static inline uint64_t hash_span(const int32_t* p, int len) {
        uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)len;
        for (int i = 0; i < len; ++i) {
            uint64_t x = (uint64_t)(uint32_t)p[i];
            x = (x ^ (x >> 16)) * 0x45d9f3bull;
            x = (x ^ (x >> 16)) * 0x45d9f3bull;
            x = x ^ (x >> 16);
            h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        return h;
    }

    std::vector<Slot> slots_;
    uint32_t gen_ = 1;
    size_t indexed_ = 0;
};

}  // namespace nc

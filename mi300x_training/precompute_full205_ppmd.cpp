#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "neural_kda/common.h"
#include "neural_kda/ppmd_adapter.h"
#include "ufp8.h"

namespace {

using apex::mi300x::EncodeUFP8;
using apex::neural_kda::BYTE_TO_TOKEN;
using apex::neural_kda::INVALID_TOKEN;
using apex::neural_kda::PPMDAdapter;
using apex::neural_kda::VOCAB_SIZE;

enum class OutputFormat {
    kFull205UFP8,
    kTopK,
};

template <typename T>
std::vector<T> ReadBinary(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("Failed to open input file: " + path);
    }
    const std::streamsize bytes = ifs.tellg();
    if (bytes < 0 || bytes % static_cast<std::streamsize>(sizeof(T)) != 0) {
        throw std::runtime_error("Invalid file size for type alignment: " + path);
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<T> data(static_cast<size_t>(bytes) / sizeof(T));
    if (bytes > 0 && !ifs.read(reinterpret_cast<char*>(data.data()), bytes)) {
        throw std::runtime_error("Failed reading file: " + path);
    }
    return data;
}

bool ValidateInputs(
    const std::vector<int32_t>& bounds,
    const std::vector<int32_t>& titles_bounds,
    const std::vector<int32_t>& order,
    size_t tokens_file_size,
    size_t titles_file_size
) {
    if (bounds.size() < 2 || titles_bounds.size() != bounds.size() || order.size() != bounds.size() - 1) {
        std::cerr << "Error: boundary/order size mismatch across inputs.\n";
        return false;
    }
    if (bounds[0] != 0) {
        std::cerr << "Error: bounds[0] must be 0 (got " << bounds[0] << ").\n";
        return false;
    }
    if (titles_bounds[0] != 0) {
        std::cerr << "Error: titles_bounds[0] must be 0 (got " << titles_bounds[0] << ").\n";
        return false;
    }
    for (size_t i = 1; i < bounds.size(); ++i) {
        if (bounds[i] < bounds[i - 1]) {
            std::cerr << "Error: bounds not monotonic at index " << i << ".\n";
            return false;
        }
    }
    for (size_t i = 1; i < titles_bounds.size(); ++i) {
        if (titles_bounds[i] < titles_bounds[i - 1]) {
            std::cerr << "Error: titles_bounds not monotonic at index " << i << ".\n";
            return false;
        }
    }
    if (static_cast<size_t>(bounds.back()) != tokens_file_size) {
        std::cerr << "Error: bounds.back() (" << bounds.back()
                  << ") != tokens file size (" << tokens_file_size << ").\n";
        return false;
    }
    if (static_cast<size_t>(titles_bounds.back()) != titles_file_size) {
        std::cerr << "Error: titles_bounds.back() (" << titles_bounds.back()
                  << ") != titles file size (" << titles_file_size << ").\n";
        return false;
    }
    std::vector<uint8_t> seen(order.size(), 0);
    for (size_t a = 0; a < order.size(); ++a) {
        const int64_t orig_idx = static_cast<int64_t>(order[a]);
        if (orig_idx < 0 || static_cast<size_t>(orig_idx) + 1 >= titles_bounds.size()) {
            std::cerr << "Error: order[" << a << "] out of range: " << orig_idx << "\n";
            return false;
        }
        if (seen[static_cast<size_t>(orig_idx)]) {
            std::cerr << "Error: duplicate order[" << a << "] value: " << orig_idx << "\n";
            return false;
        }
        seen[static_cast<size_t>(orig_idx)] = 1;
    }
    return true;
}

struct MassStats {
    static constexpr std::array<int, 7> kKs = {8, 16, 24, 32, 64, 128, VOCAB_SIZE};
    std::array<double, 7> sum{};
    std::array<double, 7> min_val{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    std::array<std::array<uint64_t, 1001>, 7> hist{};
    uint64_t count = 0;

    void Record(const std::array<double, 7>& masses) {
        for (size_t i = 0; i < kKs.size(); ++i) {
            const double m = masses[i];
            sum[i] += m;
            if (m < min_val[i]) min_val[i] = m;
            const int b = std::clamp(static_cast<int>(m * 1000.0), 0, 1000);
            hist[i][b]++;
        }
        count++;
    }

    double Mean(size_t idx) const {
        return sum[idx] / std::max<uint64_t>(1, count);
    }

    static double QuantileFromHist(const std::array<uint64_t, 1001>& h, uint64_t total, double q) {
        if (total == 0) return 0.0;
        const uint64_t target = static_cast<uint64_t>(q * static_cast<double>(total));
        uint64_t acc = 0;
        for (int i = 0; i <= 1000; ++i) {
            acc += h[i];
            if (acc >= target) return static_cast<double>(i) / 1000.0;
        }
        return 1.0;
    }
};

inline void Fnv1aUpdateBytes(uint64_t& h, const uint8_t* data, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
}

void EmitTokenFull205(
    uint8_t raw_byte,
    uint8_t is_body_mask,
    PPMDAdapter& ppmd,
    std::vector<uint8_t>& out_tok_buf,
    std::vector<uint8_t>& out_mask_buf,
    std::vector<uint8_t>& out_prior_buf,
    uint64_t& token_count
) {
    const uint8_t tok = BYTE_TO_TOKEN[raw_byte];
    if (tok == INVALID_TOKEN || tok >= VOCAB_SIZE) {
        throw std::runtime_error("Encountered OOV byte not in FROZEN_VOCAB_205: " + std::to_string(raw_byte));
    }
    ppmd.UpdateToken(tok);

    float probs[VOCAB_SIZE];
    ppmd.Predict(probs);

    out_tok_buf.push_back(tok);
    out_mask_buf.push_back(is_body_mask);
    for (int v = 0; v < VOCAB_SIZE; ++v) {
        out_prior_buf.push_back(EncodeUFP8(probs[v]));
    }
    token_count++;
}

void EmitTokenTopK(
    uint8_t raw_byte,
    uint8_t is_body_mask,
    int top_k,
    bool diag_top16,
    PPMDAdapter& ppmd,
    std::vector<uint8_t>& out_tok_buf,
    std::vector<uint8_t>& out_mask_buf,
    std::vector<uint8_t>& out_idx_buf,
    std::vector<uint8_t>& out_prob_buf,
    MassStats& stats
) {
    const uint8_t tok = BYTE_TO_TOKEN[raw_byte];
    if (tok == INVALID_TOKEN || tok >= VOCAB_SIZE) {
        throw std::runtime_error("Encountered OOV byte not in FROZEN_VOCAB_205: " + std::to_string(raw_byte));
    }
    ppmd.UpdateToken(tok);

    float probs[VOCAB_SIZE];
    ppmd.Predict(probs);

    std::array<uint8_t, VOCAB_SIZE> order;
    std::iota(order.begin(), order.end(), static_cast<uint8_t>(0));
    const int sort_k = diag_top16 ? 16 : 128;
    std::partial_sort(order.begin(), order.begin() + sort_k, order.end(), [&probs](uint8_t a, uint8_t b) {
        return probs[a] > probs[b];
    });

    std::array<double, 7> masses{};
    if (diag_top16) {
        double acc = 0.0;
        for (int k = 0; k < 16; ++k) {
            acc += static_cast<double>(probs[order[k]]);
            if (k + 1 == 8) masses[0] = std::min(acc, 1.0);
            else if (k + 1 == 16) masses[1] = std::min(acc, 1.0);
        }
        double total = 0.0;
        for (int k = 0; k < VOCAB_SIZE; ++k) total += static_cast<double>(probs[k]);
        masses[6] = std::min(total, 1.0);
    } else {
        double acc = 0.0;
        size_t ki = 0;
        for (int k = 0; k < VOCAB_SIZE; ++k) {
            acc += static_cast<double>(probs[order[k]]);
            if (k + 1 == MassStats::kKs[ki]) {
                masses[ki++] = std::min(acc, 1.0);
            }
        }
    }
    stats.Record(masses);

    out_tok_buf.push_back(tok);
    out_mask_buf.push_back(is_body_mask);

    int q_sum = 0;
    uint8_t q_vals[16] = {};
    for (int k = 0; k < top_k; ++k) {
        const uint8_t idx = order[k];
        int q = static_cast<int>(probs[idx] * 255.0f);
        q = std::clamp(q, 0, 254);
        q_vals[k] = static_cast<uint8_t>(q);
        q_sum += q;
        out_idx_buf.push_back(idx);
    }
    if (q_sum > 254) {
        int excess = q_sum - 254;
        for (int k = 0; k < top_k && excess > 0; ++k) {
            const int take = std::min(static_cast<int>(q_vals[k]), excess);
            q_vals[k] = static_cast<uint8_t>(q_vals[k] - take);
            excess -= take;
        }
    }
    for (int k = 0; k < top_k; ++k) {
        out_prob_buf.push_back(q_vals[k]);
    }
}

void FlushFull205Buffers(
    bool no_write,
    uint64_t& fnv1a,
    std::ofstream& f_tok,
    std::ofstream& f_mask,
    std::ofstream& f_priors,
    std::vector<uint8_t>& tok_buf,
    std::vector<uint8_t>& mask_buf,
    std::vector<uint8_t>& prior_buf
) {
    if (!tok_buf.empty()) {
        Fnv1aUpdateBytes(fnv1a, tok_buf.data(), tok_buf.size());
        Fnv1aUpdateBytes(fnv1a, mask_buf.data(), mask_buf.size());
        Fnv1aUpdateBytes(fnv1a, prior_buf.data(), prior_buf.size());
        if (!no_write) {
            f_tok.write(reinterpret_cast<const char*>(tok_buf.data()), static_cast<std::streamsize>(tok_buf.size()));
            f_mask.write(reinterpret_cast<const char*>(mask_buf.data()), static_cast<std::streamsize>(mask_buf.size()));
            f_priors.write(reinterpret_cast<const char*>(prior_buf.data()), static_cast<std::streamsize>(prior_buf.size()));
        }
        tok_buf.clear();
        mask_buf.clear();
        prior_buf.clear();
    }
}

void FlushTopKBuffers(
    bool no_write,
    uint64_t& fnv1a,
    std::ofstream& f_tok,
    std::ofstream& f_mask,
    std::ofstream& f_idx,
    std::ofstream& f_prob,
    std::vector<uint8_t>& tok_buf,
    std::vector<uint8_t>& mask_buf,
    std::vector<uint8_t>& idx_buf,
    std::vector<uint8_t>& prob_buf
) {
    if (!tok_buf.empty()) {
        Fnv1aUpdateBytes(fnv1a, tok_buf.data(), tok_buf.size());
        Fnv1aUpdateBytes(fnv1a, mask_buf.data(), mask_buf.size());
        Fnv1aUpdateBytes(fnv1a, idx_buf.data(), idx_buf.size());
        Fnv1aUpdateBytes(fnv1a, prob_buf.data(), prob_buf.size());
        if (!no_write) {
            f_tok.write(reinterpret_cast<const char*>(tok_buf.data()), static_cast<std::streamsize>(tok_buf.size()));
            f_mask.write(reinterpret_cast<const char*>(mask_buf.data()), static_cast<std::streamsize>(mask_buf.size()));
            f_idx.write(reinterpret_cast<const char*>(idx_buf.data()), static_cast<std::streamsize>(idx_buf.size()));
            f_prob.write(reinterpret_cast<const char*>(prob_buf.data()), static_cast<std::streamsize>(prob_buf.size()));
        }
        tok_buf.clear();
        mask_buf.clear();
        idx_buf.clear();
        prob_buf.clear();
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::cerr << "Usage: " << argv[0]
                  << " <tokens_u8> <boundaries_i32> <titles_u8> <titles_bounds_i32> <order_i32> <out_dir>"
                  << " [--format full205_ufp8|topk] [--mem-mb 256] [--cutoff 0|1]"
                  << " [--top-k 8|16] [--limit-articles N] [--min-mean-top8 F] [--no-write] [--diag-top16]\n";
        return 1;
    }

    const std::string tokens_path = argv[1];
    const std::string bounds_path = argv[2];
    const std::string titles_path = argv[3];
    const std::string titles_bounds_path = argv[4];
    const std::string order_path = argv[5];
    const std::string out_dir = argv[6];

    OutputFormat format = OutputFormat::kFull205UFP8;
    int mem_mb = 256;
    int cutoff = 1;
    int top_k = 8;
    int limit_articles = -1;
    double min_mean_top8 = 0.80;
    bool no_write = false;
    bool diag_top16 = false;

    try {
        for (int i = 7; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--format" && i + 1 < argc) {
                const std::string val = argv[++i];
                if (val == "full205_ufp8") {
                    format = OutputFormat::kFull205UFP8;
                } else if (val == "topk") {
                    format = OutputFormat::kTopK;
                } else {
                    std::cerr << "Error: --format must be full205_ufp8 or topk (got " << val << ")\n";
                    return 1;
                }
            } else if (arg == "--mem-mb" && i + 1 < argc) {
                mem_mb = std::stoi(argv[++i]);
            } else if (arg == "--cutoff" && i + 1 < argc) {
                cutoff = std::stoi(argv[++i]);
            } else if (arg == "--top-k" && i + 1 < argc) {
                top_k = std::stoi(argv[++i]);
            } else if (arg == "--limit-articles" && i + 1 < argc) {
                limit_articles = std::stoi(argv[++i]);
                if (limit_articles <= 0) {
                    std::cerr << "Error: --limit-articles must be > 0 (got " << limit_articles << ")\n";
                    return 1;
                }
            } else if (arg == "--min-mean-top8" && i + 1 < argc) {
                min_mean_top8 = std::stod(argv[++i]);
            } else if (arg == "--no-write") {
                no_write = true;
            } else if (arg == "--diag-top16") {
                diag_top16 = true;
            } else {
                std::cerr << "Unknown or incomplete flag: " << arg << "\n";
                return 1;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error parsing CLI arguments: " << e.what() << "\n";
        return 1;
    }

    if (mem_mb <= 0) {
        std::cerr << "Error: --mem-mb must be > 0 (got " << mem_mb << ")\n";
        return 1;
    }
    if (cutoff != 0 && cutoff != 1) {
        std::cerr << "Error: --cutoff must be 0 or 1 (got " << cutoff << ")\n";
        return 1;
    }
    if (top_k != 8 && top_k != 16) {
        std::cerr << "Error: --top-k must be 8 or 16 (got " << top_k << ")\n";
        return 1;
    }

    std::vector<int32_t> bounds, titles_bounds, order;
    std::vector<uint8_t> titles;
    try {
        bounds = ReadBinary<int32_t>(bounds_path);
        titles_bounds = ReadBinary<int32_t>(titles_bounds_path);
        order = ReadBinary<int32_t>(order_path);
        titles = ReadBinary<uint8_t>(titles_path);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 2;
    }

    std::error_code ec;
    const uint64_t tokens_file_size = std::filesystem::file_size(tokens_path, ec);
    if (ec) {
        std::cerr << "Error: cannot stat tokens file: " << tokens_path << "\n";
        return 2;
    }

    if (!ValidateInputs(bounds, titles_bounds, order, static_cast<size_t>(tokens_file_size), titles.size())) {
        return 2;
    }

    std::ifstream f_tokens(tokens_path, std::ios::binary);
    if (!f_tokens) {
        std::cerr << "Error: cannot open tokens file: " << tokens_path << "\n";
        return 2;
    }

    if (!no_write) {
        std::filesystem::create_directories(out_dir);
    }

    std::ofstream f_tok, f_mask, f_priors, f_idx, f_prob;
    if (!no_write) {
        f_tok.open(out_dir + "/aligned_tokens.uint8", std::ios::binary);
        f_mask.open(out_dir + "/loss_mask.uint8", std::ios::binary);
        if (format == OutputFormat::kFull205UFP8) {
            f_priors.open(out_dir + "/priors_full205.ufp8", std::ios::binary);
            if (!f_tok || !f_mask || !f_priors) {
                std::cerr << "Error: failed opening output files in " << out_dir << "\n";
                return 2;
            }
        } else {
            f_idx.open(out_dir + "/topK_idx.uint8", std::ios::binary);
            f_prob.open(out_dir + "/topK_prob.uint8", std::ios::binary);
            if (!f_tok || !f_mask || !f_idx || !f_prob) {
                std::cerr << "Error: failed opening output files in " << out_dir << "\n";
                return 2;
            }
        }
    }

    const size_t n_articles = (limit_articles > 0)
        ? std::min(static_cast<size_t>(limit_articles), order.size())
        : order.size();

    PPMDAdapter ppmd(25, mem_mb, cutoff);
    MassStats stats;
    uint64_t token_count = 0;
    uint64_t fnv1a = 14695981039346656037ULL;

    constexpr size_t kWriteBufBytes = 4ULL * 1024 * 1024;
    constexpr size_t kTopKFlushChunk = 1ULL << 16;
    std::vector<uint8_t> tok_buf, mask_buf, prior_buf, idx_buf, prob_buf;
    if (format == OutputFormat::kFull205UFP8) {
        constexpr size_t kTokCap = kWriteBufBytes / VOCAB_SIZE + 1024;
        tok_buf.reserve(kTokCap);
        mask_buf.reserve(kTokCap);
        prior_buf.reserve(kWriteBufBytes + VOCAB_SIZE * 1024);
    } else {
        tok_buf.reserve(kTopKFlushChunk + 1024);
        mask_buf.reserve(kTopKFlushChunk + 1024);
        idx_buf.reserve((kTopKFlushChunk + 1024) * static_cast<size_t>(top_k));
        prob_buf.reserve((kTopKFlushChunk + 1024) * static_cast<size_t>(top_k));
    }

    std::vector<uint8_t> body_chunk;
    const auto t_start = std::chrono::steady_clock::now();

    try {
        for (size_t a = 0; a < n_articles; ++a) {
            const size_t orig_idx = static_cast<size_t>(order[a]);
            const size_t ts = static_cast<size_t>(titles_bounds[orig_idx]);
            const size_t te = static_cast<size_t>(titles_bounds[orig_idx + 1]);
            for (size_t k = ts; k < te; ++k) {
                if (format == OutputFormat::kFull205UFP8) {
                    EmitTokenFull205(titles[k], 0, ppmd, tok_buf, mask_buf, prior_buf, token_count);
                } else {
                    EmitTokenTopK(titles[k], 0, top_k, diag_top16, ppmd, tok_buf, mask_buf, idx_buf, prob_buf, stats);
                    token_count = stats.count;
                }
            }

            const int64_t bs = static_cast<int64_t>(bounds[a]);
            const int64_t be = static_cast<int64_t>(bounds[a + 1]);
            const size_t b_len = static_cast<size_t>(be - bs);
            body_chunk.resize(b_len);
            if (b_len > 0 && !f_tokens.read(reinterpret_cast<char*>(body_chunk.data()), static_cast<std::streamsize>(b_len))) {
                std::cerr << "Error reading body for article " << a << "\n";
                return 2;
            }
            for (size_t k = 0; k < b_len; ++k) {
                if (format == OutputFormat::kFull205UFP8) {
                    EmitTokenFull205(body_chunk[k], 1, ppmd, tok_buf, mask_buf, prior_buf, token_count);
                } else {
                    EmitTokenTopK(body_chunk[k], 1, top_k, diag_top16, ppmd, tok_buf, mask_buf, idx_buf, prob_buf, stats);
                    token_count = stats.count;
                }
            }

            if (format == OutputFormat::kFull205UFP8) {
                if (prior_buf.size() >= kWriteBufBytes) {
                    FlushFull205Buffers(no_write, fnv1a, f_tok, f_mask, f_priors, tok_buf, mask_buf, prior_buf);
                }
            } else {
                if (tok_buf.size() >= kTopKFlushChunk) {
                    FlushTopKBuffers(no_write, fnv1a, f_tok, f_mask, f_idx, f_prob, tok_buf, mask_buf, idx_buf, prob_buf);
                }
            }

            if ((a + 1) % 2000 == 0 || a + 1 == n_articles) {
                const double elapsed_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_start).count();
                const double pct = 100.0 * static_cast<double>(a + 1) / static_cast<double>(n_articles);
                const double tok_s = (elapsed_s > 0.0) ? (static_cast<double>(token_count) / elapsed_s) : 0.0;
                const double eta_s = (pct > 0.0) ? (elapsed_s * (100.0 - pct) / pct) : 0.0;
                std::cerr << std::fixed << std::setprecision(1)
                          << "[precompute_full205_ppmd] " << pct << "% articles=" << (a + 1) << "/" << n_articles
                          << " tokens=" << token_count
                          << " speed=" << (tok_s / 1000.0) << "k tok/s"
                          << " elapsed=" << (elapsed_s / 60.0) << "m"
                          << " eta=" << (eta_s / 60.0) << "m" << std::endl;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 2;
    }

    if (format == OutputFormat::kFull205UFP8) {
        FlushFull205Buffers(no_write, fnv1a, f_tok, f_mask, f_priors, tok_buf, mask_buf, prior_buf);
        std::cout << "n_tokens=" << token_count
                  << " format=full205_ufp8"
                  << " ppmd_mem_mb=" << mem_mb
                  << " ppmd_cutoff=" << cutoff
                  << " fnv1a=0x" << std::hex << std::setw(16) << std::setfill('0') << fnv1a
                  << std::dec << std::setfill(' ') << "\n";

        if (!no_write) {
            std::ofstream f_diag(out_dir + "/mass_diagnostic.json");
            f_diag << "{\n"
                   << "  \"format\": \"full205_ufp8\",\n"
                   << "  \"ppmd_mem_mb\": " << mem_mb << ",\n"
                   << "  \"ppmd_cutoff\": " << cutoff << ",\n"
                   << "  \"n_tokens\": " << token_count << "\n"
                   << "}\n";
            if (!f_diag) {
                std::cerr << "Error: failed writing mass_diagnostic.json in " << out_dir << "\n";
                return 2;
            }
        }
        return 0;
    }

    FlushTopKBuffers(no_write, fnv1a, f_tok, f_mask, f_idx, f_prob, tok_buf, mask_buf, idx_buf, prob_buf);

    const std::array<size_t, 3> fast_indices = {0, 1, 6};
    const std::array<size_t, 7> full_indices = {0, 1, 2, 3, 4, 5, 6};
    const size_t* diag_idx = diag_top16 ? fast_indices.data() : full_indices.data();
    const size_t diag_cnt = diag_top16 ? fast_indices.size() : full_indices.size();

    std::cout << "n_tokens=" << stats.count << " format=topk top_k=" << top_k;
    for (size_t n = 0; n < diag_cnt; ++n) {
        const size_t i = diag_idx[n];
        const int k = MassStats::kKs[i];
        const double p10 = MassStats::QuantileFromHist(stats.hist[i], stats.count, 0.10);
        std::cout << " mean_top" << k << "=" << stats.Mean(i)
                  << " p10_top" << k << "=" << p10
                  << " min_top" << k << "=" << stats.min_val[i];
    }
    std::cout << " fnv1a=0x" << std::hex << std::setw(16) << std::setfill('0') << fnv1a
              << std::dec << std::setfill(' ') << "\n";

    if (!no_write) {
        std::ofstream f_diag(out_dir + "/mass_diagnostic.json");
        f_diag << "{\n"
               << "  \"format\": \"topk\",\n"
               << "  \"ppmd_mem_mb\": " << mem_mb << ",\n"
               << "  \"ppmd_cutoff\": " << cutoff << ",\n"
               << "  \"n_tokens\": " << stats.count << ",\n"
               << "  \"top_k\": " << top_k;
        for (size_t n = 0; n < diag_cnt; ++n) {
            const size_t i = diag_idx[n];
            const int k = MassStats::kKs[i];
            const double p10 = MassStats::QuantileFromHist(stats.hist[i], stats.count, 0.10);
            f_diag << ",\n"
                   << "  \"mean_top" << k << "\": " << stats.Mean(i) << ",\n"
                   << "  \"p10_top" << k << "\": " << p10 << ",\n"
                   << "  \"min_top" << k << "\": " << stats.min_val[i];
        }
        f_diag << "\n}\n";
        if (!f_diag) {
            std::cerr << "Error: failed writing mass_diagnostic.json in " << out_dir << "\n";
            return 2;
        }
    }

    const double mean8 = stats.Mean(0);
    if (mean8 < min_mean_top8) {
        std::cerr << "FAIL: mean_top8 (" << mean8 << ") < --min-mean-top8 (" << min_mean_top8
                  << "). Re-run with --top-k 16 or inspect input alignment.\n";
        return 3;
    }

    return 0;
}

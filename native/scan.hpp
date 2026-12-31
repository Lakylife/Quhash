#pragma once

#include "quhash.hpp"

#include <chrono>
#include <future>
#include <optional>
#include <stdexcept>

namespace quhash {

struct ScanRequest {
    const std::uint64_t first;
    const std::uint32_t count;
    const unsigned workers;

    ScanRequest(std::uint64_t start, std::uint32_t size, unsigned threads)
        : first(start), count(size), workers(threads) {
        check_range(first, count);
        if (!workers || workers > 64 || workers > count)
            throw std::invalid_argument("Workers must be between 1 and min(64, count)");
    }
};

struct ScanProof {
    std::uint64_t nonce;
    Digest digest;
};

struct ScanPart {
    std::uint64_t first;
    std::uint32_t count;
    double elapsed_s{};
    std::uint32_t hits{};
    std::optional<ScanProof> proof{};
};

struct ScanResult {
    std::vector<ScanPart> parts;
    double elapsed_s{};
    std::uint32_t hits{};
    std::optional<ScanProof> proof;
};

// All requests share one immutable job. Only the worker handling a part writes
// its result. Reading futures in range order makes the winning nonce deterministic.
// Build the next job of an epoch from an existing full engine or scanner. It keeps
// the prepared table.
class Scanner {
    using Clock = std::chrono::steady_clock;
    const Context context_;
    const Engine engine_;

    static double seconds(Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    }

    ScanPart scan_part(std::uint64_t first, std::uint32_t count) const {
        ScanPart part{first, count};
        const auto start = Clock::now();
        for (std::uint32_t i = 0; i < count; ++i) {
            const auto nonce = first + i;
            const auto value = engine_.digest(nonce);
            if (value <= context_.target) {
                ++part.hits;
                if (!part.proof) part.proof = ScanProof{nonce, value};
            }
        }
        part.elapsed_s = seconds(start);
        return part;
    }

public:
    Scanner(const Context& context, Mode mode, unsigned setup_threads = 1)
        : context_(context), engine_(context, mode, setup_threads) {}
    Scanner(const Context& context, const Engine& source)
        : context_(context), engine_(source.reuse_table(context)) {}
    [[nodiscard]] Scanner reuse_table(const Context& context) const { return {context, engine_}; }
    [[nodiscard]] bool can_reuse_table(const Context& context) const {
        return engine_.can_reuse_table(context);
    }
    std::size_t table_bytes() const noexcept { return engine_.table_bytes(); }

    ScanResult scan(const ScanRequest& request) const {
        ScanResult result;
        result.parts.reserve(request.workers);
        // Futures from launch::async wait for their threads on destruction,
        // including when a later launch or a worker's get() throws.
        std::vector<std::future<ScanPart>> pending;
        pending.reserve(request.workers);
        const auto start = Clock::now();
        std::uint32_t offset = 0;
        for (unsigned i = 0; i < request.workers; ++i) {
            const auto size = request.count / request.workers + (i < request.count % request.workers);
            // Advance an offset, never an exclusive uint64 end past UINT64_MAX.
            pending.push_back(std::async(std::launch::async, &Scanner::scan_part, this,
                                         request.first + offset, size));
            offset += size;
        }
        for (auto& future : pending) {
            result.parts.push_back(future.get());
            const auto& part = result.parts.back();
            result.hits += part.hits;
            if (!result.proof && part.proof) result.proof = part.proof;
        }
        result.elapsed_s = seconds(start);
        if (result.proof && !Engine(context_, Mode::light).verify(
                                result.proof->nonce, result.proof->digest))
            throw std::runtime_error("Scan result disagrees with the light verifier");
        return result;
    }
};

}  // namespace quhash

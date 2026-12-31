#include "quhash.hpp"

#include <openssl/evp.h>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

namespace quhash {
namespace {

template <typename UInt>
std::array<std::uint8_t, sizeof(UInt)> big_endian(UInt n) {
    std::array<std::uint8_t, sizeof(UInt)> out{};
    for (auto it = out.rbegin(); it != out.rend(); ++it) {
        *it = static_cast<std::uint8_t>(n);
        n >>= 8;
    }
    return out;
}

// Each hasher owns its OpenSSL context. Reuse it across a row or a whole table.
class Hasher {
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx_{EVP_MD_CTX_new(), EVP_MD_CTX_free};
    std::unique_ptr<EVP_MD, decltype(&EVP_MD_free)> md_{EVP_MD_fetch(nullptr, "SHA256", nullptr), EVP_MD_free};

public:
    template <typename... Parts>
    Digest operator()(const Parts&... parts) {
        Digest result{};
        unsigned size = 0;
        if (!ctx_ || !md_ || EVP_DigestInit_ex(ctx_.get(), md_.get(), nullptr) != 1 ||
            !((EVP_DigestUpdate(ctx_.get(), parts.data(), parts.size()) == 1) && ...) ||
            EVP_DigestFinal_ex(ctx_.get(), result.data(), &size) != 1 || size != result.size()) {
            throw std::runtime_error("OpenSSL SHA-256 failed");
        }
        return result;
    }
};

Digest row(Hasher& hash, const Digest& seed, std::uint32_t index) {
    Digest value = hash(seed, big_endian(index));
    for (int pass = 1; pass < 32; ++pass) value = hash(value);
    return value;
}

// Rows are independent. Each thread fills its own range with a private hasher.
std::vector<Digest> prepare(const Digest& seed, std::uint32_t count, unsigned threads) {
    std::vector<Digest> rows(count);
    const auto fill = [&rows, &seed](std::uint32_t begin, std::uint32_t end) {
        Hasher hash;
        for (auto i = begin; i < end; ++i) rows[i] = row(hash, seed, i);
    };
    // Futures from launch::async wait for their threads before the rows go away.
    std::vector<std::future<void>> pending;
    pending.reserve(threads);
    std::uint32_t begin = 0;
    for (auto left = threads; left > 1; --left) {
        const auto end = begin + (count - begin) / left;
        try {
            pending.push_back(std::async(std::launch::async, fill, begin, end));
        } catch (const std::system_error& error) {
            if (error.code() != std::errc::resource_unavailable_try_again) throw;
            // Only launched ranges advance begin. The caller owns all remaining rows.
            break;
        }
        begin = end;
    }
    fill(begin, count);
    for (auto& part : pending) part.get();
    return rows;
}

std::uint32_t read_word(const Digest& state) {
    return (std::uint32_t{state[4]} << 24) | (std::uint32_t{state[5]} << 16) |
           (std::uint32_t{state[6]} << 8) | state[7];
}

}  // namespace

Engine::Engine(const Context& context, Mode mode, unsigned threads) : target_(context.target) {
    if (!context.network || target_ == Digest{} || (mode != Mode::full && mode != Mode::light)) {
        throw std::invalid_argument("Invalid network, target or mode");
    }
    if (!threads || threads > 64) throw std::invalid_argument("Threads must be between 1 and 64");
    switch (context.profile) {
        case Profile::demo:  width_ = 1u << 9;  break;
        case Profile::lab:   width_ = 1u << 15; break;
        case Profile::field: width_ = 1u << 22; break;
        default: throw std::invalid_argument("Unknown profile");
    }
    Hasher hash;
    const std::array<std::uint8_t, 1> id{static_cast<std::uint8_t>(context.profile)};
    seed_ = hash(std::string_view{"Quhash/1/epoch"}, id, big_endian(context.network),
                 big_endian(context.height / 4096u), context.anchor);
    work_ = hash(std::string_view{"Quhash/1/work"}, seed_, big_endian(context.height),
                 context.header, target_);
    if (mode == Mode::full) {
        shared_table_ = std::make_shared<const std::vector<Digest>>(prepare(seed_, 8u * width_, threads));
    }
}

bool Engine::can_reuse_table(const Context& context) const {
    return shared_table_ && same_epoch(Engine(context, Mode::light));
}

Engine Engine::reuse_table(const Context& context) const {
    if (!shared_table_) throw std::logic_error("A full engine is required to reuse a table");
    // Derive the new seed and work from the complete context without allocating rows.
    Engine next(context, Mode::light);
    if (!same_epoch(next)) {
        throw std::invalid_argument("Incompatible epoch, anchor, profile or network");
    }
    next.shared_table_ = shared_table_;
    return next;
}

Digest Engine::digest(std::uint64_t nonce) const {
    // Reuse one private OpenSSL context per calling thread across nonces.
    thread_local Hasher hash;
    Digest state = hash(work_, big_endian(nonce));
    for (unsigned pass = 0; pass < 4; ++pass) {
        const unsigned start = state[0] & 7u;
        const unsigned stride = (state[1] & 7u) | 1u;
        for (unsigned lane = 0; lane < 8; ++lane) {
            const unsigned bank = (start + lane * stride) & 7u;
            const auto index = bank * width_ + (read_word(state) & (width_ - 1));
            const Digest value = shared_table_ ? (*shared_table_)[index] : row(hash, seed_, index);
            state = hash(state, value);
        }
    }
    return hash(std::string_view{"Quhash/1/final"}, work_, state);
}

bool Engine::verify(std::uint64_t nonce, const Digest& claimed) const {
    return claimed <= target_ && digest(nonce) == claimed;
}

void check_range(std::uint64_t first, std::uint32_t count) {
    if (!count || count > 65536 || first > std::numeric_limits<std::uint64_t>::max() - (count - 1)) {
        throw std::invalid_argument("Invalid nonce range");
    }
}

std::vector<Digest> Engine::batch(std::uint64_t first, std::uint32_t count) const {
    check_range(first, count);
    std::vector<Digest> results;
    results.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) results.push_back(digest(first + i));
    return results;
}

}  // namespace quhash

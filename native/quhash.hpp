#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace quhash {

using Digest = std::array<std::uint8_t, 32>;
enum class Profile : std::uint8_t { demo = 0, lab = 1, field = 2 };
enum class Mode { light, full };

struct Context {
    Profile profile;
    std::uint32_t network;
    std::uint64_t height;
    Digest anchor;
    Digest header;
    Digest target;
};

// Supply the expected context independently of the proof. Only full mode
// allocates a table. A constructed engine can serve multiple read-only callers.
class Engine {
public:
    // Full mode splits table preparation across 1 to 64 threads.
    explicit Engine(const Context& context, Mode mode = Mode::light, unsigned threads = 1);
    // Recompute the job while sharing this full engine's immutable row storage.
    // A light source raises logic_error. An incompatible job raises invalid_argument.
    [[nodiscard]] Engine reuse_table(const Context& context) const;
    // Check whether reuse_table would accept a valid context.
    [[nodiscard]] bool can_reuse_table(const Context& context) const;
    bool shares_table_with(const Engine& other) const noexcept {
        return shared_table_ && shared_table_ == other.shared_table_;
    }
    Digest digest(std::uint64_t nonce) const;
    bool verify(std::uint64_t nonce, const Digest& claimed) const;
    std::vector<Digest> batch(std::uint64_t first, std::uint32_t count) const;
    // Count shared storage only once when estimating memory across engines.
    std::size_t table_bytes() const noexcept {
        return shared_table_ ? shared_table_->size() * sizeof(Digest) : 0;
    }

private:
    bool same_epoch(const Engine& other) const noexcept {
        return seed_ == other.seed_ && width_ == other.width_;
    }

    Digest seed_{}, work_{}, target_{};
    std::uint32_t width_{};
    std::shared_ptr<const std::vector<Digest>> shared_table_;
};

void check_range(std::uint64_t first, std::uint32_t count);

}  // namespace quhash

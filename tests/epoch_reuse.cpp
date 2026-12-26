#include "quhash.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace quhash;

// Keep checks active in Release builds.
void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

void reject(const Engine& source, const Context& other) {
    try {
        (void)source.reuse_table(other);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Accepted an incompatible context");
}

Engine test_reuse(const Context& base, const Context& next) {
    const Engine full(base, Mode::full);
    const Engine light(base);
    check(full.table_bytes() == 128u * 1024u, "Unexpected demo table size");
    check(light.table_bytes() == 0 && !light.shares_table_with(light), "Light mode owns rows");
    check(!full.shares_table_with(Engine(base, Mode::full)), "Unexpected global table cache");
    bool rejected = false;
    try {
        (void)light.reuse_table(next);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    check(rejected, "Light mode cannot supply an epoch table");

    auto header = base;
    header.header[0] = 9;
    auto target = base;
    target.target = {};
    target.target.back() = 1;
    const auto original = full.batch(0, 4);
    for (const auto& job : {header, target, next}) {
        const auto shared = full.reuse_table(job);
        check(shared.shares_table_with(full), "Storage was copied or rebuilt");
        check(shared.table_bytes() == full.table_bytes(), "Shared table size changed");
        const Engine reference(job);
        const auto results = shared.batch(0, 4);
        check(results != original && results == reference.batch(0, 4), "Incorrect job binding");
        check(shared.verify(0, results[0]) == reference.verify(0, results[0]), "Incorrect target");
    }
    auto incompatible = base;
    incompatible.network = 2;
    reject(full, incompatible);
    incompatible = base;
    incompatible.anchor[0] = 1;
    reject(full, incompatible);
    incompatible = base;
    incompatible.profile = Profile::field;
    reject(full, incompatible);
    incompatible = base;
    incompatible.height = 4095;
    reject(full, incompatible);
    incompatible.height = 8192;
    reject(full, incompatible);
    incompatible = base;
    incompatible.target = {};
    reject(full, incompatible);
    check(full.batch(0, 4) == original && original == light.batch(0, 4), "Source job changed");
    return full.reuse_table(next);
}
}  // namespace

int main() {
    try {
        quhash::Context first{quhash::Profile::demo, 1, 4096, {}, {}, {}};
        first.target.fill(0xff);
        auto last = first;
        last.height = 8191;
        const auto survivor = test_reuse(first, last);
        constexpr auto nonce = std::numeric_limits<std::uint64_t>::max();
        check(survivor.digest(nonce) == quhash::Engine(last).digest(nonce), "Table lifetime error");
        const auto earlier = survivor.reuse_table(first);
        check(earlier.shares_table_with(survivor) && earlier.table_bytes() != 0,
              "Shared storage lost after source destruction");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Epoch reuse failed | " << error.what() << '\n';
        return 1;
    }
}

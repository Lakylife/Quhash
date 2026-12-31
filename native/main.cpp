#include "quhash.hpp"
#include "scan.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <csignal>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace quhash;
using Clock = std::chrono::steady_clock;
using View = std::string_view;

template <class UInt>
UInt number(View input) {
    UInt result{};
    if (input.empty() || (input.size() > 1 && input.front() == '0'))
        throw std::invalid_argument("Expected a canonical unsigned integer");
    const auto end = input.data() + input.size();
    const auto parsed = std::from_chars(input.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end)
        throw std::invalid_argument("Invalid unsigned integer");
    return result;
}

Digest decode(View value) {
    if (value.size() != 64) throw std::invalid_argument("Expected 64 lowercase hex digits");
    const auto digit = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        throw std::invalid_argument("Invalid lowercase hex");
    };
    Digest out{};
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<std::uint8_t>(16 * digit(value[2*i]) + digit(value[2*i+1]));
    return out;
}

std::string encode(const Digest& value) {
    constexpr View chars = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (auto byte : value) {
        out.push_back(chars[byte >> 4]);
        out.push_back(chars[byte & 15]);
    }
    return out;
}

Profile profile(View value) {
    if (value == "demo") return Profile::demo;
    if (value == "lab") return Profile::lab;
    if (value == "field") return Profile::field;
    throw std::invalid_argument("Expected demo, lab or field");
}

Mode mode(View value) {
    if (value == "full") return Mode::full;
    if (value == "light") return Mode::light;
    throw std::invalid_argument("Expected light or full");
}

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void bench(const Context& context, View label, Mode backend, std::uint32_t count, unsigned runs) {
    check_range(0, count);
    if (!runs || runs > 30) throw std::invalid_argument("Choose 1 to 30 runs");
    const auto start = Clock::now();
    const Engine engine(context, backend);
    const auto setup = elapsed(start);
    const Engine light(context);
    constexpr auto last = std::numeric_limits<std::uint64_t>::max();
    if (engine.batch(last - (count - 1), count).back() != light.digest(last))
        throw std::runtime_error("Warm-up mismatch");
    std::vector<double> samples;
    std::vector<std::int64_t> starts_us;
    starts_us.reserve(runs);
    for (unsigned run = 0; run < runs; ++run) {
        const auto first = std::uint64_t{run} * count;
        // Use wall time only for alignment with an external power meter.
        const auto wall = std::chrono::system_clock::now().time_since_epoch();
        starts_us.push_back(std::chrono::duration_cast<std::chrono::microseconds>(wall).count());
        const auto begin = Clock::now();
        const auto results = engine.batch(first, count);
        const double seconds = elapsed(begin);
        if (seconds <= 0) throw std::runtime_error("Timer resolution too low");
        samples.push_back(seconds);
        for (auto i : {0u, count / 2, count - 1}) {
            if (results[i] != light.digest(first + i)) throw std::runtime_error("Batch mismatch");
        }
    }
    auto ordered = samples;
    std::sort(ordered.begin(), ordered.end());
    const auto middle = (ordered[(runs - 1) / 2] + ordered[runs / 2]) / 2;
    std::cout << std::setprecision(17) << R"({"protocol":"Quhash/1","profile":")" << label
              << R"(","device":"C++ CPU / )" << (backend == Mode::full ? "full" : "light")
              << R"(","table_bytes":)" << engine.table_bytes() << R"(,"setup_s":)" << setup
              << R"(,"batch_size":)" << count << R"(,"sample_start_unix_us":[)";
    for (unsigned i = 0; i < runs; ++i) std::cout << (i ? "," : "") << starts_us[i];
    std::cout << R"(],"samples_s":[)";
    for (unsigned i = 0; i < runs; ++i) std::cout << (i ? "," : "") << samples[i];
    std::cout << R"(],"median_attempts_s":)" << count / middle << "}\n";
}

void flush_output() {
    if (!std::cout.flush()) throw std::runtime_error("Unable to write command output");
}

void emit_scan(const Scanner& scanner, const ScanRequest& request, double setup) {
    const auto result = scanner.scan(request);
    std::cout << std::setprecision(17) << R"({"first":")" << request.first
              << R"(","count":)" << request.count << R"(,"workers":)" << request.workers
              << R"(,"elapsed_s":)" << result.elapsed_s << R"(,"setup_s":)" << setup
              << R"(,"table_bytes":)" << scanner.table_bytes() << R"(,"hits":)" << result.hits
              << R"(,"proof":)";
    if (result.proof) {
        std::cout << R"({"nonce":")" << result.proof->nonce << R"(","digest":")"
                  << encode(result.proof->digest) << R"("})";
    } else {
        std::cout << "null";
    }
    std::cout << R"(,"parts":[)";
    for (std::size_t i = 0; i < result.parts.size(); ++i) {
        const auto& part = result.parts[i];
        if (i) std::cout << ',';
        std::cout << R"({"first":")" << part.first << R"(","count":)" << part.count
                  << R"(,"elapsed_s":)" << part.elapsed_s << R"(,"hits":)" << part.hits << '}';
    }
    std::cout << "]}\n";
    flush_output();  // A persistent worker must deliver each reply before the next request.
}

ScanRequest parse_line(View line) {
    const auto a = line.find(' ');
    const auto b = a == View::npos ? View::npos : line.find(' ', a + 1);
    if (b == View::npos) throw std::invalid_argument("Expected FIRST COUNT WORKERS");
    return {number<std::uint64_t>(line.substr(0, a)),
            number<std::uint32_t>(line.substr(a + 1, b - a - 1)),
            number<unsigned>(line.substr(b + 1))};
}

void worker(const Context& context, Mode backend) {
    const auto start = Clock::now();
    const Scanner scanner(context, backend);
    double setup = elapsed(start);
    char buffer[64];
    while (std::cin.getline(buffer, sizeof(buffer))) {
        // gcount includes the newline when present. Preserve embedded NULs so
        // the canonical integer parser can reject them.
        const auto size = static_cast<std::size_t>(std::cin.gcount());
        View line(buffer, std::cin.eof() ? size : size - 1);
        if (!std::cin.eof() && !line.empty() && line.back() == '\r') line.remove_suffix(1);
        emit_scan(scanner, parse_line(line), setup);
        setup = 0;
    }
    if (std::cin.bad()) throw std::runtime_error("Unable to read worker input");
    if (!std::cin.eof()) throw std::invalid_argument("Worker input line is too long");
}

constexpr View usage =
    "quhash-native ACTION PROFILE NETWORK HEIGHT ANCHOR HEADER TARGET [ARGS]\n"
    "  digest NONCE\n  verify NONCE DIGEST\n  batch FIRST COUNT MODE\n  bench MODE COUNT RUNS\n"
    "  scan FIRST COUNT MODE WORKERS\n  worker MODE (read FIRST COUNT WORKERS per line)\n"
    "Profiles are demo, lab and field. Modes are light and full.\n";

}  // namespace

int main(int argc, char** argv) {
#ifdef SIGPIPE
    // Let a closed output pipe follow the same error path as a failed file write.
    std::signal(SIGPIPE, SIG_IGN);
#endif
    try {
        if (argc == 2 && View(argv[1]) == "--help") {
            std::cout << usage;
            flush_output();
            return 0;
        }
        if (argc < 9 || argc > 12) throw std::invalid_argument(std::string(usage));
        const View action = argv[1];
        const Context context{profile(argv[2]), number<std::uint32_t>(argv[3]),
                              number<std::uint64_t>(argv[4]), decode(argv[5]),
                              decode(argv[6]), decode(argv[7])};
        if (action == "digest" && argc == 9) {
            std::cout << encode(Engine(context).digest(number<std::uint64_t>(argv[8]))) << '\n';
        } else if (action == "verify" && argc == 10) {
            const auto nonce = number<std::uint64_t>(argv[8]);
            const auto claimed = decode(argv[9]);
            const bool valid = Engine(context).verify(nonce, claimed);
            std::cout << (valid ? "Valid proof.\n" : "Invalid proof.\n");
            flush_output();
            return valid ? 0 : 1;
        } else if (action == "batch" && argc == 11) {
            const auto first = number<std::uint64_t>(argv[8]);
            const auto count = number<std::uint32_t>(argv[9]);
            check_range(first, count);
            const Engine engine(context, mode(argv[10]));
            for (const auto& value : engine.batch(first, count)) std::cout << encode(value) << '\n';
        } else if (action == "scan" && argc == 12) {
            const ScanRequest request{number<std::uint64_t>(argv[8]), number<std::uint32_t>(argv[9]),
                                      number<unsigned>(argv[11])};
            const auto start = Clock::now();
            const Scanner scanner(context, mode(argv[10]));
            emit_scan(scanner, request, elapsed(start));
        } else if (action == "worker" && argc == 9) {
            worker(context, mode(argv[8]));
        } else if (action == "bench" && argc == 11) {
            bench(context, argv[2], mode(argv[8]), number<std::uint32_t>(argv[9]), number<unsigned>(argv[10]));
        } else {
            throw std::invalid_argument(std::string(usage));
        }
        flush_output();
        return 0;
    } catch (const std::invalid_argument& error) {
        std::cerr << "Input error | " << error.what() << '\n';
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "Native error | " << error.what() << '\n';
        return 3;
    }
}

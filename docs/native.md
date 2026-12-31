# Native Quhash/1

The [C++17 library](../native/quhash.hpp) implements the existing Quhash/1 rules. It uses OpenSSL 3 for SHA-256. It runs locally on the CPU. The standalone executable accepts fixed fields. The optional [Python runner](../native/runner.py) accepts the same JSON files as `quhash.py` and checks verification results against Python.

## Build and test

Use CMake 3.20 or newer, a C++17 compiler and the OpenSSL 3 development files. The build downloads no dependencies. From the repository root, run

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
python3 -m native.runner demo
```

CMake always builds a static library and a console executable. With `BUILD_TESTING` enabled, five CTest checks exercise the CLI and one checks parallel table preparation and shared epoch tables. The rejection check requires exit code 1 and the expected response. If CMake finds Python 3.10 or later it also runs the interoperability, parallel scan and persistent worker tests. The three-way comparison uses Node.js when installed.

- **Linux** requires OpenSSL headers and the Crypto library. Use a matching development package for the target architecture.
- **macOS** requires a C++17 toolchain and OpenSSL 3 for the selected architecture. If you have Homebrew's `openssl@3`, add `-DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)"` to the first command. The [recorded results](results.md) include a complete check on an Intel Mac.
- **Windows** can use a Visual Studio developer shell. Pass `-DOPENSSL_ROOT_DIR=C:/path/to/openssl` if needed. The OpenSSL runtime DLL must be available to the executable if linked dynamically. Use `py -3` for the examples.

The runner checks `build/` and `build/Release/`. Set `QUHASH_NATIVE` to the absolute path of a trusted build, or pass `--binary PATH` before the action to override it.

## Check the same proof three ways

In Bash or Zsh, run

```sh
python3 quhash.py example > context.json
python3 quhash.py solve context.json > proof.json
python3 quhash.py verify context.json proof.json
python3 -m native.runner verify context.json proof.json
node verify.mjs context.json proof.json
python3 -m native.runner digest context.json 182
```

All three verifiers should accept the demo proof. Its first valid nonce is 182. The context must come from the verifier's own trusted rules.

## Benchmark the CPU

```sh
python3 -m native.runner bench --mode light --profile demo --count 256 --runs 5
python3 -m native.runner bench --mode full --profile lab --count 2048 --runs 9
```

The light mode computes rows on demand. Full mode prepares a table in memory and reuses it across batches. The demo, lab and field profiles require 128 KiB, 8 MiB and 1 GiB of table storage respectively in full mode. The largest profile can take several minutes to prepare. Select it deliberately.

The benchmark runs all attempts on a single CPU thread. The CLI requests up to 64 hardware threads for full table preparation. The benchmark times setup separately, warms up, measures distinct nonce ranges and checks the first, middle and last digest of each batch in light mode outside the measured interval. The output works with the [energy comparison](energy.md). A wall-power reading is still needed for an energy measurement.

### Example field run

One [recorded CPU run](../examples/native-field.json) used a Linux x86-64 virtual environment, GCC 14.2, OpenSSL 3.5.10 and a release build. Preparing the 1 GiB table on one thread took 115.12 seconds. This run predates parallel preparation. The median throughput was 41,025 attempts per second across nine batches of 4,096 attempts. Other tasks were running on the same host. Power was not measured. This sample illustrates the output format and cannot establish performance on a different device.

```sh
python3 -m native.runner bench --profile field --mode full --count 4096 --runs 9
```

## Standalone CLI and C++ API

Run `quhash-native --help` to list the commands. Every action begins with six fields in the order `PROFILE NETWORK HEIGHT ANCHOR HEADER TARGET`. Use canonical unsigned decimal numbers and 64 lowercase hexadecimal digits per digest. Supply the following arguments after the context.

| Action | Remaining arguments | Output |
|---|---|---|
| `digest` | `NONCE` | One digest in lowercase hex |
| `verify` | `NONCE DIGEST` | Proof result |
| `batch` | `FIRST COUNT MODE` | One digest per line |
| `bench` | `MODE COUNT RUNS` | Timing JSON |
| `scan` | `FIRST COUNT MODE WORKERS` | One complete parallel scan with proof and per-worker counts |
| `worker` | `MODE` | One JSON reply per input line, either a scan or a new job |

The [scanner](../native/scan.hpp) uses one immutable engine and up to 64 workers per request. Each scanning thread reuses its own OpenSSL context across nonces.

Each batch needs at least one attempt per worker. The reply includes all part ranges, timings, hit counts and the lowest qualifying proof or null.

A persistent worker reads one request per line and exits on end of input. It accepts two kinds of lines.

```text
FIRST COUNT WORKERS
job HEIGHT ANCHOR HEADER TARGET
```

The first scans a range of the current job. The second replaces the job while keeping the profile and network from the command line. Send it for every new block. If the height and anchor belong to the same epoch, the worker keeps its table and continues within microseconds. Otherwise it releases the table and prepares a new one. The reply reports which case applied.

```json
{"height":"4097","table_reused":true,"table_bytes":1073741824,"setup_s":3.5e-06}
```

In every reply, `setup_s` covers the preparation since the previous reply. The first reply therefore includes the initial table. In light mode there is no table to keep, so `table_reused` is false. A malformed line ends the worker with exit code 2.

Exit codes are 0 for success, 1 for an invalid proof, 2 for malformed arguments and 3 for runtime errors. The CLI flushes standard output before returning a result and after each worker reply. A failed write returns 3, even when verifying an invalid proof. The Python runner preserves native exit codes 2 and 3.

Count is limited to 1 through 65,536, runs to 1 through 30, and each nonce must fit in an unsigned 64-bit integer.

CMake consumers can link the `Quhash::quhash` target after adding this project as a subdirectory. Include `quhash.hpp` and construct `quhash::Engine` with an independently assembled `quhash::Context`. Its default mode is light. In full mode an optional third argument sets the maximum number of preparation threads from 1 to 64. The default is one. The engine is bound to the context used at construction. Create a new engine when the job changes.

If the operating system cannot start another preparation thread because resources are limited, the calling thread fills all unassigned rows. Threads already running finish their own ranges. The engine still builds the full table and reports any errors from those threads. The worker count requested for a scan is unchanged.

## Share a table between jobs

When jobs use the same network, profile, epoch and anchor, prepare one full engine and reuse its read-only table. Assign each job its own verified context. For example, with two independently constructed contexts named `first` and `second`, use

```cpp
const quhash::Engine current(first, quhash::Mode::full);
const auto next = current.reuse_table(second);
const bool shared = next.shares_table_with(current);
const auto digests = next.batch(0, 64);
```

The new engine derives its own work input and target. It keeps the table alive even if the original engine goes out of scope. Each engine reports the logical table size through `table_bytes()`. Count a shared allocation once. Two separately constructed full engines allocate two tables.

Include `scan.hpp` to use `quhash::Scanner`. Pass a full engine to share its table, or derive the next scanner from the current one.

```cpp
const quhash::Scanner scanner(second, current);
const auto result = scanner.scan({0, 65536, 8});
const auto following = scanner.reuse_table(first);
```

Call `can_reuse_table(context)` on an engine or scanner to check a valid context first. An incompatible context raises `std::invalid_argument`. Calling `reuse_table` on a light engine raises `std::logic_error`. Build a fresh full engine when the epoch changes. A full table stays bound to its epoch seed. There is no global cache.

See the [epoch reuse test](../tests/epoch_reuse.cpp) for boundary and lifetime checks.

## Design references

[Ethash](https://ethereum.org/developers/docs/consensus-mechanisms/pow/mining/mining-algorithms/ethash/) and the [chfast/ethash shared epoch context](https://github.com/chfast/ethash/blob/master/include/ethash/global_context.hpp) inspired native table reuse. The C++ implementation uses explicit ownership and the existing Quhash/1 seed. The chfast project uses [Apache 2.0](https://github.com/chfast/ethash#license).

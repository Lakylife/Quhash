# Quhash

Quhash is an experimental proof-of-work library. It computes a digest for a given context and nonce, searches bounded nonce ranges and verifies proofs locally. The [Quhash/1 specification](docs/quhash.md) defines the byte encodings, epoch seed, table construction and test vector.

A caller supplies the expected profile, network ID, height, anchor, header and target. The verifier needs only that context and a proof containing a nonce and digest. It derives the epoch seed locally and computes the required rows on demand. No running service or account is required.

## Try the reference implementation

Use Python 3.10 or later. The reference CPU implementation uses the standard library.

```sh
python3 quhash.py demo
```

The first accepted nonce is `182`. The output should include `"verified": true`. To verify the same proof with both Python and Node.js, run these commands at the repository root. They write two local example files.

```sh
python3 quhash.py example > context.json
python3 quhash.py solve context.json > proof.json
python3 quhash.py verify context.json proof.json
node verify.mjs context.json proof.json
```

Use a context derived independently of the submitted proof. An application must decide which inputs it expects and how to obtain them.

When calling Python directly, build the engine from the context you will pass to `solve`.
If they disagree, `solve` raises `ValueError` before the first batch. A return value of
`None` means the search completed without finding a proof in the requested range.

## Use the JavaScript package

The npm package contains only the verifier. It has no dependencies and requires Node.js 20 or later.

```sh
npm install @lakylife/quhash
```

```js
import { digest, verify } from '@lakylife/quhash';

// Build the context yourself. Only the proof comes from the other party.
if (!verify(context, proof)) throw new Error('Invalid proof');
```

`verify` returns `false` for malformed input. `digest(context, nonce)` takes the nonce as a decimal string and returns 64 hexadecimal digits. It throws a `TypeError` for invalid input.

To check two files from a terminal, run `npx @lakylife/quhash context.json proof.json`.

## Choose an implementation

| Implementation | Use |
| --- | --- |
| [Python](quhash.py) | Reference digest, proof search and verification |
| [C++17](docs/native.md) | Static library, parallel CPU scans, reusable epoch tables and command-line tools |
| [JavaScript](verify.mjs) | Independent digest and verification with Node.js |
| [OpenCL, CUDA and Metal](docs/gpu.md) | Experimental device implementations with CPU verification of reported proofs |

Full mode prepares a table for repeated use. Light mode computes rows as needed. Both modes produce the same digest for a given context and nonce. The full table occupies 128 KiB for `demo`, 8 MiB for `lab` and 1 GiB for `field`, excluding runtime overhead. The selected profile is part of the proof rules.

## Build and test

For the complete CPU checks, install a C++17 compiler, CMake and CTest 3.20 or newer, OpenSSL 3 development files, Python and Node.js. See the [build instructions](docs/native.md#build-and-test) for platform details.

```sh
python3 -B tools/check.py
```

The checker builds the native library and executable, runs CTest, verifies the demo proof and runs the Python suite. This includes [published vectors](tests/test_quhash.py) and [cross-implementation checks](tests/test_native.py). The report lists any skipped device tests. Select a device explicitly to require its runtime test.

Use a maintained Node.js release such as 24. The verifier also supports Node.js 20,
including imports from standard input. The [CI workflow](.github/workflows/ci.yml)
tests both versions and exercises OpenCL on a CPU using PoCL in the Node.js 24 job.
For tests on physical devices, follow the [backend instructions](docs/gpu.md).

## Measure performance

```sh
python3 quhash.py bench --profile demo --backend full --count 1024 --runs 5
python3 -m native.runner bench --profile demo --mode full --count 1024 --runs 5
```

Compare runs using the same profile and batch size. Record setup time separately from steady-state throughput. The [energy guide](docs/energy.md) explains how to include external power measurements.

Hardware fairness, resistance to specialized devices and post-quantum security remain unproven. The test vectors establish implementation compatibility only. This prototype has no independent security certification.

## Results on real hardware

Each rate is the median of nine batches of 65,536 attempts.

| Device | Backend | Profile | Table preparation | Attempts per second |
| --- | --- | --- | ---: | ---: |
| NVIDIA GeForce GTX 1050 Ti | CUDA | `lab`, 8 MiB | 1.27 s | 2,612,057 |
| NVIDIA GeForce GTX 1050 Ti | CUDA | `field`, 1 GiB | 6.21 s | 2,471,434 |
| NVIDIA GeForce GTX 1050 Ti | OpenCL | `lab`, 8 MiB | 0.59 s | 2,614,016 |
| NVIDIA GeForce GTX 1050 Ti | OpenCL | `field`, 1 GiB | 9.04 s | 2,483,657 |
| AMD Radeon Pro 555X | Metal | `lab`, 8 MiB | 0.25 s | 2,280,592 |
| AMD Radeon Pro 555X | Metal | `field`, 1 GiB | 6.81 s | 2,238,262 |
| Intel Core i3-8100 | C++ | `field`, 1 GiB | 144.97 s | 52,433 |

The C++ benchmark computes attempts on one thread. Its figures are indicative because the processor did not hold a constant speed.

CUDA, OpenCL and Metal matched the CPU reference on these GPUs. On the GTX 1050 Ti, OpenCL divides the `field` table between four buffers because the card permits 64 KiB less in one allocation than the table needs. See the [recorded results](docs/results.md) for the conditions and raw data.

## License

Quhash is available under the [MIT License](LICENSE).

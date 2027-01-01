# Testing OpenCL, CUDA and Metal

The CUDA and Metal adapters use the existing [Quhash/1 kernels](../quhash.cl). They adapt the kernel arguments, data types, address spaces and dispatch indices for each platform. The CPU reference still verifies every reported proof.

Run these examples from the repository root in a virtual environment. Start with the small `demo` profile. Each adapter requires its own compatible hardware and driver. A missing backend stops the command.

For direct Python use, construct the job with `quhash.Job.parse(context)`. All three adapters validate the profile, table size, 32-byte inputs and positive target before device discovery. Explicit indices must be nonnegative integers.

## Search on the device

Every adapter offers two calls. `batch()` returns each digest and serves correctness checks. `search()` compares each digest with the target on the device, reads back one byte per nonce and returns the first qualifying nonce or `None`. It always checks the whole range.

`quhash.py solve` uses `search()` in launches of up to 65,536 nonces. Its `--count` can be larger, so one run can search a long range with a single table. For each launch, the adapter must return `None` or a Python integer in `[first, first + count)`. The host rejects a result outside that launch, even if it belongs to another batch in the same request. The CPU then recomputes and verifies the proof.

`quhash.py bench` times `search()` and adds `"timed": "search"` to its result. After each timed launch it compares the reported nonce with the digests of the same range, and three of these digests with the CPU reference. Older device results also timed the conversion of every digest to a Python object. Do not compare them with new ones.

## OpenCL

Install a suitable OpenCL 1.2 driver and the optional Python bindings. Select an index reported by the [OpenCL backend](../opencl_backend.py).

```sh
python3 -m pip install numpy pyopencl
python3 quhash.py devices --backend opencl
python3 quhash.py demo --backend opencl --device 0
python3 quhash.py bench --backend opencl --device 0 --profile lab --count 65536 --runs 9
```

The default selection requires a GPU. An explicit index also permits CPU OpenCL devices. Check the reported device type before interpreting measurements. The `field` table takes 1 GiB in addition to the other buffers. If the device permits less than the table size in one allocation, the backend divides the table between four buffers. A GeForce GTX 1050 Ti with 4 GB needs this for `field`.

On a CPU device the backend requests work groups of 64 nonces, because larger driver defaults can slow the kernels several times. A GPU driver keeps its own choice.

Threads can share an OpenCL instance. Each `batch()` or `search()` call holds the instance lock from kernel launch through the blocking readback because both the kernel arguments and the output buffer are shared. The [portable tests](../tests/test_opencl.py) exercise this behavior with a simulated device.

## Apple Metal

On a Mac with a compatible Metal device, install the [PyObjC Metal bindings](https://pypi.org/project/pyobjc-framework-Metal/). The default device is selected when `--device` is omitted.

```sh
python3 -m pip install pyobjc-framework-Metal
python3 quhash.py devices --backend metal
python3 quhash.py demo --backend metal
QUHASH_METAL_DEVICE=default python3 -B -m unittest -v tests.test_metal
python3 quhash.py bench --backend metal --profile lab --count 65536 --runs 9
```

The [Metal adapter](../gpu/metal.py) splits each 64-bit nonce into two 32-bit words. Its host tests exercise low-word carry, padded dispatches, command failures, memory limits and readback across multiple batches. The driver test also checks the maximum nonce and a batch spanning two dispatches.

## NVIDIA CUDA

Use an NVIDIA driver, NVRTC, NumPy and a [CuPy package matching the CUDA runtime](https://docs.cupy.dev/en/stable/install.html). For example, with an existing CUDA 12 toolkit use the following commands. Replace device index 0 with the desired index from the device listing.

```sh
python -m pip install cupy-cuda12x
python quhash.py devices --backend cuda
python quhash.py demo --backend cuda --device 0
python quhash.py bench --backend cuda --device 0 --profile lab --count 65536 --runs 9
```

To exercise the driver tests in PowerShell, run

```powershell
$env:QUHASH_CUDA_DEVICE="0"
python -B -m unittest -v tests.test_cuda
```

The [CUDA adapter](../gpu/cuda.py) uses 128 threads per block and explicit bounds for the last block. Its portable host test compares all 4,096 demo rows, 393 candidate digests and their search flags with Python. The real-device test uses the installed CuPy runtime.

### Compiler check without a GPU

Pass the absolute path to a trusted local [NVRTC library](https://docs.nvidia.com/cuda/nvrtc/index.html). Only select architectures supported by that compiler.

```sh
python tools/compile_cuda.py /absolute/path/to/libnvrtc.so.12 compute_75 compute_86 compute_90 compute_120
```

The tool compiles the adapted source to PTX in memory, confirms all three kernel entry points and reports `gpu_executed` as false. NVRTC 12.9 compiled all four targets and `compute_61` in the Linux development environment. The CUDA backend also passed its device test on a GeForce GTX 1050 Ti. See the [recorded results](results.md) for all three backends.

## Build and check the whole project

The [check command](../tools/check.py) runs the [native build](native.md), CTest, the proof demo and Python test discovery. It requires a C++17 compiler, CMake and CTest 3.20 or newer, OpenSSL 3 development files, Python and Node.js. Select only the devices present on your system.

```sh
python tools/check.py --json
python tools/check.py --metal-device default
python tools/check.py --cuda-device 0
python tools/check.py --opencl-device 0
```

The commands are alternatives. Each report lists every skipped test. Core tests and selected runtime tests must pass. Each selected backend also checks a small batch against the Python reference with the 8 MiB `lab` table, which requires multiple preparation launches. A CPU OpenCL device can check correctness but cannot supply GPU measurements.

For cross-platform testing, select the available devices on each host and collect the reports separately. Windows may skip the two host shader tests when their compiler environment is unavailable. The `--require-all` flag forbids every skip and requires OpenCL, CUDA and Metal on the same host.

Before comparing speeds, require a valid demo proof with nonce 182 and passing hardware checks. Use identical profiles and batch sizes. Record the device, driver, runtime, warm-up, batch durations, setup time and power source. See [energy measurements](energy.md).

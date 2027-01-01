# Results on real hardware

Each benchmark computed nine batches of 65,536 attempts. Power was not measured.

| Device | Backend | Profile | Table preparation | Median attempts per second | Raw data |
| --- | --- | --- | ---: | ---: | --- |
| NVIDIA GeForce GTX 1050 Ti, 4 GB | CUDA | `lab`, 8 MiB | 1.27 s | 2,612,057 | [JSON](../examples/cuda-lab.json) |
| NVIDIA GeForce GTX 1050 Ti, 4 GB | CUDA | `field`, 1 GiB | 6.21 s | 2,471,434 | [JSON](../examples/cuda-field.json) |
| NVIDIA GeForce GTX 1050 Ti, 4 GB | OpenCL | `lab`, 8 MiB | 0.59 s | 2,614,016 | [JSON](../examples/opencl-lab.json) |
| NVIDIA GeForce GTX 1050 Ti, 4 GB | OpenCL | `field`, 1 GiB | 9.04 s | 2,483,657 | [JSON](../examples/opencl-field.json) |
| AMD Radeon Pro 555X | Metal | `lab`, 8 MiB | 0.25 s | 2,280,592 | [JSON](../examples/metal-lab.json) |
| AMD Radeon Pro 555X | Metal | `field`, 1 GiB | 6.81 s | 2,238,262 | [JSON](../examples/metal-field.json) |
| Intel Core i3-8100 | C++ | `field`, 1 GiB | 144.97 s | 52,433 | [JSON](../examples/native-field-macos.json) |

The `field` table is 128 times larger than the `lab` table. The rate fell by 1.9 percent with Metal, 5.0 percent with OpenCL and 5.4 percent with CUDA.

## Windows computer

The CUDA runs used commit `7db3512` and the OpenCL runs used commit `24cb1cd`, both on 1 January 2027. The host had Windows 10 build 19045, an Intel Core 2 Quad Q9650, NVIDIA driver 582.66, Python 3.14.6, CuPy 14.3.0 with CUDA Runtime 12.9.79, PyOpenCL 2026.1.5 and NumPy 2.3.5. NumPy 2.6.0 requires processor instructions that this CPU does not support.

CUDA and OpenCL returned the same demo proof with nonce 182. Their device tests compared digests with the CPU reference across the 32-bit nonce boundary and at the end of the nonce range. Of the 17 tests selected at `7db3512`, 16 passed. The skipped test requires a POSIX C++17 compiler. All 11 OpenCL tests passed at `24cb1cd`.

The OpenCL driver permits 1,073,676,288 bytes in one allocation, which is 64 KiB less than the `field` table needs. The backend therefore divides this table between four buffers. With `lab`, one buffer and four buffers reached 2,649,632 and 2,650,522 attempts per second on this card. CUDA does not have this limit.

## Intel iMac

These runs used commit `01e2494` on 31 December 2026. The host had Darwin 24.6.0, Python 3.15.2, PyObjC 13.1, CMake 4.5.2 and OpenSSL 3.5.10.

The C++ benchmark requests every hardware thread for table preparation and computes attempts on one thread. Its figures are indicative because the processor did not hold a constant speed. The batches took between 1.21 and 1.57 seconds.

The [complete project check](gpu.md#build-and-check-the-whole-project) passed with the Metal device selected. It ran all seven CTest checks and 83 of 85 Python tests. The two skipped tests require an NVIDIA GPU and a selected OpenCL device.

The Metal device test compared digests with the CPU reference across launch boundaries and at the end of the nonce range. It also confirmed nonce 182 for the demo profile and prepared the `lab` table.

## Not yet verified on hardware

- OpenCL has not run on an AMD or Intel GPU.
- The complete project check has not been recorded on Windows.

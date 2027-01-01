# Results on real hardware

Each benchmark computed nine batches of 65,536 attempts. Power was not measured.

| Device | Backend | Profile | Table preparation | Median attempts per second | Raw data |
| --- | --- | --- | ---: | ---: | --- |
| NVIDIA GeForce GTX 1050 Ti, 4 GB | CUDA | `lab`, 8 MiB | — | 2,612,000 | — |
| NVIDIA GeForce GTX 1050 Ti, 4 GB | CUDA | `field`, 1 GiB | — | 2,471,000 | — |
| NVIDIA GeForce GTX 1050 Ti, 4 GB | OpenCL | `lab`, 8 MiB | — | 2,582,000 | — |
| AMD Radeon Pro 555X | Metal | `lab`, 8 MiB | 0.25 s | 2,280,592 | [JSON](../examples/metal-lab.json) |
| AMD Radeon Pro 555X | Metal | `field`, 1 GiB | 6.81 s | 2,238,262 | [JSON](../examples/metal-field.json) |
| Intel Core i3-8100 | C++ | `field`, 1 GiB | 144.97 s | 52,433 | [JSON](../examples/native-field-macos.json) |

The `field` table is 128 times larger than the `lab` table. The rate fell by 1.9 percent with Metal and by about 5 percent with CUDA.

## Windows computer

The host had Windows 10, an Intel Core 2 Quad Q9650 and NVIDIA driver 582.66. The NVIDIA rates are rounded to the nearest thousand. Their preparation times and raw output are not recorded here yet.

CUDA and OpenCL confirmed nonce 182 for the demo profile, and their results matched the CPU reference. Of the 17 selected tests, 16 passed. The skipped test requires a POSIX C++17 compiler.

OpenCL could not run the `field` profile. This card permits 64 KiB less in one allocation than the table needs. CUDA does not have this limit.

## Intel iMac

These runs used commit `01e2494` on 31 December 2026. The host had Darwin 24.6.0, Python 3.15.2, PyObjC 13.1, CMake 4.5.2 and OpenSSL 3.5.10.

The C++ benchmark requests every hardware thread for table preparation and computes attempts on one thread. Its figures are indicative because the processor did not hold a constant speed. The batches took between 1.21 and 1.57 seconds.

The [complete project check](gpu.md#build-and-check-the-whole-project) passed with the Metal device selected. It ran all seven CTest checks and 83 of 85 Python tests. The two skipped tests require an NVIDIA GPU and a selected OpenCL device.

The Metal device test compared digests with the CPU reference across launch boundaries and at the end of the nonce range. It also confirmed nonce 182 for the demo profile and prepared the `lab` table.

## Not yet verified on hardware

- OpenCL has not run the `field` profile on a GPU.
- OpenCL has not run on an AMD or Intel GPU.
- The complete project check has not been recorded on Windows.

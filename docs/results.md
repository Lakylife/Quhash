# Results on real hardware

These runs used commit `01e2494` on 31 December 2026. Each benchmark computed nine batches of 65,536 attempts. Power was not measured.

| Device | Backend | Profile | Table preparation | Median attempts per second | Raw data |
| --- | --- | --- | ---: | ---: | --- |
| AMD Radeon Pro 555X | Metal | `lab`, 8 MiB | 0.25 s | 2,280,592 | [JSON](../examples/metal-lab.json) |
| AMD Radeon Pro 555X | Metal | `field`, 1 GiB | 6.81 s | 2,238,262 | [JSON](../examples/metal-field.json) |
| Intel Core i3-8100 | C++ | `field`, 1 GiB | 144.97 s | 52,433 | [JSON](../examples/native-field-macos.json) |

The host was an Intel iMac with Darwin 24.6.0, Python 3.15.2, PyObjC 13.1, CMake 4.5.2 and OpenSSL 3.5.10.

The `field` table is 128 times larger than the `lab` table. The Metal rate fell by 1.9 percent.

The C++ benchmark requests every hardware thread for table preparation and computes attempts on one thread. Its figures are indicative because the processor did not hold a constant speed. The batches took between 1.21 and 1.57 seconds.

## Checks that passed

The [complete project check](gpu.md#build-and-check-the-whole-project) passed on the same host with the Metal device selected. It ran all seven CTest checks and 83 of 85 Python tests. The two skipped tests require an NVIDIA GPU and a selected OpenCL device.

The Metal device test compared digests with the CPU reference across launch boundaries and at the end of the nonce range. It also confirmed nonce 182 for the demo profile and prepared the `lab` table.

## Not yet verified on hardware

- The CUDA backend has been compiled with NVRTC but has not run on an NVIDIA GPU.
- The OpenCL backend has run only on a CPU through PoCL.
- No Windows run has been recorded.

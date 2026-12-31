# Compare energy use

```sh
python -m benchmarks.energy examples/power.json
```

The supplied [manifest](../examples/power.json) is fictional. It demonstrates how a higher attempt rate can coincide with lower energy efficiency.

Compare runs with the same protocol, profile and batch size. Python and native CPU benchmarks set `timed` to `digests` because they return every digest. OpenCL, CUDA and Metal benchmarks set it to `search` because they check the target on the device and return the first qualifying nonce or no match. Both compute every attempt in the batch, so one report can compare a CPU with a GPU. It names the timed operation of each device.

Older files that omit `timed` can be compared only with other files that omit it. The report labels these runs `unspecified (legacy)`. Check how they were measured before drawing conclusions. An explicit `null` or an unknown value is invalid.

For a new measurement, save a benchmark result and record average whole-system power over the timed batches with an external meter. The following example uses the CPU and excludes setup from the timed samples.

```sh
python quhash.py bench --profile lab --backend full --count 4096 --runs 9 > cpu.json
```

Both Python and native benchmarks report `sample_start_unix_us` in the same order as
`samples_s`. For batch `i`, start at `sample_start_unix_us[i] / 1_000_000` UTC seconds
since the Unix epoch and include the next `samples_s[i]` seconds. Durations use a
monotonic clock. Exclude the gaps between batches, which contain correctness checks.
Synchronize the meter and host clocks, then weight each batch's average power by
its duration. If the meter cannot resolve the intervals, use longer batches or
mark the result as estimated. Older benchmark files without timestamps still load.

Save a manifest beside the benchmark result. The sample wattage below is an estimate. Replace it with your reading and change the source to `measured` only if all inputs were measured.

```json
{
  "source": "estimated",
  "devices": [
    {"label": "CPU run", "wall_watts": 100, "bench": "cpu.json"}
  ]
}
```

Run `python -m benchmarks.energy manifest.json`. The calculation divides all timed attempts by total joules. Total joules equal the sum of the sample durations in seconds multiplied by average wall watts. This tool cannot read a power meter or validate the stated wattage.

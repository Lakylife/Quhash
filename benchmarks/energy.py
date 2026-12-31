"""Offline comparison of Quhash benchmark results and user-supplied wall power."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from quhash import PROFILES, require


SOURCES = {
    "synthetic": "SYNTHETIC EXAMPLE | All input values are fictional.",
    "estimated": "ESTIMATES | One or more inputs are estimates.",
    "measured": "USER-REPORTED MEASUREMENTS | Power readings are supplied separately.",
}


def read_json(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON field")
        return obj

    require(path.is_file(), f"Expected a local JSON file at {path}")
    with path.open("rb") as stream:
        raw = stream.read(1024 * 1024 + 1)
    require(len(raw) <= 1024 * 1024, "JSON file exceeds 1 MiB")
    return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)


def positive(value, name):
    require(type(value) in (int, float) and isfinite(value) and value > 0,
            f"{name} must be a finite positive number")
    return value


def text(value, name):
    require(isinstance(value, str) and value.strip() and value.isprintable(),
            f"Expected a printable {name}")
    return value.strip()


def measure(bench, watts):
    """Use total timed work and energy, not the median of per-batch efficiencies."""
    require(isinstance(bench, dict), "Expected a benchmark object")
    protocol = bench.get("protocol")
    profile = bench.get("profile")
    batch = bench.get("batch_size")
    timed = bench.get("timed")
    require(protocol == "Quhash/1", "Expected protocol Quhash/1")
    require(isinstance(profile, str) and profile in PROFILES, "Unknown benchmark profile")
    require(type(batch) is int and 1 <= batch <= 65536, "Invalid batch_size")
    require("timed" not in bench or timed in ("digests", "search"),
            "Expected timed to be digests or search")
    device = text(bench.get("device"), "benchmark device")
    samples = bench.get("samples_s")
    require(isinstance(samples, list) and 1 <= len(samples) <= 30, "Expected 1 to 30 samples_s")
    for sample in samples:
        positive(sample, "Sample duration")
    positive(watts, "wall_watts")
    rate = positive(bench.get("median_attempts_s"), "median_attempts_s")
    # bench rounds seconds to seven decimals and the reported rate to two.
    mid = median(samples)
    require(abs(rate * mid - batch) <= 0.005 * mid + (rate + 0.005) * 5e-8 + 1e-9,
            "Reported median rate disagrees with batch size and sample times")
    energy = positive(sum(samples) * watts, "Total energy")
    work = batch * len(samples)
    return (protocol, profile, batch), {
        "device": device, "timed": timed, "watts": watts, "median": rate,
        "attempts_per_joule": positive(work / energy, "Attempts per joule"),
        "joules_per_attempt": positive(energy / work, "Joules per attempt"),
    }


def compare(manifest, directory=Path(".")):
    require(isinstance(manifest, dict), "Expected a JSON object")
    source = manifest.get("source")
    require(isinstance(source, str) and source in SOURCES,
            "Declare source as measured, estimated or synthetic")
    entries = manifest.get("devices")
    require(isinstance(entries, list) and entries, "Expected at least one device")
    context = None
    results = []
    labels = set()
    for entry in entries:
        require(isinstance(entry, dict), "Expected a device entry")
        bench = entry.get("bench")
        if isinstance(bench, str):
            bench = read_json(directory / bench)
        key, row = measure(bench, entry.get("wall_watts"))
        require(context is None or key == context,
                "All devices must use the same protocol, profile and batch_size")
        # CPUs time returned digests and devices time their own search. Both cover every
        # attempt. A file without the field may also include conversion overhead.
        require(not results or (row["timed"] is None) == (results[0]["timed"] is None),
                "Compare files without a timed field separately")
        context = key
        label = text(entry.get("label", row["device"]), "device label")
        require(label.casefold() not in labels, "Use a unique label for each device")
        labels.add(label.casefold())
        results.append(dict(row, label=label))
    return source, context, results


def report(source, context, results):
    protocol, profile, batch = context
    print(SOURCES[source])
    print(f"{protocol} | Profile {profile} | {batch} attempts per batch")
    print("Energy estimates use average system power at the wall over all timed batches.")
    print("Setup, warm-up and correctness checks are excluded. This tool does not measure power.")
    if len({row["timed"] for row in results}) > 1:
        print("Digests and search both compute every attempt. Search returns only the first hit.")
    for row in results:
        print(f"\n{row['label']}" + (f" ({row['device']})" if row['label'] != row['device'] else ""))
        print(f"  Timed operation | {row['timed'] or 'unspecified (legacy)'}")
        print(f"  {row['watts']:.6g} W at the wall | {row['median']:.6g} median attempts/s")
        print(f"  {row['attempts_per_joule']:.6g} attempts/J | {row['joules_per_attempt']:.6g} J/attempt")


def main():
    parser = argparse.ArgumentParser(
        description="Compare Quhash bench results using average wall power for each system.",
        epilog="Use one source per file. Supply a bench object or its JSON path relative "
               "to the input file. Mark the entire comparison estimated if any input is estimated.",
    )
    parser.add_argument("manifest", type=Path, help="See examples/power.json for the format")
    path = parser.parse_args().manifest
    try:
        report(*compare(read_json(path), path.parent))
    except (OSError, ValueError, OverflowError, RecursionError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

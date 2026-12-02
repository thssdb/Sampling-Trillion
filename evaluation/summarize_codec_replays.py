"""Summarize a paired codec, component or block-access replay from the public drivers."""
import argparse
from collections import defaultdict
import csv
from itertools import product
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

# Replay policy -> (paper method, storage file stem)
CODECS = {
    "raw": ("Raw", "raw"), "gorilla": ("Gorilla + LZ4", "gorilla"), "zstd": ("Zstd", "zstd_page"),
    "fpzip": ("FPZIP", "fpzip_page"), "chimp": ("Chimp", "chimp_page"), "camel": ("Camel-F32", "camel_page"),
    "alp": ("ALP", "alp_page"), "plain": ("PLAIN + LZ4", "plain"), "ours": ("Ours", "full"),
}
COMPONENTS = {
    "full": "full", "no-dictionary": "no_dictionary", "no-coordinates": "no_coordinates",
    "no-integer-deltas": "no_rank_delta", "no-integer-zstd": "no_rank_zstd",
}
ACCESS = ("Full payload + all blocks", "Full payload + hit blocks", "Hit range + hit blocks")
OUTPUT = {
    "codecs": "trillion_weighted_components/codec_storage_sampling.csv",
    "components": "trillion_weighted_components/summary.csv",
    "block-access": "same_codec_access/summary.csv",
}


def records(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        yield from csv.DictReader(stream)


def paired_times(path):
    groups = defaultdict(dict)
    identities = {}
    batches, repeats = set(), set()
    for row in records(path):
        policy = row["policy"]
        batch, repeat = int(row["batch"]), int(row["repeat"])
        key = batch, repeat
        if key in groups[policy]:
            raise ValueError(f"Duplicate {policy} observation for {key}")
        digest = row["training_sha256"]
        identity = digest, int(row["windows"])
        if len(digest) != 64 or identity[1] < 1 or identities.setdefault(batch, identity) != identity:
            raise ValueError(f"Training output or window count differs for batch {batch}")
        ms, native = float(row["sampling_ms"]), float(row["native_ms"])
        if not (isfinite(ms) and isfinite(native) and 0 <= native <= ms):
            raise ValueError(f"Invalid replay times for {policy} at {key}")
        groups[policy][key] = row
        batches.add(batch)
        repeats.add(repeat)
    if not groups or batches != set(range(len(batches))) or repeats != set(range(len(repeats))):
        raise ValueError("Expected contiguous batch and repeat IDs starting at zero")
    expected = set(product(batches, repeats))
    if any(set(g) != expected for g in groups.values()):
        raise ValueError("Policies have different or missing batch/repeat observations")
    return groups


def storage_table(path):
    result = {}
    for row in records(path):
        stem = row["stem"]
        if stem in result:
            raise ValueError(f"Duplicate storage row for {stem}")
        raw, body, pages = (int(row[k]) for k in ("raw_float_bytes", "physical_value_page_bytes", "pages"))
        if (min(raw, body, pages) <= 0 or not isclose(raw / body, float(row["value_page_ratio"]))
            or int(row["directory_bytes"]) != 16 * pages
            or int(row["total_bytes"]) != int(row["tsfile_bytes"]) + int(row["directory_bytes"])):
            raise ValueError(f"Inconsistent storage totals for {stem}")
        result[stem] = row
    return result


def summarize(args):
    groups = paired_times(args.replays)
    if args.study == "codecs" and not groups.keys() <= CODECS.keys():
        raise ValueError("Unknown codec policy")
    if args.study == "components" and groups.keys() != COMPONENTS.keys():
        raise ValueError("Run full and all four component variants in one paired replay")
    if args.study == "block-access" and set(groups) != set(ACCESS):
        raise ValueError("All three same-file access policies are required")
    if (args.storage is None) != (args.study == "block-access"):
        raise ValueError("Provide --storage for codecs and components only")
    sizes = storage_table(args.storage) if args.storage else {}
    rows = []
    population = None
    for policy, group in groups.items():
        runs = group.values()
        ms = median(float(r["sampling_ms"]) for r in runs)
        if args.study == "block-access":
            rows.append(dict(policy=policy, replays=len(runs), sampling_median_ms=ms,
                             native_median_ms=median(float(r["native_ms"]) for r in runs),
                             mean_requested_bytes=mean(int(r["requested_bytes"]) for r in runs),
                             mean_requests=mean(int(r["requests"]) for r in runs)))
            continue
        if args.study == "codecs":
            method, stem = CODECS[policy]
            if policy == "ours":
                stem = args.ours_stem
        else:
            stem = f"{policy}-w{args.width}-a{args.allowance}"
        if stem not in sizes:
            raise ValueError(f"Storage CSV is missing {stem}")
        entry = sizes[stem]
        current = int(entry["pages"]), int(entry["raw_float_bytes"])
        if population is not None and population != current:
            raise ValueError("Selected methods have different source page or original byte counts")
        population = current
        if args.study == "codecs":
            rows.append(dict(method=method, value_page_ratio=entry["value_page_ratio"], median_ms=ms,
                             total_disk_bytes=entry["total_bytes"], replays=len(runs)))
        else:
            rows.append(dict(configuration=COMPONENTS[policy], value_page_ratio=entry["value_page_ratio"],
                             sampling_ms_batch=ms, replays=len(runs)))
    target = args.results / OUTPUT[args.study]
    if target.resolve() in {p.resolve() for p in (args.replays, args.storage) if p is not None}:
        raise ValueError("The summary destination must differ from the input CSV files")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w" if args.overwrite else "x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=OUTPUT)
    parser.add_argument("--replays", type=Path, required=True, help="Output of replay/replay.py for one study")
    parser.add_argument("--storage", type=Path, help="CSV from replay/baselines/storage.py on the same fixture")
    parser.add_argument("--results", type=Path, required=True, help="External results root for plot_figures.py")
    parser.add_argument("--ours-stem", default="full", help="Same --stem as the codec comparison replay")
    parser.add_argument("--width", type=int, default=1024, help="Width used for the component variants")
    parser.add_argument("--allowance", type=int, default=10, help="Allowance used for the component variants")
    parser.add_argument("--overwrite", action="store_true")
    summarize(parser.parse_args())

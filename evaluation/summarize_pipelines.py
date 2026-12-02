"""Summarize the TsFile lookup and optional matched-source Arrow tree benchmarks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


def measurements(path, method, expected, *, mixed=False):
    indexed = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != method:
                if mixed:
                    continue
                raise ValueError(f"Unexpected method in {path}: {row['method']}")
            key = int(row["batch"]), int(row["repeat"])
            if key in indexed:
                raise ValueError(f"Duplicate {method} observation {key}")
            indexed[key] = row
    if indexed.keys() != expected:
        raise ValueError(f"{path}: {method} does not cover the expected batches and repeats")
    return indexed


def require_match(left, right, fields, context):
    for field in fields:
        if left[field] != right[field]:
            raise ValueError(f"{context}: {field} differs")


def summarize(args):
    if args.batches < 1 or args.repeats < 1:
        raise ValueError("Batch and repeat counts must be positive")
    expected = {(b, r) for b in range(args.batches) for r in range(args.repeats)}
    groups, setups = {}, {}
    for method in ("ordinal", "name_tree"):
        groups[method] = measurements(args.lookup / f"{method}_batches.csv", method, expected)
        setups[method] = json.loads((args.lookup / f"{method}_setup.json").read_text())
        if setups[method]["method"] != method:
            raise ValueError(f"Wrong method in {method}_setup.json")
    require_match(setups["ordinal"], setups["name_tree"],
                  ("datasets", "files", "eligible_points", "corpus_bytes", "mixture"), "TsFile inputs")

    if args.arrow:
        groups["arrow_tree"] = measurements(args.arrow, "arrow_tree", expected)
        setups["arrow_tree"] = json.loads(args.arrow.with_suffix(".setup.json").read_text())
        arrow = setups["arrow_tree"]
        if arrow["method"] != "arrow_tree" or arrow["sources"] != setups["ordinal"]["datasets"]:
            raise ValueError("Arrow setup does not match the expected tree reader and source count")
    if args.arrow_reference and not args.arrow:
        raise ValueError("--arrow-reference requires --arrow")
    reference = (measurements(args.arrow_reference, "arrow_training", expected, mixed=True)
                 if args.arrow_reference else None)

    probs = np.asarray(setups["ordinal"]["mixture"], dtype=float)
    for batch in range(args.batches):
        # The two drivers hash the same source positions using different integer widths.
        ids = np.random.default_rng([42, batch]).choice(len(probs), size=2048, p=probs)
        digests = {dtype: hashlib.sha256(ids.astype(dtype).tobytes()).hexdigest()
                   for dtype in ("<i4", "<i8")}
        for rep in range(args.repeats):
            key = batch, rep
            for method, rows in groups.items():
                row = rows[key]
                arrow = method == "arrow_tree"
                if row["dataset_sha256"] != digests["<i8" if arrow else "<i4"]:
                    raise ValueError(f"{method} {key}: source draw does not match the TsFile mixture")
                require_match(row, rows[batch, 0], ("output_sha256", "requested_points"), f"{method} {key}")
                if arrow:
                    require_match(row, rows[batch, 0], ("plan_sha256",), f"Arrow tree {key}")
                    if int(row["windows"]) != len(ids):
                        raise ValueError(f"Arrow batch {key} has an unexpected window count")
                    for field in ("lookup_bytes", "ready_pss_bytes"):
                        if int(row[field]) != int(setups[method][field]):
                            raise ValueError(f"Arrow setup and timing disagree on {field}")
                    if reference is not None:
                        require_match(row, reference[key], ("plan_sha256", "output_sha256", "dataset_sha256"),
                                      f"Arrow tree and training reference {key}")
            require_match(groups["ordinal"][key], groups["name_tree"][key],
                          ("output_sha256", "requested_points"), f"Paired TsFile windows {key}")

    result = []
    for method, observations in groups.items():
        meta = setups[method]
        arrow = method == "arrow_tree"
        elapsed = "total_s" if arrow else "seconds"
        result.append(dict(method=method, lookup_bytes=meta["lookup_bytes" if arrow else "directory_bytes"],
                           ready_pss_bytes=meta["ready_pss_bytes"],
                           batch_seconds=mean(float(r[elapsed]) for r in observations.values()),
                           cpu_seconds=mean(float(r["cpu_s"]) for r in observations.values())))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w" if args.overwrite else "x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--lookup", required=True, type=Path, help="Directory from sampling.timebench_format_tsfile")
    cli.add_argument("--arrow", type=Path, help="Arrow tree timing CSV; its sibling .setup.json is required")
    cli.add_argument("--arrow-reference", type=Path, help="Optional reference CSV from sampling.timebench_arrow")
    cli.add_argument("--batches", type=int, default=4)
    cli.add_argument("--repeats", type=int, default=2)
    cli.add_argument("--output", type=Path, required=True, help="Output summary CSV")
    cli.add_argument("--overwrite", action="store_true", help="Replace an existing summary after validating inputs")
    summarize(cli.parse_args())

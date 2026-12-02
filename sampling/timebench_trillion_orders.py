"""Replay the audited trillion-point TsFile batches under three physical read orders."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from .metrics import digest
from .sampler import DirectorySampler
from .timebench_format_tsfile import cpu_seconds, physical_read_bytes

ORDERS = ("random", "sequential", "coalesced")


def sample(sampler, batch, order, pids):
    rng = np.random.default_rng([42, batch])
    disk = physical_read_bytes(pids)
    cpu = cpu_seconds(pids)
    start = perf_counter()
    windows = sampler.plan(rng, 2048)
    values, metrics = sampler.engine.values(windows, order)
    samples = [sampler.fmt.format(w, x) for w, x in zip(windows, values)]
    elapsed = perf_counter() - start
    cpu_time = cpu_seconds(pids) - cpu
    disk_bytes = physical_read_bytes(pids) - disk
    positions = [[w.path, w.table, w.key, w.length, w.start, w.width] for w in windows]
    plan_hash = sha256(json.dumps(positions, separators=(",", ":")).encode()).hexdigest()
    return dict(order=order, batch=batch, seconds=elapsed, cpu_s=cpu_time,
                storage_read_bytes=disk_bytes, requested_points=sum(w.width for w in windows),
                plan_sha256=plan_hash, output_sha256=digest(samples), **metrics)


def write_table(path, rows):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(config, control, dest):
    dest.mkdir(parents=True, exist_ok=True)
    reference = {}
    for record in csv.DictReader((control / "ordinal_batches.csv").open()):
        key = int(record["batch"])
        pair = (record["output_sha256"], int(record["requested_points"]))
        if reference.setdefault(key, pair) != pair:
            raise ValueError("Inconsistent reference batch")
    if sorted(reference) != list(range(4)):
        raise ValueError("Expected four reference batches")
    reference_setup = json.loads((control / "ordinal_setup.json").read_text())
    start = perf_counter()
    sampler = DirectorySampler(config, "ordinal")
    try:
        setup_s = perf_counter() - start
        pids = [os.getpid(), sampler.engine.proc.pid]
        eligible = sum(int(m.sum()) for m in sampler.mass)
        if eligible != reference_setup["eligible_points"]:
            raise ValueError("Different eligible corpus")
        print("ready", setup_s, eligible, sorted(os.sched_getaffinity(0)), flush=True)
        sample(sampler, 4, "coalesced", pids)
        rows = []
        for batch, expected in sorted(reference.items()):
            plan_hash = None
            for warm in range(2):
                row = sample(sampler, batch, "coalesced", pids)
                if (row["output_sha256"], row["requested_points"]) != expected:
                    raise ValueError(f"Reference mismatch during priming, batch {batch}")
                plan_hash = row["plan_sha256"]
            sequence = ORDERS[batch % 3:] + ORDERS[:batch % 3]
            for repeat, orders in enumerate((sequence, tuple(reversed(sequence)))):
                for position, order in enumerate(orders):
                    row = sample(sampler, batch, order, pids)
                    if ((row["output_sha256"], row["requested_points"]) != expected or
                            row["plan_sha256"] != plan_hash):
                        raise ValueError(f"Read order changed batch {batch}")
                    rows.append(dict(repeat=repeat, position=position, **row))
            print("verified", batch, flush=True)
        write_table(dest / "paired.csv", rows)
        metrics = ("seconds", "cpu_s", "file_switches", "payload_requests", "payload_transfer_bytes",
                   "storage_read_bytes", "backward_seeks", "pages_decoded", "page_rows_decoded")
        summary = []
        for order in ORDERS:
            group = [r for r in rows if r["order"] == order]
            summary.append(dict(order=order, observations=len(group),
                                **{k: mean(r[k] for r in group) for k in metrics}))
        write_table(dest / "summary.csv", summary)
        print(summary, flush=True)
    finally:
        sampler.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("control", type=Path, help="Directory containing ordinal_setup.json and ordinal_batches.csv")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.config, args.control, args.output)

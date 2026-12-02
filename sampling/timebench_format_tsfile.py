"""Measure TsFile sampling end to end on the audited Arrow/TsFile corpus."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from .metrics import digest, pss
from .sampler import DirectorySampler, Q


def cpu_seconds(pids):
    ticks = 0
    for pid in pids:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        ticks += int(fields[11]) + int(fields[12])
    return ticks / os.sysconf("SC_CLK_TCK")


def physical_read_bytes(pids):
    total = 0
    for pid in pids:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                total += int(line.split()[1])
                break
    return total


def sample(sampler, seed, batch, pids):
    rng = np.random.default_rng([seed, batch])
    before_io = physical_read_bytes(pids)
    start_cpu = cpu_seconds(pids)
    start = perf_counter()
    windows = sampler.plan(rng, 2048)
    values, metrics = sampler.engine.values(windows, "coalesced")
    samples = [sampler.fmt.format(w, x) for w, x in zip(windows, values)]
    elapsed = perf_counter() - start
    cpu = cpu_seconds(pids) - start_cpu
    return dict(seconds=elapsed, cpu_s=cpu, storage_read_bytes=physical_read_bytes(pids) - before_io,
                requested_points=sum(w.width for w in windows),
                output_sha256=digest(samples), **metrics)


def run(config, method, folder, batches, repeats, primes, gate):
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    sampler = DirectorySampler(config, method)
    try:
        setup = perf_counter() - start
        pids = [os.getpid(), sampler.engine.proc.pid]
        ready = sum(pss(pid) for pid in pids)
        sampler.engine.send(bytes([7]))
        snapshot = Q.unpack(sampler.engine.take(8))[0]
        seeds = [np.random.default_rng([42, i]) for i in range(batches)]
        source_hashes = [hashlib.sha256(g.choice(len(sampler.probs), size=2048, p=sampler.probs)
                                        .astype("<i4").tobytes()).hexdigest() for g in seeds]
        paths = [Path(f) for group in sampler.paths for f in group if f not in sampler.engine.unsealed]
        meta = dict(method=method, datasets=len(sampler.paths), files=len(paths),
                    corpus_bytes=sum(f.stat().st_size for f in paths),
                    eligible_points=sum(int(m.sum()) for m in sampler.mass),
                    ready_pss_bytes=ready, directory_bytes=snapshot, setup_s=setup,
                    mixture=sampler.probs.tolist())
        (folder / f"{method}_setup.json").write_text(json.dumps(meta, indent=2))
        print("ready", method, setup, ready, flush=True)
        if gate is not None:
            while not gate.is_file():
                sleep(1)
        sample(sampler, 42, batches, pids)
        with (folder / f"{method}_batches.csv").open("x", newline="") as stream:
            writer = None
            for i in range(batches):
                expected = None
                for prime in range(primes):
                    warm = sample(sampler, 42, i, pids)
                    if expected is not None and expected != warm["output_sha256"]:
                        raise ValueError(f"Warm-up mismatch in batch {i}")
                    expected = warm["output_sha256"]
                    print("prime", method, i, prime, warm["seconds"], warm["storage_read_bytes"], flush=True)
                for repeat in range(repeats):
                    row = sample(sampler, 42, i, pids)
                    if row["output_sha256"] != expected:
                        raise ValueError(f"Batch {i} did not replay exactly")
                    row.update(method=method, batch=i, repeat=repeat, dataset_sha256=source_hashes[i])
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                stream.flush()
                print("verified", method, i, flush=True)
    finally:
        sampler.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("method", choices=["name_tree", "ordinal"])
    p.add_argument("output", type=Path)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--primes", type=int, default=2)
    p.add_argument("--gate", type=Path)
    a = p.parse_args()
    if a.primes < 1:
        p.error("At least one per-batch warm-up is required")
    run(a.config, a.method, a.output, a.batches, a.repeats, a.primes, a.gate)

"""Compare the training loader and direct Arrow list slicing on a common window plan."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
import os
import resource
from pathlib import Path
import time

import datasets
import numpy as np
import pyarrow.compute as pc

from .config import sources
from .metrics import digest, pss
from .sampler import TrainingFormat, Window

MODES = ("arrow_training", "arrow_slice")


def physical_reads():
    with open("/proc/self/io") as stream:
        return next(int(line.split()[1]) for line in stream if line.startswith("read_bytes:"))


def array_hash(array):
    return hashlib.sha256(np.asarray(array, dtype="<i8").tobytes()).hexdigest()


class Corpus:
    def __init__(self, config, inventory, arrow_root, preloaded=None):
        items = sources(config)
        ts_series = Counter()
        with inventory.open() as stream:
            for row in csv.DictReader(stream):
                ts_series[row["dataset"]] += int(row["series"])
        self.fmt = TrainingFormat()
        self.tables = []
        self.targets = []
        self.prefixes = []
        self.sources = []
        self.stats = []
        weights = []
        inodes = set()
        loaded = {} if preloaded is None else {s:i for i,s in enumerate(preloaded.sources)}
        for item in items:
            source = item["path"]
            if source not in ts_series:
                raise ValueError(f"No matched TsFile inventory for {source}")
            folder = (arrow_root / item["arrow_path"]).resolve()
            state = json.loads((folder / "state.json").read_text())
            nbytes = 0
            for shard in state["_data_files"]:
                stat = (folder / shard["filename"]).stat()
                key = (stat.st_dev, stat.st_ino)
                if key in inodes:
                    raise ValueError(f"Duplicate Arrow file in workload: {folder}/{shard}")
                inodes.add(key)
                nbytes += stat.st_size
            if source in loaded:
                i = loaded[source]
                if str(folder) != preloaded.stats[i]["arrow_path"]:
                    raise ValueError(f"Arrow source changed during preparation: {source}")
                table = preloaded.tables[i]
                target = preloaded.targets[i]
                cdf = preloaded.prefixes[i]
                points = preloaded.stats[i]["points"]
            else:
                table = datasets.load_from_disk(str(folder), keep_in_memory=False)
                if table._indices is not None:
                    raise ValueError(f"An Arrow indirection would change physical row order in {folder}")
                target = table.data.column("target")
                lengths = pc.fill_null(pc.list_value_length(target), 0).to_numpy()
                points = int(lengths.sum(dtype=np.int64))
                cdf = np.cumsum(np.where(lengths > self.fmt.input_token_len, lengths, 0), dtype=np.int64)
                if not len(cdf) or not cdf[-1]:
                    raise ValueError(f"No eligible rows in {source}")
            self.tables.append(table)
            self.targets.append(target)
            self.prefixes.append(cdf)
            self.sources.append(source)
            weight = item.get("probability", math.ceil(ts_series[source] * item.get("weight", 1)))
            weights.append(weight)
            self.stats.append(dict(dataset=source, arrow_path=str(folder), files=len(state["_data_files"]),
                                   bytes=nbytes, rows=len(cdf), points=points,
                                   eligible_points=int(cdf[-1]), prefix_bytes=cdf.nbytes, mixture_weight=weight))
            if len(self.stats) % 25 == 0:
                print("opened",len(self.stats),flush=True)
        self.probs = np.array(weights, dtype=np.float64)
        self.probs /= self.probs.sum()

    def draw(self, seed, batch, batch_size):
        rng = np.random.default_rng([seed, batch])
        sources = rng.choice(len(self.tables), size=batch_size, p=self.probs)
        windows = [None] * batch_size
        for source in np.unique(sources):
            slots = np.flatnonzero(sources == source)
            cdf = self.prefixes[source]
            rows = np.searchsorted(cdf, rng.integers(cdf[-1], size=len(slots)), side="right")
            lengths = cdf[rows] - np.where(rows == 0, 0, cdf[np.maximum(0, rows-1)])
            for slot, row, length in zip(slots, rows, lengths):
                length = int(length)
                count, width = self.fmt._window_options(length)
                start = int(rng.integers(count))
                windows[slot] = (int(source), int(row), Window("", "", "", "target", length, start, width))
        return sources, windows

    def replay(self, method, seed, batch, batch_size):
        initial_io = physical_reads()
        initial_faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
        start_ns = time.time_ns()
        cpu_start = time.process_time()
        begin = time.perf_counter()
        sources, windows = self.draw(seed, batch, batch_size)
        planned = time.perf_counter()
        values = []
        for source, row, w in windows:
            if method == "arrow_training":
                # This is HuggingfaceMultiTokenDataset._load_series's Arrow branch.
                series = np.array(self.tables[source][row]["target"], dtype=np.float32)
                if len(series) != w.length:
                    raise ValueError("Unexpected series length")
                values.append(series[w.start:w.start+w.width].copy())
            else:
                array = self.targets[source][row].values.slice(w.start, w.width)
                values.append(array.to_numpy(zero_copy_only=False).astype(np.float32, copy=False))
        fetched = time.perf_counter()
        samples = [self.fmt.format(w, v) for (_, _, w), v in zip(windows, values)]
        end = time.perf_counter()
        cpu = time.process_time() - cpu_start
        end_ns = time.time_ns()
        read_bytes = physical_reads() - initial_io
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_majflt - initial_faults
        keys = [(source, row, w.start, w.width) for source, row, w in windows]
        return dict(method=method, batch=batch, dataset_sha256=array_hash(sources),
                    plan_sha256=array_hash(keys), output_sha256=digest(samples),
                    windows=batch_size, sources=len(set(sources)), requested_points=sum(w.width for _,_,w in windows),
                    selected_series_points=sum(w.length for _,_,w in windows),
                    plan_s=planned-begin,read_s=fetched-planned,format_s=end-fetched,
                    total_s=end-begin,cpu_s=cpu,read_bytes=read_bytes,major_faults=faults,
                    start_unix_ns=start_ns,end_unix_ns=end_ns)


def run(args):
    datasets.disable_progress_bars()
    start = time.perf_counter()
    preloaded = None
    preload_s = 0
    if args.preload:
        preloaded = Corpus(Path(args.preload[0]), Path(args.preload[1]), args.arrow_root)
        preload_s = time.perf_counter()-start
        print("BASE_READY", preload_s, flush=True)
        while not args.config.is_file() or not args.inventory.is_file():
            time.sleep(2)
    start = time.perf_counter()
    corpus = Corpus(args.config, args.inventory, args.arrow_root, preloaded)
    del preloaded
    ready = dict(init_s=time.perf_counter()-start+preload_s,ready_pss_bytes=pss(os.getpid()),
                 prefix_bytes=sum(p.nbytes for p in corpus.prefixes), mixture_bytes=corpus.probs.nbytes,
                 source_bytes=sum(row["bytes"] for row in corpus.stats))
    with args.output.with_suffix(".inventory.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=corpus.stats[0])
        writer.writeheader()
        writer.writerows(corpus.stats)
    print("READY", json.dumps(ready),flush=True)
    if args.gate:
        while not args.gate.exists():
            time.sleep(2)
    with args.output.open("x",newline="") as stream:
        writer = None
        for batch in [args.batches, *range(args.batches)]:
            identity = None
            # Warm each path on this batch before collecting timed replays.
            for repeat in range(-2, args.repeats if batch < args.batches else 0):
                modes = MODES if (batch+repeat)%2 == 0 else MODES[::-1]
                for method in modes:
                    row = corpus.replay(method, args.seed, batch, args.batch_size)
                    key = (row["plan_sha256"], row["output_sha256"])
                    if identity is None:
                        identity = key
                    elif key != identity:
                        raise ValueError(f"Arrow methods disagree on batch {batch}")
                    print(f"batch={batch} round={repeat} {method} {row['total_s']:.3f}s disk={row['read_bytes']} B",flush=True)
                    if repeat < 0:
                        continue
                    row.update(repeat=repeat, **ready)
                    if writer is None:
                        writer=csv.DictWriter(stream,fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()


def compare_inventory(args):
    """Report Arrow row/point totals against the actual TsFile inventory per source."""
    totals = {}
    with args.inventory.open() as stream:
        for row in csv.DictReader(stream):
            counts = totals.setdefault(row["dataset"], Counter())
            counts["tsfile_files"] += int(row["complete"])
            counts["tsfile_bytes"] += int(row["bytes"]) * int(row["complete"])
            counts["tsfile_rows"] += int(row["series"])
            counts["tsfile_points"] += int(row["points"])
    with args.output.with_suffix(".inventory.csv").open() as stream:
        records = []
        for source in csv.DictReader(stream):
            row = dict(dataset=source["dataset"], **totals.pop(source["dataset"]))
            for key in ("files", "bytes", "rows", "points"):
                row["arrow_"+key] = int(source[key])
            row["point_difference"] = row["arrow_points"] - row["tsfile_points"]
            row["row_difference"] = row["arrow_rows"] - row["tsfile_rows"]
            records.append(row)
    if totals:
        raise ValueError(f"Missing Arrow sources: {list(totals)}")
    with args.output.with_suffix(".coverage.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(len(records),"sources;",sum(r["row_difference"] == 0 for r in records),"with equal row counts;",
          sum(r["point_difference"] == 0 for r in records),"with equal point counts")
    print("Arrow points",sum(r["arrow_points"] for r in records),
          "TsFile points",sum(r["tsfile_points"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arrow-root", type=Path,required=True)
    parser.add_argument("--preload",nargs=2,metavar=("BASE_CONFIG", "BASE_INVENTORY"))
    parser.add_argument("--gate",type=Path)
    parser.add_argument("--batch-size",type=int,default=2048)
    parser.add_argument("--batches",type=int,default=4)
    parser.add_argument("--repeats",type=int,default=2)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--compare-inventory",action="store_true")
    args = parser.parse_args()
    if args.compare_inventory:
        compare_inventory(args)
    else:
        run(args)

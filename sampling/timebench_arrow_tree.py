"""Named-tree control on the Arrow training path; preserves its reference window plan."""
import argparse
from bisect import bisect_right
import csv
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import time

import datasets
import numpy as np
import pyarrow as pa

from .metrics import pss
from .timebench_arrow import Corpus

U32, I64, PTR = ct.c_uint32, ct.c_int64, ct.c_void_p


def library(path):
    lib = ct.CDLL(str(path.resolve()))
    for name, args, result in [
        ("add_file", [ct.c_char_p, U32, U32], ct.c_int),
        ("add_chunk", [U32, U32, U32, PTR, PTR, PTR, I64], ct.c_int),
        ("resolve", [U32, ct.c_char_p, ct.c_size_t, U32], I64),
        ("key_bytes", [], ct.c_uint64),
    ]:
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


class NamedCorpus(Corpus):
    def build_trees(self, lib):
        self.lib = lib
        self.files = []
        self.keys = []
        # Rebuildable snapshot: corpus/source counts, cumulative row ends, per-file
        # paths, row counts and eligible keys in row order. Row IDs are implicit.
        with open(os.devnull, "wb") as sink:
            overhead = sink.write(struct.pack("<I", len(self.tables)))
            for source, (dataset, cdf) in enumerate(zip(self.tables, self.prefixes)):
                blocks = getattr(dataset.data, "blocks", [[dataset.data]])
                self.keys.append(dataset.data.column("item_id"))
                boundaries = []
                first_file = None
                base = 0
                overhead += sink.write(struct.pack("<IQ", len(blocks), len(cdf)))
                overhead += sink.write(memoryview(cdf).cast("B"))
                for part in blocks:
                    if len(part) != 1:
                        raise ValueError("Unexpected horizontally partitioned dataset")
                    shard = part[0]
                    n = len(shard)
                    ends = cdf[base:base+n]
                    prior = int(cdf[base-1]) if base else 0
                    eligible = (int(ends[0] > prior) + np.count_nonzero(ends[1:] > ends[:-1])) if n else 0
                    fid = lib.add_file(os.fsencode(shard.path), n, eligible)
                    if fid < 0:
                        raise ValueError("Invalid file or previous shard count")
                    if first_file is None:
                        first_file = fid
                    offset = 0
                    for chunk in shard.column("item_id").chunks:
                        if chunk.null_count or not pa.types.is_string(chunk.type):
                            raise ValueError(f"Missing or unsupported native item_id in {shard.path}")
                        size = len(chunk)
                        if size:
                            _, offsets, text = chunk.buffers()
                            before = int(ends[offset-1]) if offset else prior
                            status = lib.add_chunk(fid, offset, size, offsets.address+4*chunk.offset,
                                                   text.address, ends.ctypes.data+8*offset, before)
                            if status:
                                raise RuntimeError("Index construction failed")
                        offset += size
                    if offset != n:
                        raise ValueError("Incomplete Arrow shard")
                    base += n
                    boundaries.append(base)
                if base != len(cdf):
                    raise ValueError("Series count mismatch")
                self.files.append((first_file, boundaries))
                if (source+1) % 20 == 0:
                    print("indexed", source+1, flush=True)
        size = lib.key_bytes()
        if size == 2**64-1:
            raise RuntimeError("Incomplete tree snapshot")
        return overhead+size

    def draw(self, seed, batch, batch_size):
        sources, windows = super().draw(seed,batch,batch_size)
        for slot,(s,row,window) in enumerate(windows):
            first, ends = self.files[s]
            file = bisect_right(ends,row)
            base = ends[file-1] if file else 0
            key = self.keys[s][row].as_py().encode("utf-8")
            physical = self.lib.resolve(first+file, key, len(key), row-base)
            if physical < 0 or base+physical != row:
                raise ValueError("Tree resolved an incorrect Arrow row")
            windows[slot] = (s,base+physical,window)
        return sources, windows


def run(args):
    datasets.disable_progress_bars()
    start = time.perf_counter()
    corpus = NamedCorpus(args.config,args.inventory,args.arrow_root)
    print("lengths ready", time.perf_counter()-start, flush=True)
    t = time.perf_counter()
    size = corpus.build_trees(library(args.lib))
    meta = dict(method="arrow_tree", lookup_bytes=size,
                prefix_bytes=sum(x.nbytes for x in corpus.prefixes), ready_pss_bytes=pss(os.getpid()),
                tree_build_s=time.perf_counter()-t, setup_s=time.perf_counter()-start,
                sources=len(corpus.files), files=sum(len(b) for _,b in corpus.files),
                rows=sum(len(x) for x in corpus.prefixes))
    args.output.with_suffix(".setup.json").write_text(json.dumps(meta,indent=2))
    print("ready",meta,flush=True)
    ref = {}
    if args.reference:
        with args.reference.open(newline="") as f:
            ref = {int(r["batch"]):r for r in csv.DictReader(f) if r["method"]=="arrow_training"}
        if set(ref) != set(range(args.batches)):
            raise ValueError("Reference must contain every measured batch")
    with args.output.open("x",newline="") as f:
        writer = None
        for batch in [args.batches, *range(args.batches)]:
            for repeat in range(-2,0 if batch==args.batches else args.repeats):
                row = corpus.replay("arrow_training",args.seed,batch,args.batch_size)
                if batch in ref:
                    for key in ("plan_sha256","output_sha256","dataset_sha256"):
                        if row[key] != ref[batch][key]:
                            raise ValueError(f"Historical Arrow replay differs at {batch}/{key}")
                print("batch",batch,"repeat",repeat,"seconds",row["total_s"],flush=True)
                if repeat < 0:
                    continue
                row.update(method="arrow_tree", repeat=repeat, **{k:meta[k] for k in ("lookup_bytes","ready_pss_bytes")})
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("config","inventory","lib","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--arrow-root", type=Path, required=True)
    cli.add_argument("--batches", type=int, default=4)
    cli.add_argument("--repeats", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=2048)
    cli.add_argument("--seed", type=int, default=42)
    run(cli.parse_args())

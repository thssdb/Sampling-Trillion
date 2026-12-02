"""Time the native length-weighted loaders from DirectorySampler entry to readiness."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from statistics import median

from .timebench_format_tsfile import physical_read_bytes
from .sampler import DirectorySampler


def measure(kind, config, control):
    native_reference = json.loads((control / f"{kind}_setup.json").read_text())
    before = physical_read_bytes([os.getpid()])
    start = time.perf_counter()
    sampler = DirectorySampler(config, kind)
    elapsed = time.perf_counter() - start
    try:
        read = physical_read_bytes([os.getpid(), sampler.engine.proc.pid]) - before
        dataset_count = len(sampler.paths)
        file_count = sum(len(ds) for ds in sampler.paths) - len(sampler.engine.unsealed)
        positions = sum(int(ds.sum()) for ds in sampler.mass)
        if (dataset_count, file_count, positions) != (
            native_reference["datasets"], native_reference["files"], native_reference["eligible_points"]
        ):
            raise ValueError("Wrong workload at readiness")
        return dict(method=kind, seconds=elapsed, storage_read_bytes=read,
                    datasets=dataset_count, files=file_count, eligible_positions=positions,
                    pid=os.getpid(), java_pid=sampler.engine.proc.pid)
    finally:
        sampler.close()


def run(folder, config, control, heap):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"observations.csv").exists():
        raise ValueError("Result already present")
    env = dict(os.environ, SAMPLING_JAVA_HEAP=heap, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    reader = [sys.executable, "-B", "-m", "sampling.trillion_readiness"]
    arms = ("name_tree", "ordinal")
    def fresh(kind):
        p = subprocess.run([*reader, "worker", kind, str(config), str(control)], stdout=subprocess.PIPE, env=env,
                           text=True, check=True)
        return json.loads(p.stdout)
    with (folder/"timing.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        print("timing lock acquired",flush=True)
        prime = fresh("ordinal")
        print("unmeasured warm-up",prime,flush=True)
        rows=[]
        path = folder/"observations.csv"
        for pair in range(4):
            for position, kind in enumerate(arms[::1 if pair%2==0 else -1]):
                row = dict(pair=pair, position=position, **fresh(kind))
                rows.append(row)
                with path.open("a",newline="") as fd:
                    w=csv.DictWriter(fd, fieldnames=list(row))
                    if len(rows)==1:
                        w.writeheader()
                    w.writerow(row)
                print("verified measurement",row,flush=True)
    metadata = dict(config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                    cpu_affinity=sorted(os.sched_getaffinity(0)), heap=heap,
                    initializer="DirectorySampler constructor in a fresh Python process with a fresh JVM",
                    cache="one preceding untimed ordinal metadata traversal; OS cache retained across independent processes",
                    prime=prime, pairs=4, order="AB,BA,AB,BA")
    (folder/"configuration.json").write_text(json.dumps(metadata,indent=2)+"\n")
    with (folder/"summary.csv").open("x",newline="") as f:
        w=csv.writer(f)
        w.writerow(("method","fresh_starts","median_seconds","min_seconds","max_seconds","max_storage_read_bytes"))
        for kind in arms:
            sub=[r for r in rows if r["method"]==kind]
            seconds=[r["seconds"] for r in sub]
            w.writerow((kind,len(seconds),median(seconds),min(seconds),max(seconds),
                        max(r["storage_read_bytes"] for r in sub)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    actions=p.add_subparsers(dest="action", required=True)
    w=actions.add_parser("worker")
    w.add_argument("method",choices=("name_tree","ordinal"))
    w.add_argument("config",type=Path)
    w.add_argument("control",type=Path)
    go=actions.add_parser("run")
    go.add_argument("config",type=Path)
    go.add_argument("control",type=Path)
    go.add_argument("folder",type=Path)
    go.add_argument("--heap",default=os.environ.get("SAMPLING_JAVA_HEAP","64g"))
    a=p.parse_args()
    if a.action=="worker":
        print(json.dumps(measure(a.method,a.config,a.control)))
    else:
        run(a.folder,a.config,a.control,a.heap)

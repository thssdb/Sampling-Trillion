import hashlib
from pathlib import Path

import numpy as np


def pss(pid):
    with open(f"/proc/{pid}/smaps_rollup") as f:
        return next(int(line.split()[1])*1024 for line in f if line.startswith("Pss:"))


def hash_batch(digest, samples) -> None:
    """Fingerprint all sample fields in the original draw order, outside timing."""
    for sample in samples:
        for item in sample:
            for field in item:
                array = np.ascontiguousarray(field)
                digest.update(repr((array.shape, array.dtype.str)).encode("ascii"))
                digest.update(memoryview(array).cast("B"))


def digest(batch):
    h = hashlib.sha256()
    hash_batch(h,batch)
    return h.hexdigest()

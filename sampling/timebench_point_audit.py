"""Audit physical TimeBench input files and count target timeline positions from TsFile metadata."""
import argparse
import csv
import json
from pathlib import Path
from .config import sources
from .sampler import Engine, TrainingFormat


def audit(config, output):
    fmt = TrainingFormat()
    fmt.input_token_len = 0  # Count short series, too. No training windows are drawn here.
    reader = Engine(heap="2g")
    seen = set()
    try:
        with output.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("dataset", "file", "bytes", "complete", "series", "points"))
            for source in sources(config):
                folder = Path(source["path"])
                paths = sorted(folder.glob(source.get("glob", "**/*.tsfile")))
                if not paths:
                    raise ValueError(f"Empty dataset: {folder}")
                for path in paths:
                    stat = path.stat()
                    inode = (stat.st_dev, stat.st_ino)
                    if inode in seen:
                        raise ValueError(f"Physical file listed twice: {path}")
                    seen.add(inode)
                totals = reader.summaries(list(map(str, paths)), fmt)
                for path, (series, points) in zip(paths, totals):
                    writer.writerow((folder, path, path.stat().st_size, int(str(path) not in reader.unsealed), series, points))
                stream.flush()
    finally:
        reader.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.config, args.output)

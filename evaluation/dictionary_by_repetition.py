"""Measure how naturally repeated binary32 words affect dictionary compression."""
import argparse
import csv
from pathlib import Path
import struct
import subprocess


BINS = ("repeats [0,25%)", "repeats [25,50%)", "repeats [50,75%)", "repeats [75,100%]")


def records(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        yield from csv.DictReader(f)


def word_counts(source):
    with source.open("rb") as f:
        pages, = struct.unpack("<I", f.read(4))
        for page in range(pages):
            n, = struct.unpack("<I", f.read(4))
            if not 0 < n <= 4096:
                raise ValueError(f"Invalid page length at {page}")
            f.seek(8 * n, 1)
            words = struct.unpack(f"<{n}I", f.read(4 * n))
            yield dict(page=page, rows=n, distinct_words=len(set(words)))
        if f.read(1):
            raise ValueError("Trailing data in source")


def previous_measurements(folder, source):
    counts = word_counts(source) if source else records(folder / "page_distinct_words.csv")
    full = records(folder / "full.csv")
    fallback = records(folder / "no_dictionary.csv")
    for page, (x, y, z) in enumerate(zip(full, fallback, counts, strict=True)):
        if (any(int(r["page"]) != page for r in (x, y, z)) or
                any(int(r["rows"]) != int(x["rows"]) for r in (y, z)) or int(y["mode"]) != 1):
            raise ValueError(f"Paired page statistics disagree at {page}")
        yield dict(page=page, rows=x["rows"], distinct_words=z["distinct_words"],
                   full_bytes=x["bytes"], full_mode=x["mode"], no_dictionary_bytes=y["bytes"])


def encode_pages(encoder, source, width):
    if source is None:
        raise ValueError("--encoder requires --source")
    cmd = [str(encoder.resolve()), "dictionary-stats", str(source), str(width)]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
        with proc.stdout as f:
            yield from csv.DictReader(f)
        if proc.wait():
            raise RuntimeError("The encoder did not complete the fixture")


def summarize(measurements, output, overwrite):
    groups = {label: dict(pages=0, dictionary_pages=0, values=0,
                          bytes_without_dictionary=0, bytes_with_dictionary=0)
              for label in ("all", "coordinates selected", "dictionary selected", *BINS)}
    for page, row in enumerate(measurements):
        n, d, mode = (int(row[k]) for k in ("rows", "distinct_words", "full_mode"))
        chosen, prior = int(row["full_bytes"]), int(row["no_dictionary_bytes"])
        if (int(row["page"]) != page or not 1 <= d <= n <= 4096 or mode not in (1, 2)
                or not 0 < chosen <= prior or (mode == 1 and chosen != prior)):
            raise ValueError(f"Invalid paired encodings at page {page}")
        wrapper = 4 + (n + 7) // 8  # dense TsFile row count and validity bitmap
        quartile = min(3, 4 * (n - d) // n)
        for label in ("all", "dictionary selected" if mode == 2 else "coordinates selected", BINS[quartile]):
            g = groups[label]
            g["pages"] += 1
            g["dictionary_pages"] += int(mode == 2)
            g["values"] += n
            g["bytes_with_dictionary"] += chosen + wrapper
            g["bytes_without_dictionary"] += prior + wrapper
    if not groups["all"]["pages"]:
        raise ValueError("No measured pages")
    rows = []
    for label, g in groups.items():
        saved = g["bytes_without_dictionary"] - g["bytes_with_dictionary"]
        rows.append(dict(group=label, **g, bytes_saved=saved,
                         fraction_pages_selecting_dictionary=g["dictionary_pages"] / g["pages"] if g["pages"] else float("nan"),
                         fraction_bytes_saved=saved / g["bytes_without_dictionary"] if g["pages"] else float("nan")))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w" if overwrite else "x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--encoder", type=Path, help="Path to the compiled fast-page executable")
    mode.add_argument("--measurements", type=Path, help="Folder with existing full.csv and no_dictionary.csv")
    cli.add_argument("--source", type=Path, help="External dense-page replay fixture's source file")
    cli.add_argument("--width", type=int, help="Block width for new measurements (default: 1024)")
    cli.add_argument("--output", required=True, type=Path, help="Destination summary CSV")
    cli.add_argument("--overwrite", action="store_true", help="Replace an existing output CSV")
    args = cli.parse_args()
    if args.width is not None and (args.measurements or not 1 <= args.width <= 4096):
        cli.error("--width is valid only with --encoder and must be in [1, 4096]")
    inputs = [p for p in (args.source, args.encoder) if p is not None]
    if args.measurements:
        inputs.extend(args.measurements / name for name in ("full.csv", "no_dictionary.csv", "page_distinct_words.csv"))
    if args.output.resolve() in {p.resolve() for p in inputs}:
        cli.error("Output must differ from the inputs")
    data = (encode_pages(args.encoder, args.source, args.width or 1024) if args.encoder else
            previous_measurements(args.measurements, args.source))
    summarize(data, args.output, args.overwrite)

"""Render the paper figures from an external experiment results directory."""
import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

RED, BLUE, GREEN = "#C44E52", "#4C72B0", "#55A868"
GIB, MIB = 2**30, 2**20
PAPER_STYLE = {
    "font.family": "serif", "font.serif": ["Times", "Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "font.size": 9, "ps.useafm": True, "pdf.use14corefonts": True,
}
CODECS = (
    ("Raw", "Original data", "#777777"), ("Gorilla + LZ4", "Gorilla + LZ4", "#4878a8"),
    ("Zstd", "Zstd", "#59a59b"), ("FPZIP", "FPZIP", "#8d6597"), ("Chimp", "Chimp", "#ce8142"),
    ("Camel-F32", "Camel", "#23763e"), ("ALP", "ALP", "#b19a42"), ("Ours", "Ours", RED),
)
COMPONENTS = (
    ("full", "Full", RED), ("no_dictionary", "w/o page dictionary", BLUE),
    ("no_coordinates", "w/o coordinates", GREEN), ("no_rank_delta", "w/o integer deltas", "#CB894C"),
    ("no_rank_zstd", "w/o integer Zstd", "#509CAB"),
)
ACCESS = (
    ("Full payload + all blocks", "Read full payload\nDecode all blocks", BLUE),
    ("Full payload + hit blocks", "Read full payload\nDecode hit blocks", GREEN),
    ("Hit range + hit blocks", "Read hit range\nDecode hit blocks", RED),
)


def records(results, filename):
    with (results / filename).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def table(results, filename, key):
    rows = records(results, filename)
    mapping = {r[key]: r for r in rows}
    if len(mapping) != len(rows):
        raise ValueError(f"Duplicate {key} in {filename}")
    return mapping


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dedede", linestyle="--", linewidth=.6)
    ax.tick_params(axis="y", length=2, pad=2)


def legend(fig, series, **options):
    handles = [Patch(facecolor=color, label=label) for _, label, color in series]
    fig.legend(handles=handles, loc="upper center", ncol=len(series), frameon=False,
               handlelength=.95, handletextpad=.35, columnspacing=.85, **options)


def save(fig, output, stem):
    for suffix in ("png", "eps"):
        fig.savefig(output / f"{stem}.{suffix}", dpi=300)
    plt.close(fig)


def pipelines(results, output):
    data = table(results, "timebench_formats/comparison_with_arrow_tree.csv", "method")
    series = (("arrow_tree", "Arrow", "#8172B3"), ("ordinal", "TsFile", RED))
    metrics = (
        ("lookup_bytes", GIB, "(a) Lookup\nstate", "GiB"),
        ("ready_pss_bytes", GIB, "(b) Ready\nPSS", "GiB"),
        ("batch_seconds", 1, "(c) Sampling\ntime", "s/batch"),
        ("cpu_seconds", 1, "(d) CPU\ntime", "CPU s/batch"),
    )
    fig, axes = plt.subplots(1, 4, figsize=(3.5, 1.72))
    fig.subplots_adjust(left=.105, right=.99, top=.57, bottom=.1, wspace=1.18)
    for ax, (key, scale, title, unit) in zip(axes, metrics):
        values = [float(data[m][key]) / scale for m, _, _ in series]
        ax.bar((0, 1), values, width=.36, color=[s[2] for s in series])
        ax.set_xlim(-.55, 1.55)
        ax.set_ylim(0, max(values) * 1.14)
        ax.set_xticks([])
        ax.set_ylabel(unit, labelpad=2)
        ax.set_title(title, fontsize=9, pad=2, linespacing=.95)
        style(ax)
    legend(fig, series)
    save(fig, output, "timebench-arrow-tree-comparison")


def lookup(results, output):
    data = table(results, "timebench_formats/comparison_with_arrow_tree.csv", "method")
    startup = records(results, "trillion_weighted_readiness/observations.csv")
    series = (("name_tree", "tree-index", BLUE), ("ordinal", "Index-free", RED))
    for method, _, _ in series:
        times = [float(r["seconds"]) for r in startup if r["method"] == method]
        if len(times) != 4:
            raise ValueError("Expected four process starts per reader")
        data[method]["startup_seconds"] = median(times)
    metrics = (
        ("lookup_bytes", GIB, "(a) Metadata\n(GiB)", (0, 4, 8)),
        ("ready_pss_bytes", GIB, "(b) Ready PSS\n(GiB)", (0, 25, 50)),
        ("batch_seconds", 1, "(c) Batch time\n(s/batch)", (0, .3, .6)),
        ("startup_seconds", 1, "(d) Startup\n(s)", (0, 125, 250)),
    )
    fig, axes = plt.subplots(1, 4, figsize=(3.5, 1.48))
    fig.subplots_adjust(left=.063, right=.995, top=.58, bottom=.09, wspace=.74)
    for ax, (key, unit, title, ticks) in zip(axes, metrics):
        ax.bar((0, 1), [float(data[m][key]) / unit for m, _, _ in series],
               width=.58, color=(BLUE, RED))
        ax.set_xlim(-.55, 1.55)
        ax.set_ylim(0, ticks[-1])
        ax.set_yticks(ticks)
        ax.set_xticks([])
        ax.set_title(title, pad=4, linespacing=.95, fontsize=8)
        ax.tick_params(axis="y", labelsize=8)
        style(ax)
    legend(fig, series, borderaxespad=.18)
    save(fig, output, "timebench-evaluation")


def read_order(results, output):
    data = table(results, "trillion_read_order/controlled/summary.csv", "order")
    order = ("random", "sequential", "coalesced")
    fig, ax = plt.subplots(figsize=(3.45, 1.95), layout="constrained")
    ax.bar(range(3), [1000 * float(data[k]["seconds"]) for k in order],
           width=.58, color=(BLUE, "#59A14F", RED))
    ax.set_xticks(range(3), ("Random", "Sorted", "Sorted + merge"))
    ax.set_xlim(-.58, 2.58)
    ax.set_ylabel("Sampling time (ms/batch)")
    ax.set_ylim(0, 1200)
    ax.set_yticks((0, 300, 600, 900, 1200))
    ax.tick_params(axis="x", length=0)
    style(ax)
    save(fig, output, "timebench-read-order")


def codecs(results, output):
    data = table(results, "trillion_weighted_components/codec_storage_sampling.csv", "method")
    visible = [entry for entry in CODECS if entry[0] in data]
    if not visible:
        raise ValueError("No recognized codecs in the storage and sampling summary")
    metrics = (("value_page_ratio", 1, "(a) Value-page\ncompression ratio"),
               ("median_ms", 1, "(b) Sampling time\n(ms/batch)"),
               ("total_disk_bytes", MIB, "(c) Total storage\n(MiB)"))
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.9))
    fig.subplots_adjust(left=.068, right=.993, bottom=.145, top=.62, wspace=.40)
    for ax, (metric, den, title) in zip(axes, metrics):
        values = [float(data[m][metric]) / den for m, _, _ in visible]
        ax.bar(range(len(visible)), values, width=.77, color=[s[2] for s in visible],
               edgecolor="#38414a", linewidth=.35)
        ax.set_xlim(-.65, len(visible)-.35)
        ax.set_ylim(0, max(values)*1.11)
        ax.set_title(title, fontsize=8, pad=4)
        ax.set_xticks([])
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="y", labelsize=8, length=2.5, pad=1.5)
        style(ax)
    legend(fig, visible[:4], bbox_to_anchor=(.5, 1.), fontsize=8)
    if len(visible) > 4:
        legend(fig, visible[4:], bbox_to_anchor=(.5, .91), fontsize=8)
    save(fig, output, "timebench-codec-comparison")


def components(results, output):
    data = table(results, "trillion_weighted_components/summary.csv", "configuration")
    metrics = (("value_page_ratio", "(a) Compression ratio", "compression ratio"),
               ("sampling_ms_batch", "(b) Sampling time", "Sampling Time (ms/batch)"))
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.30))
    fig.subplots_adjust(left=.15, right=.99, top=.63, bottom=.12, wspace=.58)
    for ax, (metric, title, unit) in zip(axes, metrics):
        vals = [float(data[m][metric]) for m, _, _ in COMPONENTS]
        ax.bar(range(len(vals)), vals, width=.78, color=[s[2] for s in COMPONENTS])
        ax.set_xlim(-.6, len(vals)-.4)
        ax.set_ylim(0, max(vals)*1.12)
        ax.set_title(title, pad=3)
        ax.set_ylabel(unit, labelpad=2)
        ax.set_xticks([])
        style(ax)
    legend(fig, COMPONENTS[:3], bbox_to_anchor=(.5, .965), fontsize=9, borderaxespad=0)
    legend(fig, COMPONENTS[3:], bbox_to_anchor=(.5, .89), fontsize=9, borderaxespad=0)
    save(fig, output, "timebench-component-comparison")


def block_access(results, output):
    data = table(results, "same_codec_access/summary.csv", "policy")
    metrics = (("mean_requested_bytes", MIB, (0, 4, 8, 12), "(a) Mean Requested Bytes\n(MiB/batch)"),
               ("sampling_median_ms", 1, (0, 40, 80, 120), "(b) Sampling Time\n(ms/batch)"))
    fig, axes = plt.subplots(1, 2, figsize=(3.58, 1.94))
    fig.subplots_adjust(left=.09, right=.985, bottom=.10, top=.61, wspace=.48)
    for ax, (key, unit, ticks, title) in zip(axes, metrics):
        ax.bar(range(3), [float(data[m][key]) / unit for m, _, _ in ACCESS],
               width=.66, color=[s[2] for s in ACCESS])
        ax.set_xlim(-.57, 2.57)
        ax.set_ylim(0, ticks[-1]*1.04)
        ax.set_yticks(ticks)
        ax.set_xticks([])
        ax.set_title(title, pad=4, fontsize=9)
        style(ax)
    legend(fig, ACCESS, fontsize=7.5, borderaxespad=.28)
    save(fig, output, "timebench-same-codec-access")


def dictionary(results, output):
    data = table(results, "trillion_weighted_components/dictionary_selection_by_page.csv", "group")
    groups = ("repeats [0,25%)", "repeats [25,50%)", "repeats [50,75%)", "repeats [75,100%]")
    fig, ax = plt.subplots(figsize=(3.15, 2.03), layout="constrained")
    savings = [100 * float(data[k]["fraction_bytes_saved"]) for k in groups]
    ax.bar(range(4), savings, width=.63, color=RED)
    ax.set_xticks(range(4), ("0–25", "25–50", "50–75", "75–100"))
    ax.set_xlim(-.55, 3.55)
    upper = 100 if any(x > 80 for x in savings) else 80
    ax.set_ylim(0, upper)
    ax.set_yticks(range(0, upper + 1, 20))
    ax.set_xlabel("Repeated values within a page (%)")
    ax.set_ylabel("Value-page bytes saved (%)")
    ax.tick_params(axis="x", length=0)
    style(ax)
    save(fig, output, "timebench-dictionary-by-repetition")


if __name__ == "__main__":
    plots = {"pipelines": pipelines, "lookup": lookup, "read-order": read_order,
             "codecs": codecs, "components": components, "block-access": block_access,
             "dictionary": dictionary}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=plots, action="append",
                        help="Generate just this figure (repeatable). Default: all figures.")
    parser.add_argument("--results", type=Path, required=True,
                        help="External result/index_free directory containing the experiment CSV files")
    parser.add_argument("--output", type=Path, required=True,
                        help="Destination directory for PNG and EPS figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(PAPER_STYLE):
        for name in dict.fromkeys(args.figure or plots):
            plots[name](args.results, args.output)

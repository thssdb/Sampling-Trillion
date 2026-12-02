# Sampling-Trillion

Code for *Sampling Trillion-Scale Data Points over Apache TsFile for Time Series Foundation Model Training*.

The Index-free sampler draws a series from cumulative row counts and retrieves its chunks by file-local series number. It can read selected pages in file-offset order and restore each window to its assigned training slot. Fast Page Predict is a separate C++ implementation for reading windows from compressed value pages.

## Implementation and experiment guide

| Experiment | Implementation | Figure selector |
| --- | --- | --- |
| Arrow and TsFile training pipelines | [Arrow tree-index](sampling/timebench_arrow_tree.py), [native TsFile pipeline](sampling/timebench_format_tsfile.py) | `pipelines` |
| TsFile tree-index and Index-free | [Series lookup](sampling/java/src/main/java/OrdinalSampler.java), [startup measurements](sampling/trillion_readiness.py) | `lookup` |
| Random, Sorted and Sorted + merge | [Page reader](sampling/java/src/main/java/WindowSampler.java), [paired schedule replay](sampling/timebench_trillion_orders.py) | `read-order` |
| Compression methods | [Fast Page Predict](codec/fast_page.hpp), [baseline preparation](codec/replay/baselines/prepare.py), [batch reader](codec/replay/replay.py) | `codecs` |
| Component ablations and block access | [Per-page encoder](codec/fast_page.cpp), [native range reads](codec/replay/page_ranges.cpp), [dictionary analysis](evaluation/dictionary_by_repetition.py) | `components`, `block-access`, `dictionary` |

Run the commands from the repository root on Linux. The sampler uses Python 3.10+, JDK 17+ and Maven. The compressed-page experiments also require CMake, a C++20 compiler and development libraries for Zstandard and LZ4. Only the optional PyTorch training adapter requires PyTorch.

## Quick start: sample eight windows

This example writes three synthetic FLOAT series to an aligned TsFile and samples them using the native reader. The Java reader builds against Apache TsFile 2.3.0. Keep generated files in an external working directory.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r sampling/requirements.txt
mvn -q -f sampling/java/pom.xml package

export OUT="$(mktemp -d)"
export SAMPLING_TSFILE_ROOT="$OUT"
java -cp sampling/java/target/sampling-reader.jar sampling/examples/WriteExample.java "$OUT/data/sample.tsfile"
printf '[{"path":"data","weight":1}]\n' > "$OUT/sources.json"

python - <<'PY'
import os
from pathlib import Path
import numpy as np
from sampling.sampler import DirectorySampler

sampler = DirectorySampler(Path(os.environ["OUT"]) / "sources.json", "ordinal")
try:
    batch = sampler.batch(np.random.default_rng(42), 8, order="coalesced")
    inputs, targets, loss_mask, target_mask = batch[0][0]
    print(len(batch), inputs.shape, targets.shape)
finally:
    sampler.close()
PY
```

The example prints `8 (512,) (1536,)`. The [PyTorch adapter](sampling/training.py) exposes the same training fields through `IndexFreeBatches` and `DataLoader(batch_size=None)`.

## TimeBench sampling experiments

The [TimeBench recipe](sampling/timebench.json) lists 304 relative source directories and their mixture weights. Set `SAMPLING_TSFILE_ROOT` to your aligned TsFile collection and `ARROW_ROOT` to the corresponding Hugging Face datasets saved to disk. The default native input has an aligned FLOAT field named `value`. Each Arrow row has an `item_id` and a list of `target` values. A smaller collection can use the same JSON format as the quick start. [TimeBench background](https://github.com/thuml/Sundial)

```sh
export SAMPLING_TSFILE_ROOT=/path/to/tsfiles
ARROW_ROOT=/path/to/arrow
CONFIG=sampling/timebench.json
export OUT=/path/to/new/results
mkdir -p "$OUT" build

python -m sampling.timebench_format_tsfile "$CONFIG" ordinal "$OUT/lookup"
python -m sampling.timebench_format_tsfile "$CONFIG" name_tree "$OUT/lookup"
python -m sampling.timebench_trillion_orders "$CONFIG" "$OUT/lookup" "$OUT/trillion_read_order/controlled"
python -m sampling.trillion_readiness run "$CONFIG" "$OUT/lookup" "$OUT/trillion_weighted_readiness"

c++ -std=c++17 -O3 -fPIC -shared sampling/arrow_tree_index.cpp -o build/arrow-tree.so
python -m sampling.timebench_point_audit "$CONFIG" "$OUT/inventory.csv"
python -m sampling.timebench_arrow_tree "$CONFIG" "$OUT/inventory.csv" build/arrow-tree.so "$OUT/arrow-tree.csv" --arrow-root "$ARROW_ROOT"
python evaluation/summarize_pipelines.py --lookup "$OUT/lookup" --arrow "$OUT/arrow-tree.csv" \
    --output "$OUT/timebench_formats/comparison_with_arrow_tree.csv"
```

Set `SAMPLING_JAVA_HEAP` to the same suitable heap limit for both native readers. The two TsFile lookup methods replay identical windows. Across Arrow and TsFile, the sampler matches the data source for each slot; different file and series orders can yield different windows.

## Compressed-window experiments

Build the codec and create an experimental TsFile from generated pages. The fixture writer uses Apache TsFile 2.3.1. A prepared workload can use the same four files: `source` stores timestamps and reference FLOAT32 words, `workload.json` defines pages and window slots, and `full.tsfile` and `full.idx` hold the encoded data and its page directory.

```sh
cmake -S codec -B build/codec -DCMAKE_BUILD_TYPE=Release
cmake --build build/codec
mvn -q -f codec/replay/pom.xml dependency:build-classpath -Dmdep.outputFile="$PWD/build/codec/tsfile-classpath.txt"
OUT="${OUT:-$(mktemp -d)}"
FIXTURE="$OUT/fixture"
CP="$PWD/build/codec/tsfile-classpath.txt"
LIB="$PWD/build/codec/libbatch-replay.so"
python codec/replay/make_fixture.py "$FIXTURE" --encoder build/codec/fast-page --java-classpath "$CP"
```

**Block access.** The three policies keep the file and windows fixed. They read the full compressed payload and decode all blocks, read the full payload and decode only hit blocks, or read the required byte range and decode hit blocks. The timer covers window lookup through batch assembly. Every returned FLOAT32 word and the assembled training fields are checked outside the timer.

```sh
python codec/replay/replay.py "$FIXTURE" --library "$LIB" --cache cold --repeats 6 --output "$OUT/access-times.csv"
python evaluation/summarize_codec_replays.py block-access --replays "$OUT/access-times.csv" --results "$OUT"
```

**Compression methods.** The paper figure compares Original data, Gorilla + LZ4, Zstd, FPZIP, Chimp, Camel, ALP and Fast Page Predict. PLAIN + LZ4 is an additional implementation control. The following example uses the default build. For each method, storage includes the value-page bodies, and the complete-file measurement additionally includes timestamps, file metadata and the persisted directory.

```sh
python codec/replay/baselines/prepare.py "$FIXTURE" --library "$LIB" --java-classpath "$CP" \
    --codecs raw gorilla zstd chimp camel
python codec/replay/replay.py "$FIXTURE" --library "$LIB" --cache cold \
    --codecs raw gorilla zstd chimp camel ours --repeats 3 --output "$OUT/codec-times.csv"
python codec/replay/baselines/storage.py "$FIXTURE" raw gorilla zstd_page chimp_page camel_page full > "$OUT/codec-sizes.csv"
python evaluation/summarize_codec_replays.py codecs --replays "$OUT/codec-times.csv" --storage "$OUT/codec-sizes.csv" --results "$OUT"
```

To add the optional methods, configure the build with `-DFAST_PAGE_WITH_FPZIP=ON`, `-DFPZIP_INCLUDE_DIR=...` and `-DFPZIP_LIBRARY=...` for FPZIP. For ALP, use `-DFAST_PAGE_WITH_ALP=ON -DALP_SOURCE_DIR=...`; add `-DFAST_PAGE_AVX2=ON` on a compatible x86 CPU. Use FPZIP 1.3.0 in SAFE mode and CWIDA/ALP at the pinned commit. Add `fpzip alp` to preparation and replay and `fpzip_page alp_page` to storage. [FPZIP](https://github.com/LLNL/fpzip/tree/1.3.0) · [ALP revision](https://github.com/cwida/ALP/tree/31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce)

**Component ablations.** Each variant disables one encoding component. All variants encode the same pages and use the same windows.

```sh
variants="full no-dictionary no-coordinates no-integer-deltas no-integer-zstd"
python codec/replay/baselines/prepare.py "$FIXTURE" --library "$LIB" --java-classpath "$CP" --variants $variants
python codec/replay/replay.py "$FIXTURE" --library "$LIB" --variants $variants --cache cold --repeats 6 --output "$OUT/component-times.csv"
python codec/replay/baselines/storage.py "$FIXTURE" full-w1024-a10 no-dictionary-w1024-a10 no-coordinates-w1024-a10 \
    no-integer-deltas-w1024-a10 no-integer-zstd-w1024-a10 > "$OUT/component-sizes.csv"
python evaluation/summarize_codec_replays.py components --replays "$OUT/component-times.csv" --storage "$OUT/component-sizes.csv" --results "$OUT"
python evaluation/dictionary_by_repetition.py --encoder build/codec/fast-page --source "$FIXTURE/source" \
    --output "$OUT/trillion_weighted_components/dictionary_selection_by_page.csv"
```

For the parameter sweep, set `FAST_PAGE_BLOCK_WIDTH` at CMake configuration, then pass the matching `--width` and the desired `--allowance` to `prepare.py`. Each repeated `--layout WIDTH ALLOWANCE LIBRARY` argument to `replay.py` adds one layout to the paired batch run. The defaults are 1,024 values per block and a packing allowance of 10 extra bytes per 100 integers.

## Plotting

The [plotting script](evaluation/plot_figures.py) reads measurements from the external results directory. Select a figure using the implementation table above. Omitting `--figure` renders all seven plots when their inputs are present.

```sh
python -m pip install "matplotlib>=3.6"
python evaluation/plot_figures.py --results "$OUT" --output "$OUT/figures" --figure block-access
```

The script writes PNG and EPS. Loader timings and codec timings come from separate experiments. Compare times among methods measured in the same run.

## Third-party code

The Java readers and writers depend on Apache TsFile. The binary32 Camel adapter follows the Apache TsFile Camel design. The Chimp reader decodes the single-precision stream produced by the Apache TsFile Chimp encoder. Zstandard, LZ4, FPZIP and ALP are external dependencies. [Apache TsFile license](codec/replay/baselines/Apache-TsFile-LICENSE.txt) · [Upstream notice](codec/replay/baselines/Apache-TsFile-NOTICE.txt)

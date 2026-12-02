import json
import os
from pathlib import Path


def sources(config):
    config = Path(config)
    root = Path(os.environ.get("SAMPLING_TSFILE_ROOT", config.parent))
    items = json.loads(config.read_text(encoding="utf-8"))
    for item in items:
        item.setdefault("arrow_path", item["path"])
        item["path"] = str((root / item["path"]).resolve())
    return items

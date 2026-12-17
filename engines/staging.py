"""Reuse an already prepared local copy. Large data stays on the same volume."""

from pathlib import Path
import json
import os
import shutil
import tempfile
from engines.assets import stamp, read_json


def _safe(path):
    p = Path(path)
    if p.is_absolute() or ".." in p.parts or not p.name:
        raise ValueError("模型相对路径无效")
    return p


def install_tree(source, dest, recorded, extra):
    if dest.exists() or dest.is_symlink():
        return False
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "ready"
        root.mkdir()
        for rel, expected in recorded.items():
            src = source / _safe(rel)
            if not src.is_file() or src.is_symlink() or stamp(src) != expected:
                raise ValueError(f"准备好的文件已更改 {rel}")
            new = root / rel
            new.parent.mkdir(exist_ok=True, parents=True)
            if src.suffix == ".safetensors":
                # Source and target are on the user's Documents volume. Hard linking
                # read-only weight blobs avoids a second download and a >100 GB copy.
                os.link(src, new)
            else:
                shutil.copy2(src, new)
        for name in extra:
            shutil.copy2(source / _safe(name), root / name)
        root.rename(dest)
    return True


def reuse_local(source, target):
    if source.samefile(target):
        return
    models = source / "models"
    if not (models / "ready.json").is_file():
        return
    complete = read_json(models / "ready.json")
    if not complete.get("files"):
        return
    if install_tree(
        models, target / "models", complete["files"], ["revisions.json", "ready.json"]
    ):
        print("本机权重已就位，不会重复下载。")
    packed = source / "cache" / "thinker-q4"
    try:
        receipt = read_json(packed / "complete.json")
        if receipt and install_tree(
            packed, target / "cache" / "thinker-q4", receipt["files"], ["complete.json"]
        ):
            print("已复用本机的 Thinker 量化分片。")
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        print("可选量化缓存未导入，将从原始权重加载。", e)

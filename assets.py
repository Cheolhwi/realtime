"""Lock Hub revisions, resume local downloads and verify LFS weights before loading."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import shutil
import sys

GIB = 1 << 30
REPOS = {
    "thinker": (
        "fishaudio/realtime1-mini-thinker",
        "ef956067ef3ec89fc59d9391719b5472854d8a59",
    ),
    "atd": ("fishaudio/realtime1-mini-atd", "86d58f08907d3c9f304eff936109f586516fb2d2"),
    "s2": (
        "mlx-community/fish-audio-s2-pro-8bit",
        "c8d4481b3f7cbfe64d855c8b7cda7739502fc3ff",
    ),
}
ROOT = Path(__file__).resolve().parent / "models"


def write_json(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def manifest(api):
    plan = {}
    for part, (repo, pin) in REPOS.items():
        info = api.model_info(repo, revision=pin, files_metadata=True)
        if pin and info.sha != pin:
            raise RuntimeError(f"{repo} 修订号不匹配")
        files = {}
        for entry in info.siblings:
            name = entry.rfilename
            if "/" in name or not (
                name.endswith((".json", ".safetensors", ".jinja", ".model", ".txt"))
                or name in ("README.md", "LICENSE", "NOTICE")
            ):
                continue
            digest = getattr(entry.lfs, "sha256", None) or (
                entry.lfs.get("sha256") if isinstance(entry.lfs, dict) else None
            )
            if name.endswith(".safetensors") and not digest:
                raise RuntimeError(f"Hub 未返回 {repo}/{name} 的 SHA256")
            files[name] = [entry.size, digest]
        if "config.json" not in files or not any(
            x.endswith(".safetensors") for x in files
        ):
            raise RuntimeError("仓库不完整 " + repo)
        if part == "s2" and "codec.safetensors" not in files:
            raise RuntimeError("缺少 S2 Pro 的音频解码器")
        plan[part] = dict(repo=repo, rev=info.sha, files=files)
    return plan


def stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def valid(path, spec, previous):
    if not path.is_file() or path.is_symlink():
        return False
    size, sha = spec
    m = stamp(path)
    if m[0] != size:
        return False
    if sha and previous != m:
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == sha
    return True


def prepare(root=ROOT, offline=False):
    root.mkdir(exist_ok=True, parents=True)
    lock = root / "revisions.json"
    plan = read_json(lock)
    if not plan:
        if offline:
            raise RuntimeError("没有模型清单。请先联网运行 --prepare。")
        from huggingface_hub import HfApi

        print("正在查询三个模型的文件大小和校验值…")
        plan = manifest(HfApi())
        write_json(lock, plan)
    if set(plan) != set(REPOS):
        raise RuntimeError("模型清单与项目版本不匹配")
    done = read_json(root / "ready.json")
    previous = (
        done.get("files", {})
        if done.get("revisions") == {k: v["rev"] for k, v in plan.items()}
        else {}
    )
    missing = []
    for part, group in plan.items():
        repo, pin = REPOS[part]
        if group["repo"] != repo or (pin and group["rev"] != pin):
            raise RuntimeError("模型清单修订号错误 " + repo)
        for name, spec in group["files"].items():
            if Path(name).name != name or name in ("", ".", ".."):
                raise ValueError("模型文件名无效")
            rel = f"{part}/{name}"
            if (root / part).is_symlink() or (root / rel).is_symlink():
                raise RuntimeError("请移走模型目录中的符号链接 " + rel)
            if not valid(root / rel, spec, previous.get(rel)):
                missing.append((part, name, spec))
    if any(plan[part].get("local_conversion") for part, _, _ in missing):
        raise RuntimeError(
            "本地量化文件损坏或缺失。请从准备好的项目恢复 models 目录，避免混用原始分片。"
        )
    if missing and offline:
        raise RuntimeError(f"缺少或损坏 {len(missing)} 个文件，请联网恢复。")
    remaining = sum(spec[0] for _, _, spec in missing)
    free = shutil.disk_usage(root).free
    if missing:
        print(
            f"还需下载最多 {remaining / GIB:.1f} GiB。当前磁盘空闲 {free / GIB:.1f} GiB。"
        )
        if remaining + 15 * GIB > free:
            raise RuntimeError("磁盘空间不足，需要留出至少 15 GiB 系统空间。")
        from huggingface_hub import hf_hub_download

        for i, (part, name, spec) in enumerate(missing, 1):
            dest = root / part / name
            print(f"[{i}/{len(missing)}] {part}/{name} ({spec[0] / GIB:.2f} GiB)")
            group = plan[part]
            for attempt in range(2):
                hf_hub_download(
                    group["repo"],
                    name,
                    revision=group["rev"],
                    local_dir=dest.parent,
                    force_download=dest.exists() or attempt > 0,
                )
                if valid(dest, spec, None):
                    break
            else:
                raise RuntimeError("文件校验失败 " + name)
    receipt = {
        "revisions": {k: v["rev"] for k, v in plan.items()},
        "files": {
            f"{k}/{f}": stamp(root / k / f) for k, v in plan.items() for f in v["files"]
        },
    }
    if receipt != done:
        write_json(root / "ready.json", receipt)
    print("权重清单检查通过。推理阶段仅使用本地模型。")


if __name__ == "__main__":
    prepare(offline="--offline" in sys.argv)

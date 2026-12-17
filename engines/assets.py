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
ROOT = Path(__file__).resolve().parent.parent / "models"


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


BUNDLE = "Cheolhwilee/realtime-mlx-4bit"


def install_bundle(root, manifest, offline):
    """Use the GitHub checksums as the trust anchor, even across Hub updates."""
    from engines.mtp_weights import mtp_cache_key

    files = manifest["files"]
    if manifest["repo"] != BUNDLE or not files:
        raise ValueError("量化模型清单不匹配")
    key = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    previous = read_json(root / "ready.json")
    known = previous.get("files", {}) if previous.get("bundle") == key else {}
    groups = {name: {} for name in (*REPOS, "thinker-mtp")}
    missing = []
    for rel, spec in files.items():
        group, name = rel.split("/", 1)
        if group not in groups or "/" in name or name in ("", ".", "..") or not spec[1]:
            raise ValueError("无效的量化文件清单")
        target = root / rel
        if target.parent.is_symlink() or target.is_symlink():
            raise ValueError("模型路径不能是符号链接 " + rel)
        groups[group][name] = spec
        if not valid(target, spec, known.get(rel)):
            missing.append(rel)
    if any(not g for g in groups.values()):
        raise ValueError("量化模型组件不完整")
    if missing:
        if offline:
            raise RuntimeError(f"缺少或损坏 {len(missing)} 个量化文件，请运行 Start.command --prepare。")
        from huggingface_hub import hf_hub_download

        need = sum(files[rel][0] for rel in missing)
        if need + 15 * GIB > shutil.disk_usage(root).free:
            raise RuntimeError(f"请预留 {need / GIB + 15:.1f} GiB 磁盘空间。")
        incoming = root / ".incoming"
        if incoming.is_symlink():
            raise ValueError("模型下载目录不能是符号链接")
        for index, rel in enumerate(missing, 1):
            remote = rel.replace("/", "--")
            print(f"[{index}/{len(missing)}] {rel} · {files[rel][0]/GIB:.2f} GiB", flush=True)
            for attempt in range(2):
                path = Path(hf_hub_download(
                    BUNDLE, remote, local_dir=incoming, revision="main",
                    force_download=bool(attempt),
                ))
                if valid(path, files[rel], None):
                    (root / rel).parent.mkdir(exist_ok=True)
                    path.replace(root / rel)
                    break
            else:
                raise RuntimeError("量化文件校验失败 " + rel)
    stamps = {rel: stamp(root / rel) for rel in files}
    plan = {k: dict(repo=BUNDLE, rev=key, files=groups[k]) for k in REPOS}
    plan["thinker"]["local_conversion"] = "mlx-affine-4-g64"
    plan["atd"]["local_conversion"] = "atd-q4-g64-pruned-v1"
    plan["s2"]["local_conversion"] = "s2-q4f4"
    receipt = dict(bundle=key, revisions={k: key for k in REPOS}, files=stamps)
    mtp = dict(key=mtp_cache_key(), files={name: stamps["thinker-mtp/" + name] for name in groups["thinker-mtp"]})
    for path, data in ((root / "thinker-mtp/complete.json", mtp), (root / "revisions.json", plan), (root / "ready.json", receipt)):
        if read_json(path) != data:
            write_json(path, data)
    print("MLX 量化模型校验通过。")


def prepare(root=ROOT, offline=False):
    root.mkdir(exist_ok=True, parents=True)
    lock = root / "revisions.json"
    plan = read_json(lock)
    bundle = root.parent / "weights.json"
    if not plan or plan.get("thinker", {}).get("repo") == BUNDLE:
        if bundle.is_file():
            return install_bundle(root, read_json(bundle), offline)
        if root == ROOT:
            raise RuntimeError("缺少 weights.json，请恢复完整的 realtime 源码。")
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

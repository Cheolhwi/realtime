"""Fetch, quantize, and verify Thinker MTP speculative-decoding weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time
import urllib.error
import urllib.request

from engines.assets import GIB, read_json, stamp, write_json

THINKER_REPO = "fishaudio/realtime1-mini-thinker"
THINKER_REVISION = "ef956067ef3ec89fc59d9391719b5472854d8a59"
MTP_SHARD = "model-00014-of-00015.safetensors"
MTP_SHARD_URL = (
    f"https://huggingface.co/{THINKER_REPO}/resolve/{THINKER_REVISION}/{MTP_SHARD}"
)
EXPECTED_ETAG = "90326446242149d66b07b08a42140a200ace8cded79e62785751c064a77da13d"
EXPECTED_MTP_TENSORS = 785
EXPECTED_EXPERTS = 256

MTP_NORM_KEYS = (
    "pre_fc_norm_embedding.weight",
    "pre_fc_norm_hidden.weight",
    "norm.weight",
    "layers.0.input_layernorm.weight",
    "layers.0.post_attention_layernorm.weight",
    "layers.0.self_attn.q_norm.weight",
    "layers.0.self_attn.k_norm.weight",
)

MTP_QUANT_PREFIXES = (
    "layers.0.self_attn.q_proj",
    "layers.0.self_attn.k_proj",
    "layers.0.self_attn.v_proj",
    "layers.0.self_attn.o_proj",
    "layers.0.mlp.shared_expert.gate_proj",
    "layers.0.mlp.shared_expert.up_proj",
    "layers.0.mlp.shared_expert.down_proj",
    "layers.0.mlp.switch_mlp.gate_proj",
    "layers.0.mlp.switch_mlp.up_proj",
    "layers.0.mlp.switch_mlp.down_proj",
)


def mtp_cache_key(*, bits: int = 4, group_size: int = 64, mode: str = "affine") -> str:
    identity = (
        THINKER_REPO,
        THINKER_REVISION,
        MTP_SHARD,
        f"mtp:{mode}:b{bits}:g{group_size}:bf16fc:v1",
    )
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()


def mtp_cache_usable(path: Path, key: str) -> bool:
    try:
        receipt = read_json(path / "complete.json")
        if not receipt or receipt.get("key") != key or not receipt.get("files"):
            return False
        return all(
            Path(name).name == name and stamp(path / name) == sig
            for name, sig in receipt["files"].items()
        )
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _clean_etag(raw: str | None) -> str:
    if not raw:
        return ""
    val = raw.strip()
    if val.startswith("W/"):
        val = val[2:].strip()
    return val.strip('"')


def _fetch_range(
    url: str,
    start: int,
    end: int,
    *,
    timeout: int = 60,
    retries: int = 6,
) -> tuple[bytes, str]:
    expected_len = end - start + 1
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={start}-{end}",
                "User-Agent": "fish-realtime-mtp/1.0",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 206:
                    raise ValueError(
                        f"Expected HTTP 206 Partial Content for range {start}-{end}, got {resp.status}"
                    )
                etag = _clean_etag(resp.headers.get("ETag"))
                buf = bytearray()
                while len(buf) < expected_len:
                    part = resp.read(min(1 << 20, expected_len - len(buf)))
                    if not part:
                        break
                    buf.extend(part)
                if len(buf) != expected_len:
                    raise IOError(
                        f"Short range read: expected {expected_len}, got {len(buf)}"
                    )
                return bytes(buf), etag
        except (urllib.error.URLError, OSError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(8.0, 0.5 * (2**attempt)))
    raise RuntimeError(f"Range fetch failed for bytes {start}-{end}: {last_err}") from last_err


def fetch_mtp_raw_safetensors(
    output_path: Path,
    *,
    url: str = MTP_SHARD_URL,
    chunk_bytes: int = 16 * 1024 * 1024,
) -> dict:
    len_bytes, etag = _fetch_range(url, 0, 7)
    if EXPECTED_ETAG and etag != EXPECTED_ETAG:
        raise RuntimeError(f"Unexpected shard ETag {etag!r}, expected {EXPECTED_ETAG!r}")
    header_len = struct.unpack("<Q", len_bytes)[0]
    header_bytes, _ = _fetch_range(url, 8, 8 + header_len - 1)
    full_header = json.loads(header_bytes.decode("utf-8"))

    mtp_entries = {
        k: v
        for k, v in full_header.items()
        if k.startswith("mtp.") and isinstance(v, dict) and "data_offsets" in v
    }
    if len(mtp_entries) != EXPECTED_MTP_TENSORS:
        raise RuntimeError(
            f"Expected {EXPECTED_MTP_TENSORS} mtp.* tensors, found {len(mtp_entries)}"
        )

    ordered = sorted(mtp_entries.items(), key=lambda kv: kv[1]["data_offsets"][0])
    min_off = ordered[0][1]["data_offsets"][0]
    max_off = ordered[-1][1]["data_offsets"][1]
    cursor = min_off
    for key, meta in ordered:
        lo, hi = meta["data_offsets"]
        if lo != cursor:
            raise RuntimeError(f"Non-contiguous MTP layout at {key}: expected {cursor}, got {lo}")
        cursor = hi
    if cursor != max_off:
        raise RuntimeError(f"MTP layout end mismatch: {cursor} != {max_off}")

    payload_size = max_off - min_off
    abs_start = 8 + header_len + min_off
    rewritten_header = {
        k: {
            "dtype": v["dtype"],
            "shape": v["shape"],
            "data_offsets": [v["data_offsets"][0] - min_off, v["data_offsets"][1] - min_off],
        }
        for k, v in ordered
    }
    new_header_bytes = json.dumps(rewritten_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(new_header_bytes)) % 8
    if pad:
        new_header_bytes += b" " * pad
    prefix_bytes = struct.pack("<Q", len(new_header_bytes)) + new_header_bytes
    expected_total_file = len(prefix_bytes) + payload_size

    output_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    part_path = output_path.with_suffix(output_path.suffix + ".part")
    already = 0
    if part_path.is_file():
        existing_size = part_path.stat().st_size
        if existing_size >= len(prefix_bytes) and existing_size <= expected_total_file:
            with part_path.open("rb") as fh:
                if fh.read(len(prefix_bytes)) == prefix_bytes:
                    already = existing_size - len(prefix_bytes)
        if already == 0:
            part_path.unlink(missing_ok=True)

    mode = "r+b" if already > 0 else "wb"
    t0 = time.monotonic()
    with part_path.open(mode) as fh:
        if already == 0:
            fh.write(prefix_bytes)
        else:
            fh.seek(len(prefix_bytes) + already)
        done = already
        while done < payload_size:
            take = min(chunk_bytes, payload_size - done)
            r0 = abs_start + done
            r1 = r0 + take - 1
            data, _ = _fetch_range(url, r0, r1)
            fh.write(data)
            done += take
            if done == payload_size or (done // (128 * 1024 * 1024)) != (
                (done - take) // (128 * 1024 * 1024)
            ):
                elapsed = max(time.monotonic() - t0, 1e-3)
                rate = (done - already) / (1024 * 1024) / elapsed
                print(
                    f"[mtp-fetch] {done / (1024**2):.1f}/{payload_size / (1024**2):.1f} MiB "
                    f"({100.0 * done / payload_size:.1f}%, {rate:.1f} MiB/s)",
                    flush=True,
                )

    if part_path.stat().st_size != expected_total_file:
        raise RuntimeError(
            f"Downloaded raw MTP file size mismatch: {part_path.stat().st_size} != {expected_total_file}"
        )
    os.replace(part_path, output_path)
    return {
        "tensors": len(ordered),
        "payload_bytes": payload_size,
        "abs_start": abs_start,
        "abs_end": abs_start + payload_size - 1,
        "etag": etag,
    }


def sanitize_mtp_weights(raw_weights: dict) -> dict:
    import mlx.core as mx

    clean: dict[str, mx.array] = {}
    experts: dict[str, list[mx.array | None]] = {
        "gate_proj": [None] * EXPECTED_EXPERTS,
        "up_proj": [None] * EXPECTED_EXPERTS,
        "down_proj": [None] * EXPECTED_EXPERTS,
    }
    prefix = "mtp."
    expert_prefix = "layers.0.mlp.experts."

    for key, val in raw_weights.items():
        if not key.startswith(prefix):
            continue
        short = key[len(prefix) :]
        if short.startswith(expert_prefix):
            rest = short[len(expert_prefix) :]
            idx_s, proj_name, suffix = rest.split(".")
            if suffix != "weight" or proj_name not in experts:
                raise ValueError(f"Unexpected MTP expert key: {key}")
            experts[proj_name][int(idx_s)] = val
        else:
            clean[short] = val

    for proj_name, slots in experts.items():
        if any(s is None for s in slots):
            raise ValueError(f"Incomplete MTP experts for {proj_name}")
        clean[f"layers.0.mlp.switch_mlp.{proj_name}.weight"] = mx.stack(slots, axis=0)

    for norm_key in MTP_NORM_KEYS:
        if norm_key not in clean:
            raise KeyError(f"Missing required MTP norm tensor: {norm_key}")
        w = clean[norm_key]
        clean[norm_key] = (w.astype(mx.float32) + 1.0).astype(w.dtype)

    return clean


def quantize_mtp_weights(
    sanitized: dict,
    *,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "affine",
) -> dict:
    import mlx.core as mx

    out: dict[str, mx.array] = {}
    quant_weight_keys = {f"{p}.weight": p for p in MTP_QUANT_PREFIXES}
    for key, val in sanitized.items():
        base = quant_weight_keys.get(key)
        if base is not None:
            qw, scales, *biases = mx.quantize(
                val, group_size=group_size, bits=bits, mode=mode
            )
            out[f"{base}.weight"] = qw
            out[f"{base}.scales"] = scales
            if biases:
                out[f"{base}.biases"] = biases[0]
        else:
            out[key] = val
    mx.eval(out)
    return out


def prepare_mtp_cache(
    cache_dir: Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    mode: str = "affine",
    save_bf16_path: Path | None = None,
    keep_raw_path: Path | None = None,
    force: bool = False,
) -> Path:
    import mlx.core as mx

    target = Path(cache_dir) / "thinker-mtp"
    key = mtp_cache_key(bits=bits, group_size=group_size, mode=mode)
    if (
        not force
        and mtp_cache_usable(target, key)
        and (save_bf16_path is None or save_bf16_path.is_file())
    ):
        return target

    Path(cache_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
    if shutil.disk_usage(cache_dir).free < 4 * GIB:
        raise RuntimeError("磁盘剩余空间不足 4 GiB，无法准备 Thinker MTP 权重。")

    with tempfile.TemporaryDirectory(dir=cache_dir, prefix=".building-mtp-") as tmp:
        tmp_dir = Path(tmp)
        raw_file = keep_raw_path if keep_raw_path is not None else (tmp_dir / "mtp_raw.safetensors")
        if not raw_file.is_file():
            meta = fetch_mtp_raw_safetensors(raw_file)
            print(
                f"[mtp-fetch] fetched {meta['tensors']} tensors "
                f"({meta['payload_bytes'] / (1024**2):.1f} MiB, etag={meta['etag'][:12]})",
                flush=True,
            )

        raw = mx.load(str(raw_file))
        sanitized = sanitize_mtp_weights(raw)
        mx.eval(sanitized)
        del raw

        if save_bf16_path is not None:
            save_bf16_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            bf16_tmp = save_bf16_path.with_suffix(".tmp.safetensors")
            mx.save_safetensors(str(bf16_tmp), sanitized)
            os.replace(bf16_tmp, save_bf16_path)

        quantized = quantize_mtp_weights(
            sanitized, bits=bits, group_size=group_size, mode=mode
        )
        del sanitized

        packed = tmp_dir / "packed"
        packed.mkdir()
        weight_name = f"mtp-q{bits}.safetensors"
        mx.save_safetensors(str(packed / weight_name), quantized)
        config = {
            "repo": THINKER_REPO,
            "revision": THINKER_REVISION,
            "shard": MTP_SHARD,
            "weights_file": weight_name,
            "quantization": {
                "bits": bits,
                "group_size": group_size,
                "mode": mode,
                "quantized_prefixes": list(MTP_QUANT_PREFIXES),
                "bf16_kept": ["fc", "layers.0.mlp.gate", "layers.0.mlp.shared_expert_gate", "norms"],
            },
        }
        write_json(packed / "config.json", config)
        receipt = {
            "key": key,
            "files": {f.name: stamp(f) for f in packed.iterdir() if f.is_file()},
        }
        write_json(packed / "complete.json", receipt)
        stale = tmp_dir / "stale"
        moved_old = False
        if target.exists():
            target.rename(stale)
            moved_old = True
        try:
            packed.rename(target)
        except OSError:
            if moved_old and not target.exists():
                stale.rename(target)
            raise
    return target


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fetch and quantize Thinker native MTP weights.")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "cache",
    )
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--save-bf16", type=Path, default=None)
    ap.add_argument("--keep-raw", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    target = prepare_mtp_cache(
        args.cache_dir,
        bits=args.bits,
        group_size=args.group_size,
        save_bf16_path=args.save_bf16,
        keep_raw_path=args.keep_raw,
        force=args.force,
    )
    size_mb = sum(f.stat().st_size for f in target.iterdir() if f.is_file()) / (1024**2)
    print(f"MTP cache ready at {target} ({size_mb:.1f} MiB)")


if __name__ == "__main__":
    main()

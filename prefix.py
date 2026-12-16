"""One immutable prompt checkpoint, never a transcript or a live audio cache."""

from __future__ import annotations
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from assets import stamp as file_stamp


def _digest(path):
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prime(session, directory: Path, revision: str):
    """Prime the initial *text* prefix only. Never call on an active or continued turn."""
    import mlx.core as mx

    lm = session.model.language_model
    if (
        session.prompt_tokens
        or session._closed
        or len(session._pcm)
        or not session._queue.empty()
    ):
        raise ValueError("仅允许在首帧输入前复用系统提示")
    if not session.prefix or any(not c.empty() for c in session._cache):
        return "skipped"
    layers = lm.make_cache()
    kinds = [type(c).__name__ for c in layers]
    if not set(kinds) <= {"KVCache", "ArraysCache"}:
        return "skipped"
    tokens = list(session.prefix)
    digest = sha256(
        json.dumps(
            [revision, str(mx.default_device()), tokens, kinds, 1],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    file = directory / "system.safetensors"
    marker = directory / "system.json"
    hit = False
    if marker.is_file() and file.is_file():
        try:
            meta = json.loads(marker.read_text())
            cur_stamp = file_stamp(file)
            stamp_ok = meta.get("stamp") == cur_stamp
            if (
                meta["key"] == digest
                and file.stat().st_size < 256 * 2**20
                and (stamp_ok or meta["hash"] == _digest(file))
            ):
                values = mx.load(str(file))
                if len(values) != 2 * len(kinds):
                    raise ValueError("Incomplete prefix")
                for i, layer in enumerate(layers):
                    xs = [values[f"{i}.{k}"] for k in range(2)]
                    if kinds[i] == "KVCache":
                        if any(x.ndim != 4 or x.shape[2] != len(tokens) for x in xs):
                            raise ValueError("Cache prefix length mismatch")
                        step = getattr(layer, "step", 256)
                        rem = (-len(tokens)) % step
                        if rem:
                            layer.keys = mx.concatenate(
                                [
                                    xs[0],
                                    mx.zeros(
                                        (xs[0].shape[0], xs[0].shape[1], rem, xs[0].shape[3]),
                                        dtype=xs[0].dtype,
                                    ),
                                ],
                                axis=2,
                            )
                            layer.values = mx.concatenate(
                                [
                                    xs[1],
                                    mx.zeros(
                                        (xs[1].shape[0], xs[1].shape[1], rem, xs[1].shape[3]),
                                        dtype=xs[1].dtype,
                                    ),
                                ],
                                axis=2,
                            )
                            layer.offset = len(tokens)
                        else:
                            layer.state = xs
                    else:
                        layer.state = xs
                mx.eval([c.state for c in layers])
                hit = True
        except (ValueError, RuntimeError, OSError, TypeError, KeyError):
            hit = False
    if not hit:
        layers = lm.make_cache()
        lm.model(mx.array([tokens]), cache=layers)
        values = {
            f"{i}.{j}": mx.contiguous(value)
            for i, c in enumerate(layers)
            for j, value in enumerate(c.state)
        }
        if len(values) != len(layers) * 2:
            return "skipped"
        mx.eval(values)
        if sum(x.nbytes for x in values.values()) > 256 * 2**20:
            return "skipped"
        with TemporaryDirectory(dir=directory) as td:
            tmp = Path(td) / file.name
            mx.save_safetensors(str(tmp), values)
            digest_hex = _digest(tmp)
            tmp.replace(file)
            marker_tmp = Path(td) / marker.name
            marker_tmp.write_text(
                json.dumps(dict(key=digest, hash=digest_hex, stamp=file_stamp(file)))
            )
            marker_tmp.replace(marker)
    # A private cache per session. MLX detaches the backing arrays upon update.
    session._cache = layers
    session.prompt_tokens = len(tokens)
    return "hit" if hit else "built"

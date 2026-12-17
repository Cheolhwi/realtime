"""Persistent SSD prompt prefix KV/GDN cache for Thinker sessions."""

from __future__ import annotations
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from engines.assets import stamp as file_stamp


def _digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def static_prefix_len(model, system_prompt, tools=None, enable_thinking=False) -> int:
    """Return the exact token prefix length shared with and without dynamic history."""
    prompt_fn = getattr(model, "_prompt", None)
    if not callable(prompt_fn):
        return 0
    try:
        base = list(prompt_fn(None, system_prompt, None, tools, enable_thinking)[0])
        with_hist = list(
            prompt_fn(
                None,
                system_prompt,
                [
                    {"role": "user", "content": "ctx"},
                    {"role": "assistant", "content": "ok"},
                ],
                tools,
                enable_thinking,
            )[0]
        )
    except Exception:
        return 0
    k = 0
    for tok_a, tok_b in zip(base, with_hist):
        if tok_a != tok_b:
            break
        k += 1
    return k


def prime(session, directory: Path, revision: str, *, static_len: int | None = None) -> str:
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
    if not set(kinds) <= {"KVCache", "ArraysCache", "GDNCache"}:
        return "skipped"
    mtp = getattr(lm, "mtp", None)
    has_mtp = mtp is not None and hasattr(session, "_mtp_cache")
    mtp_tag = getattr(mtp, "_cache_key", "mtp") if has_mtp else None
    tokens = list(session.prefix)
    if static_len is not None and 0 < static_len < len(tokens):
        static_tokens = tokens[:static_len]
        tail_tokens = tokens[static_len:]
    else:
        static_tokens = tokens
        tail_tokens = []
    digest = sha256(
        json.dumps(
            [revision, str(mx.default_device()), static_tokens, kinds, mtp_tag, 2],
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    file = directory / "system.safetensors"
    marker = directory / "system.json"
    hit = False
    mtp_cache = None
    mtp_last_h = None

    def _restore_kv(layer, xs, expected_len):
        if any(x.ndim != 4 or x.shape[2] != expected_len for x in xs):
            raise ValueError("Cache prefix length mismatch")
        step = getattr(layer, "step", 256)
        rem = (-expected_len) % step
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
            layer.offset = expected_len
        else:
            layer.state = xs

    expected_tensors = 2 * len(kinds) + (
        (3 if len(static_tokens) > 1 else 1) if has_mtp else 0
    )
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
                if len(values) != expected_tensors:
                    raise ValueError("Incomplete prefix")
                for i, layer in enumerate(layers):
                    xs = [values[f"{i}.{k}"] for k in range(2)]
                    if kinds[i] == "KVCache":
                        _restore_kv(layer, xs, len(static_tokens))
                    else:
                        layer.state = xs
                to_eval = [c.state for c in layers]
                if has_mtp:
                    from mlx_audio.lm.models.cache import KVCache

                    mtp_cache = KVCache()
                    if len(static_tokens) > 1:
                        _restore_kv(
                            mtp_cache,
                            [values["mtp.0"], values["mtp.1"]],
                            len(static_tokens) - 1,
                        )
                        to_eval.append(mtp_cache.state)
                    mtp_last_h = values["mtp.last_h"]
                    if mtp_last_h.ndim != 3 or mtp_last_h.shape[:2] != (1, 1):
                        raise ValueError("Invalid MTP last hidden shape")
                    to_eval.append(mtp_last_h)
                mx.eval(to_eval)
                hit = True
        except (ValueError, RuntimeError, OSError, TypeError, KeyError):
            hit = False
            mtp_cache = None
            mtp_last_h = None
    if not hit:
        layers = lm.make_cache()
        emb = lm.model.embed_tokens(mx.array([static_tokens]))
        hidden = lm.model(None, input_embeddings=emb, cache=layers)
        values = {
            f"{i}.{j}": mx.contiguous(value)
            for i, c in enumerate(layers)
            for j, value in enumerate(c.state)
        }
        if len(values) != len(layers) * 2:
            return "skipped"
        if has_mtp:
            from mlx_audio.lm.models.cache import KVCache

            mtp_cache = KVCache()
            if len(static_tokens) > 1:
                mtp(emb[:, 1:, :], hidden[:, :-1, :], mtp_cache)
                for j, value in enumerate(mtp_cache.state):
                    values[f"mtp.{j}"] = mx.contiguous(value)
            mtp_last_h = mx.contiguous(hidden[:, -1:, :])
            values["mtp.last_h"] = mtp_last_h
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
    if tail_tokens:
        tail_emb = lm.model.embed_tokens(mx.array([tail_tokens]))
        tail_hidden = lm.model(None, input_embeddings=tail_emb, cache=layers)
        if has_mtp:
            from engines.thinker import _advance_mtp_cache

            mtp_last_h = _advance_mtp_cache(
                mtp, mtp_cache, mtp_last_h, tail_emb, tail_hidden
            )
            mx.eval([c.state for c in layers], mtp_cache.state, mtp_last_h)
        else:
            mx.eval([c.state for c in layers])
    session._cache = layers
    if has_mtp:
        session._mtp_cache = mtp_cache
        session._mtp_last_hidden = mtp_last_h
    session.prompt_tokens = len(tokens)
    if hasattr(session, "context_tokens"):
        session.context_tokens = len(tokens)
    return "hit" if hit else "built"

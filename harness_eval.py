"""Offline and optional live-Metal evaluation runner for the Fish voice agent."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import time
import traceback
from typing import Any
import unicodedata

from agent.scenarios import CATEGORIES, Scenario, scenarios_for


def _live_metal_probe() -> dict[str, Any]:
    """Run real Metal environment check and live smoke test when models are ready."""
    from engines import assets
    from bootstrap import args_for
    from audio.runtime import AudioOut, Policy
    import voice

    try:
        voice.check()
    except Exception as exc:
        raise RuntimeError(f"Metal unavailable: {exc}") from exc

    ready_file = assets.ROOT / "ready.json"
    if not ready_file.is_file():
        raise RuntimeError(
            "Metal is available, but local models are not prepared "
            f"({ready_file} not found). Run Start.command --prepare first."
        )

    args = args_for(["--offline", "--smoke", "--no-trace"])
    models = voice.load_all(args)
    out = AudioOut(args.buffer)
    policy = Policy(enabled=not args.no_eager)
    session = voice.session_for(models, out, args)
    try:
        voice.smoke(session, out, policy)
    finally:
        session.close()
    return {
        "metal_available": True,
        "commits": policy.commits,
        "ttfa_ms": list(policy.ttfa),
        "underflows": out.underflows,
    }


def _run_scenario(scenario: Scenario) -> dict[str, Any]:
    t0 = time.perf_counter()
    metrics: dict[str, Any] = {}
    ok = False
    error = ""
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            result = scenario.fn()
        if isinstance(result, dict):
            metrics = result
        ok = True
    except BaseException as exc:  # noqa: BLE001 - capture assertion/runtime errors per scenario
        if isinstance(exc, KeyboardInterrupt):
            raise
        tb_lines = traceback.format_exception_only(type(exc), exc)
        error = "".join(tb_lines).strip()
        if scenario.id == "live_metal_probe" and not metrics:
            metrics = {"metal_available": False}
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "id": scenario.id,
        "title": scenario.title,
        "category": scenario.category,
        "ok": ok,
        "duration_ms": duration_ms,
        "metrics": metrics,
        "error": error,
    }


def run_suite(suite: str = "all", *, live_metal: bool = False) -> dict[str, Any]:
    """Execute the requested evaluation suite and return a structured scorecard."""
    selected = list(scenarios_for(suite))
    if live_metal:
        selected.append(
            Scenario(
                id="live_metal_probe",
                title="Live Metal device check and end-to-end smoke",
                category="live",
                fn=_live_metal_probe,
            )
        )

    t0 = time.perf_counter()
    results = [_run_scenario(sc) for sc in selected]
    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    passed = sum(1 for r in results if r["ok"])
    total = len(results)
    failed = total - passed
    return {
        "suite": suite,
        "passed": passed,
        "failed": failed,
        "total": total,
        "duration_ms": duration_ms,
        "ok": failed == 0 and total > 0,
        "results": results,
    }


def _summarize_metrics(metrics: dict[str, Any], max_len: int = 44) -> str:
    if not metrics:
        return "-"
    parts = []
    for key, value in metrics.items():
        if isinstance(value, (list, dict)):
            rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        else:
            rendered = str(value)
        parts.append(f"{key}={rendered}")
    text = ", ".join(parts)
    if len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


def _disp_width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text)


def _pad_right(text: str, width: int) -> str:
    return text + " " * max(0, width - _disp_width(text))


def _pad_left(text: str, width: int) -> str:
    return " " * max(0, width - _disp_width(text)) + text


def _truncate_width(text: str, max_width: int) -> str:
    if _disp_width(text) <= max_width:
        return text
    out: list[str] = []
    cur = 0
    for ch in text:
        w = 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        if cur + w > max_width - 1:
            break
        out.append(ch)
        cur += w
    return "".join(out) + "…"


def format_scorecard(report: dict[str, Any]) -> str:
    """Format a structured evaluation report into a readable scorecard table."""
    rows = report.get("results", [])
    headers = ("ID", "CATEGORY", "STATUS", "MS", "DETAIL")
    table_rows = []
    for r in rows:
        status = "PASS" if r["ok"] else "FAIL"
        detail = _summarize_metrics(r.get("metrics", {})) if r["ok"] else r.get("error", "")
        detail = _truncate_width(detail, 64)
        table_rows.append(
            (
                str(r["id"]),
                str(r["category"]),
                status,
                f"{r['duration_ms']:.1f}",
                detail,
            )
        )

    widths = [
        max(_disp_width(headers[i]), *(_disp_width(row[i]) for row in table_rows))
        if table_rows
        else _disp_width(headers[i])
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"

    def fmt_row(cols: tuple[str, ...]) -> str:
        return "| " + " | ".join(
            _pad_left(cols[i], widths[i]) if i == 3 else _pad_right(cols[i], widths[i])
            for i in range(len(cols))
        ) + " |"

    lines = [
        f"Voice Agent Harness Scorecard · suite={report['suite']} · "
        f"{report['passed']}/{report['total']} passed ({report['duration_ms']:.1f} ms)",
        sep,
        fmt_row(headers),
        sep,
        *(fmt_row(row) for row in table_rows),
        sep,
        f"OVERALL: {'PASS' if report['ok'] else 'FAIL'} "
        f"(passed={report['passed']}, failed={report['failed']}, total={report['total']})",
    ]
    return "\n".join(lines)


def _write_json_atomic(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=".harness-",
        suffix=".json",
        delete=False,
    ) as handle:
        tmp_path = Path(handle.name)
        handle.write(payload)
    tmp_path.replace(path)


def _build_parser() -> argparse.ArgumentParser:
    choices = ("all", *CATEGORIES)
    parser = argparse.ArgumentParser(
        prog="harness_eval",
        description="Run the offline (or live-Metal) voice agent evaluation harness.",
    )
    parser.add_argument(
        "--suite",
        choices=choices,
        default="all",
        help="Scenario category to execute (default: all).",
    )
    parser.add_argument(
        "--live-metal",
        action="store_true",
        help="Append a live Metal check + smoke probe scenario.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full scorecard report as JSON.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Write the full JSON report to this file path.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    report = run_suite(args.suite, live_metal=args.live_metal)
    if args.out:
        _write_json_atomic(Path(args.out), report)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_scorecard(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

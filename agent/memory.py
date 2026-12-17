"""Local SQLite FTS5 trigram episodic & preference memory store."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any

from tools.manager import Tool, ToolError

DEFAULT_MEMORY_DB_NAME = "memory.local.sqlite"
MAX_FACT_CHARS = 240
MAX_QUERY_CHARS = 200
MAX_SPOKEN_CHARS = 1200
MAX_SUMMARY_CHARS = 2400
ALLOWED_FACT_KINDS = frozenset({"preference", "constraint", "fact", "dismissed_topic"})
ALLOWED_FACT_STATUSES = frozenset({"active", "dismissed"})

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|<>\n]{0,64}\|>")
_TERM_SPLIT_RE = re.compile(
    r"[\s,，。！？!?、;；:：/\\|()（）\[\]【】\"'“”‘’\-—·+~～…]+"
)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_CJK_STOP_BIGRAMS = frozenset(
    {
        "一下",
        "什么",
        "怎么",
        "怎样",
        "那个",
        "这个",
        "之前",
        "刚才",
        "上次",
        "我们",
        "你们",
        "他们",
        "这里",
        "那里",
        "可以",
        "应该",
        "知道",
        "记得",
        "没有",
        "不是",
        "不要",
        "记住",
        "帮我",
        "给你",
        "查一",
        "搜一",
        "记忆",
        "话题",
    }
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _clean_text(text: Any, *, max_chars: int | None = None, single_line: bool = False) -> str:
    if text is None:
        return ""
    s = str(text)
    if any("\ud800" <= ch <= "\udfff" for ch in s):
        s = s.encode("utf-8", "ignore").decode("utf-8")
    s = _CONTROL_RE.sub("", s)
    s = _SPECIAL_TOKEN_RE.sub("", s)
    s = s.replace("<|", "").replace("|>", "")
    if single_line:
        s = " ".join(s.split())
    else:
        s = "\n".join(" ".join(line.split()) for line in s.splitlines()).strip()
    s = s.strip()
    if max_chars is not None and len(s) > max_chars:
        if max_chars <= 1:
            return s[:max_chars]
        return s[: max_chars - 1].rstrip() + "…"
    return s


def _fts5_quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def _like_pattern(term: str) -> str:
    escaped = (
        term.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )
    return f"%{escaped}%"


def _extract_terms(query: str) -> list[str]:
    parts = [p.strip() for p in _TERM_SPLIT_RE.split(query) if p.strip()]
    terms: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if len(part) >= 2:
            key = part.casefold()
            if key not in seen:
                seen.add(key)
                terms.append(part)
    return terms[:8]


def _extract_cjk_ngrams(query: str, n: int, *, limit: int) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for run in _CJK_RUN_RE.findall(query):
        if len(run) <= n:
            continue
        for i in range(len(run) - n + 1):
            gram = run[i : i + n]
            if n == 2 and gram in _CJK_STOP_BIGRAMS:
                continue
            if gram not in seen:
                seen.add(gram)
                out.append(gram)
                if len(out) >= limit:
                    return out
    return out


def _parse_json_list(raw: Any) -> list[Any]:
    if not isinstance(raw, str) or not raw:
        return []
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []


class MemoryStore:
    """Thread-safe local SQLite store for episodic summaries, turns, and user facts."""

    def __init__(self, db_path: Path | str | None = ":memory:") -> None:
        self._lock = threading.RLock()
        self._closed = False
        self._path: Path | None = None

        if db_path is None or str(db_path) == ":memory:":
            connect_target = ":memory:"
        else:
            target = Path(db_path)
            for candidate in (
                target,
                Path(f"{target}-wal"),
                Path(f"{target}-shm"),
            ):
                if candidate.is_symlink():
                    raise ValueError(f"Refusing to open symlinked memory database: {candidate}")
            missing_parents: list[Path] = []
            cur_parent = target.parent
            while not cur_parent.exists() and cur_parent != cur_parent.parent:
                missing_parents.append(cur_parent)
                cur_parent = cur_parent.parent
            target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            for created_dir in missing_parents:
                try:
                    os.chmod(created_dir, 0o700)
                except OSError:
                    pass
            # Pre-create the database file with 0o600 before sqlite3.connect so neither
            # the main DB nor SQLite's WAL/SHM sidecars are ever created world-readable.
            if not target.exists():
                flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
                try:
                    fd = os.open(str(target), flags, 0o600)
                except FileExistsError:
                    if target.is_symlink():
                        raise ValueError(
                            f"Refusing to open symlinked memory database: {target}"
                        ) from None
                else:
                    try:
                        os.chmod(fd, 0o600)
                    except OSError:
                        pass
                    finally:
                        os.close(fd)
            elif not target.is_symlink():
                try:
                    os.chmod(target, 0o600)
                except OSError:
                    pass
            self._path = target
            connect_target = str(target)

        self._conn = sqlite3.connect(
            connect_target,
            check_same_thread=False,
            timeout=5.0,
        )
        self._conn.row_factory = sqlite3.Row
        try:
            with self._lock:
                self._configure_and_init()
                self._enforce_permissions()
        except BaseException:
            self._closed = True
            try:
                self._conn.close()
            except Exception:
                pass
            raise

    def _configure_and_init(self) -> None:
        cur = self._conn.cursor()
        try:
            cur.execute("PRAGMA busy_timeout=5000;")
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")

            cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                session_id TEXT NOT NULL DEFAULT '',
                active_topic TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL,
                archived_topics TEXT NOT NULL DEFAULT '',
                facts_json TEXT NOT NULL DEFAULT '[]',
                turn_count INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                session_id TEXT NOT NULL DEFAULT '',
                turn_id INTEGER NOT NULL DEFAULT 0,
                spoken TEXT NOT NULL,
                interrupted INTEGER NOT NULL DEFAULT 0,
                tools_json TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                kind TEXT NOT NULL DEFAULT 'preference',
                content TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL DEFAULT 'active'
            );

            CREATE INDEX IF NOT EXISTS idx_episodes_created
                ON episodes(created_at DESC, id DESC);
            CREATE INDEX IF NOT EXISTS idx_turns_created
                ON turns(created_at DESC, id DESC);
            CREATE INDEX IF NOT EXISTS idx_facts_status_updated
                ON facts(status, updated_at DESC, id DESC);

            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                active_topic,
                summary,
                archived_topics,
                facts_json,
                content='episodes',
                content_rowid='id',
                tokenize='trigram'
            );

            CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                INSERT INTO episodes_fts(rowid, active_topic, summary, archived_topics, facts_json)
                VALUES (new.id, new.active_topic, new.summary, new.archived_topics, new.facts_json);
            END;

            CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
                INSERT INTO episodes_fts(episodes_fts, rowid, active_topic, summary, archived_topics, facts_json)
                VALUES ('delete', old.id, old.active_topic, old.summary, old.archived_topics, old.facts_json);
            END;

            CREATE TRIGGER IF NOT EXISTS episodes_au AFTER UPDATE ON episodes BEGIN
                INSERT INTO episodes_fts(episodes_fts, rowid, active_topic, summary, archived_topics, facts_json)
                VALUES ('delete', old.id, old.active_topic, old.summary, old.archived_topics, old.facts_json);
                INSERT INTO episodes_fts(rowid, active_topic, summary, archived_topics, facts_json)
                VALUES (new.id, new.active_topic, new.summary, new.archived_topics, new.facts_json);
            END;

            CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                spoken,
                tools_json,
                content='turns',
                content_rowid='id',
                tokenize='trigram'
            );

            CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
                INSERT INTO turns_fts(rowid, spoken, tools_json)
                VALUES (new.id, new.spoken, new.tools_json);
            END;

            CREATE TRIGGER IF NOT EXISTS turns_ad AFTER DELETE ON turns BEGIN
                INSERT INTO turns_fts(turns_fts, rowid, spoken, tools_json)
                VALUES ('delete', old.id, old.spoken, old.tools_json);
            END;

            CREATE TRIGGER IF NOT EXISTS turns_au AFTER UPDATE ON turns BEGIN
                INSERT INTO turns_fts(turns_fts, rowid, spoken, tools_json)
                VALUES ('delete', old.id, old.spoken, old.tools_json);
                INSERT INTO turns_fts(rowid, spoken, tools_json)
                VALUES (new.id, new.spoken, new.tools_json);
            END;

            CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
                content,
                kind,
                content='facts',
                content_rowid='id',
                tokenize='trigram'
            );

            CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
                INSERT INTO facts_fts(rowid, content, kind)
                VALUES (new.id, new.content, new.kind);
            END;

            CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
                INSERT INTO facts_fts(facts_fts, rowid, content, kind)
                VALUES ('delete', old.id, old.content, old.kind);
            END;

            CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE ON facts BEGIN
                INSERT INTO facts_fts(facts_fts, rowid, content, kind)
                VALUES ('delete', old.id, old.content, old.kind);
                INSERT INTO facts_fts(rowid, content, kind)
                VALUES (new.id, new.content, new.kind);
            END;
            """
            )
            self._conn.commit()
        finally:
            cur.close()

    def _enforce_permissions(self) -> None:
        if self._path is None:
            return
        for candidate in (
            self._path,
            Path(f"{self._path}-wal"),
            Path(f"{self._path}-shm"),
        ):
            try:
                if candidate.exists() and not candidate.is_symlink():
                    os.chmod(candidate, 0o600)
            except OSError:
                pass

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MemoryStore is closed")

    def record_turn(
        self,
        spoken: str,
        *,
        session_id: str = "",
        turn_id: int = 0,
        interrupted: bool = False,
        tool_calls: list[dict] | None = None,
    ) -> int | None:
        clean_spoken = _clean_text(spoken, max_chars=MAX_SPOKEN_CHARS, single_line=True)
        clean_tools: list[dict[str, Any]] = []
        if isinstance(tool_calls, (list, tuple)):
            for item in tool_calls:
                if not isinstance(item, dict):
                    continue
                name = _clean_text(item.get("name", ""), max_chars=80, single_line=True)
                if not name:
                    continue
                entry: dict[str, Any] = {"name": name}
                status = _clean_text(item.get("status", ""), max_chars=32, single_line=True)
                if status:
                    entry["status"] = status
                digest = _clean_text(item.get("digest", ""), max_chars=200, single_line=True)
                if digest:
                    entry["digest"] = digest
                clean_tools.append(entry)
        if not clean_spoken and not clean_tools:
            return None

        clean_session = _clean_text(session_id, max_chars=64, single_line=True)
        tools_json = json.dumps(clean_tools, ensure_ascii=False, separators=(",", ":"))
        created_at = _now_iso()
        with self._lock:
            self._ensure_open()
            with self._conn:
                cur = self._conn.execute(
                    """
                    INSERT INTO turns (created_at, session_id, turn_id, spoken, interrupted, tools_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        clean_session,
                        max(0, int(turn_id)),
                        clean_spoken,
                        1 if interrupted else 0,
                        tools_json,
                    ),
                )
            self._enforce_permissions()
            return int(cur.lastrowid)

    def archive_episode(
        self,
        summary: str,
        *,
        active_topic: str = "",
        archived_topics: str = "",
        facts: list[str] | None = None,
        session_id: str = "",
        turn_count: int = 0,
    ) -> int | None:
        clean_summary = _clean_text(summary, max_chars=MAX_SUMMARY_CHARS)
        clean_active = _clean_text(active_topic, max_chars=240, single_line=True)
        clean_archived = _clean_text(archived_topics, max_chars=600, single_line=True)
        clean_session = _clean_text(session_id, max_chars=64, single_line=True)

        clean_facts: list[str] = []
        seen: set[str] = set()
        if isinstance(facts, (list, tuple)):
            for item in facts:
                val = _clean_text(item, max_chars=MAX_FACT_CHARS, single_line=True)
                if val and val not in seen:
                    seen.add(val)
                    clean_facts.append(val)

        if not (clean_summary or clean_active or clean_archived or clean_facts):
            return None
        if not clean_summary:
            bits = [b for b in (clean_active, clean_archived) if b]
            clean_summary = "；".join(bits) if bits else "；".join(clean_facts[:5])

        facts_json = json.dumps(clean_facts, ensure_ascii=False, separators=(",", ":"))
        created_at = _now_iso()
        with self._lock:
            self._ensure_open()
            with self._conn:
                cur = self._conn.execute(
                    """
                    INSERT INTO episodes (
                        created_at, session_id, active_topic, summary,
                        archived_topics, facts_json, turn_count
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        created_at,
                        clean_session,
                        clean_active,
                        clean_summary,
                        clean_archived,
                        facts_json,
                        max(0, int(turn_count)),
                    ),
                )
            self._enforce_permissions()
            return int(cur.lastrowid)

    def save_fact(
        self,
        content: str,
        *,
        kind: str = "preference",
        status: str = "active",
    ) -> dict[str, Any]:
        clean_kind = kind.strip() if isinstance(kind, str) else ""
        if clean_kind not in ALLOWED_FACT_KINDS:
            raise ValueError(f"Unsupported fact kind: {kind!r}")
        clean_status = status.strip() if isinstance(status, str) else ""
        if clean_status not in ALLOWED_FACT_STATUSES:
            raise ValueError(f"Unsupported fact status: {status!r}")
        clean_content = _clean_text(content, max_chars=MAX_FACT_CHARS, single_line=True)
        if not clean_content:
            raise ValueError("Fact content cannot be empty")

        now = _now_iso()
        with self._lock:
            self._ensure_open()
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO facts (created_at, updated_at, kind, content, status)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(content) DO UPDATE SET
                        updated_at = excluded.updated_at,
                        kind = excluded.kind,
                        status = excluded.status
                    """,
                    (now, now, clean_kind, clean_content, clean_status),
                )
                row = self._conn.execute(
                    """
                    SELECT id, created_at, updated_at, kind, content, status
                    FROM facts
                    WHERE content = ?
                    """,
                    (clean_content,),
                ).fetchone()
            self._enforce_permissions()
            assert row is not None
            return self._fact_dict(row)

    def dismiss_fact(self, query_or_id: str | int) -> int:
        now = _now_iso()
        with self._lock:
            self._ensure_open()
            with self._conn:
                if isinstance(query_or_id, int) and not isinstance(query_or_id, bool):
                    cur = self._conn.execute(
                        """
                        UPDATE facts
                        SET status = 'dismissed', updated_at = ?
                        WHERE id = ? AND status = 'active'
                        """,
                        (now, query_or_id),
                    )
                else:
                    clean_q = _clean_text(query_or_id, max_chars=MAX_FACT_CHARS, single_line=True)
                    if not clean_q:
                        return 0
                    cur = self._conn.execute(
                        """
                        UPDATE facts
                        SET status = 'dismissed', updated_at = ?
                        WHERE status = 'active'
                          AND (content = ? OR content LIKE ? ESCAPE '\\')
                        """,
                        (now, clean_q, _like_pattern(clean_q)),
                    )
            self._enforce_permissions()
            return int(cur.rowcount)

    def list_facts(self, *, status: str = "active", limit: int = 20) -> list[dict[str, Any]]:
        lim = int(limit)
        if lim <= 0:
            return []
        with self._lock:
            self._ensure_open()
            if status == "all":
                rows = self._conn.execute(
                    """
                    SELECT id, created_at, updated_at, kind, content, status
                    FROM facts
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (lim,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT id, created_at, updated_at, kind, content, status
                    FROM facts
                    WHERE status = ?
                    ORDER BY updated_at DESC, id DESC
                    LIMIT ?
                    """,
                    (status, lim),
                ).fetchall()
        return [self._fact_dict(r) for r in rows]

    def recent_episodes(self, limit: int = 5) -> list[dict[str, Any]]:
        lim = int(limit)
        if lim <= 0:
            return []
        with self._lock:
            self._ensure_open()
            rows = self._conn.execute(
                """
                SELECT id, created_at, session_id, active_topic, summary,
                       archived_topics, facts_json, turn_count
                FROM episodes
                ORDER BY id DESC
                LIMIT ?
                """,
                (lim,),
            ).fetchall()
        return [self._episode_dict(r) for r in rows]

    @staticmethod
    def _fact_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "kind": row["kind"],
            "content": row["content"],
            "status": row["status"],
        }

    @staticmethod
    def _episode_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "session_id": row["session_id"],
            "active_topic": row["active_topic"],
            "summary": row["summary"],
            "archived_topics": row["archived_topics"],
            "facts": _parse_json_list(row["facts_json"]),
            "turn_count": int(row["turn_count"]),
        }

    @staticmethod
    def _turn_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "created_at": row["created_at"],
            "session_id": row["session_id"],
            "turn_id": int(row["turn_id"]),
            "spoken": row["spoken"],
            "interrupted": bool(row["interrupted"]),
            "tool_calls": _parse_json_list(row["tools_json"]),
        }

    def _search_table(
        self,
        *,
        table: str,
        fts_table: str,
        select_cols: str,
        like_cols: tuple[str, ...],
        extra_where: str,
        order_tiebreak: str,
        clean_query: str,
        terms: list[str],
        limit: int,
    ) -> list[sqlite3.Row]:
        rows: list[sqlite3.Row] = []

        # 1. FTS5 trigram exact phrase match when query has >= 3 characters.
        if len(clean_query) >= 3:
            fts_expr = _fts5_quote(clean_query)
            where_extra = f" AND ({extra_where})" if extra_where else ""
            try:
                rows = self._conn.execute(
                    f"""
                    SELECT {select_cols}
                    FROM {fts_table}
                    JOIN {table} AS t ON t.id = {fts_table}.rowid
                    WHERE {fts_table} MATCH ?{where_extra}
                    ORDER BY bm25({fts_table}) ASC, {order_tiebreak}
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            if rows:
                return rows

        # 2. Substring LIKE match for exact cleaned query (covers <3 chars and trigram misses).
        like_clause = " OR ".join(f"t.{col} LIKE ? ESCAPE '\\'" for col in like_cols)
        where_parts = [f"({like_clause})"]
        if extra_where:
            where_parts.append(f"({extra_where})")
        pat = _like_pattern(clean_query)
        params: list[Any] = [pat] * len(like_cols) + [limit]
        rows = self._conn.execute(
            f"""
            SELECT {select_cols}
            FROM {table} AS t
            WHERE {' AND '.join(where_parts)}
            ORDER BY {order_tiebreak}
            LIMIT ?
            """,
            params,
        ).fetchall()
        if rows:
            return rows

        # 3. Multi-keyword fallback: match any meaningful term (>=2 chars), ranked by hit count + recency.
        if terms and not (len(terms) == 1 and terms[0].casefold() == clean_query.casefold()):
            rows = self._search_terms(
                table=table,
                fts_table=fts_table,
                select_cols=select_cols,
                like_cols=like_cols,
                extra_where=extra_where,
                order_tiebreak=order_tiebreak,
                terms=terms,
                limit=limit,
            )
            if rows:
                return rows

        # 4. Unspaced CJK compound query fallback (e.g. "杭州国家版本馆预约规则", "避开镜头"):
        # try FTS5 trigram OR first for BM25 ranking, then filtered bigram LIKE scoring.
        cjk_trigrams = _extract_cjk_ngrams(clean_query, 3, limit=16)
        if cjk_trigrams:
            rows = self._search_terms(
                table=table,
                fts_table=fts_table,
                select_cols=select_cols,
                like_cols=like_cols,
                extra_where=extra_where,
                order_tiebreak=order_tiebreak,
                terms=cjk_trigrams,
                limit=limit,
            )
            if rows:
                return rows

        cjk_bigrams = _extract_cjk_ngrams(clean_query, 2, limit=12)
        if cjk_bigrams:
            return self._search_terms(
                table=table,
                fts_table=fts_table,
                select_cols=select_cols,
                like_cols=like_cols,
                extra_where=extra_where,
                order_tiebreak=order_tiebreak,
                terms=cjk_bigrams,
                limit=limit,
            )
        return []

    def _search_terms(
        self,
        *,
        table: str,
        fts_table: str,
        select_cols: str,
        like_cols: tuple[str, ...],
        extra_where: str,
        order_tiebreak: str,
        terms: list[str],
        limit: int,
    ) -> list[sqlite3.Row]:
        # If every term is >= 3 chars, try FTS5 OR query first for BM25 ranking.
        if all(len(term) >= 3 for term in terms):
            fts_or = " OR ".join(_fts5_quote(term) for term in terms)
            where_extra = f" AND ({extra_where})" if extra_where else ""
            try:
                rows = self._conn.execute(
                    f"""
                    SELECT {select_cols}
                    FROM {fts_table}
                    JOIN {table} AS t ON t.id = {fts_table}.rowid
                    WHERE {fts_table} MATCH ?{where_extra}
                    ORDER BY bm25({fts_table}) ASC, {order_tiebreak}
                    LIMIT ?
                    """,
                    (fts_or, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                rows = []
            if rows:
                return rows

        # Mixed-length or short (<3 char) multi-keyword terms: scored LIKE search.
        score_terms: list[str] = []
        or_clauses: list[str] = []
        score_params: list[Any] = []
        where_params: list[Any] = []
        for term in terms:
            t_pat = _like_pattern(term)
            cond = "(" + " OR ".join(f"t.{col} LIKE ? ESCAPE '\\'" for col in like_cols) + ")"
            score_terms.append(f"CASE WHEN {cond} THEN 1 ELSE 0 END")
            or_clauses.append(cond)
            score_params.extend([t_pat] * len(like_cols))
            where_params.extend([t_pat] * len(like_cols))

        score_expr = " + ".join(score_terms)
        combined_where = "(" + " OR ".join(or_clauses) + ")"
        if extra_where:
            combined_where = f"({extra_where}) AND {combined_where}"

        return self._conn.execute(
            f"""
            SELECT {select_cols}, ({score_expr}) AS _match_score
            FROM {table} AS t
            WHERE {combined_where}
            ORDER BY _match_score DESC, {order_tiebreak}
            LIMIT ?
            """,
            [*score_params, *where_params, limit],
        ).fetchall()

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        include_turns: bool = True,
    ) -> dict[str, Any]:
        clean = _clean_text(query, max_chars=MAX_QUERY_CHARS, single_line=True)
        lim = max(1, min(50, int(limit)))
        if not clean:
            return {
                "query": "",
                "facts": [],
                "episodes": [],
                "turns": [],
                "count": 0,
            }

        terms = _extract_terms(clean)
        with self._lock:
            self._ensure_open()
            fact_rows = self._search_table(
                table="facts",
                fts_table="facts_fts",
                select_cols="t.id, t.created_at, t.updated_at, t.kind, t.content, t.status",
                like_cols=("content", "kind"),
                extra_where="t.status = 'active'",
                order_tiebreak="t.updated_at DESC, t.id DESC",
                clean_query=clean,
                terms=terms,
                limit=lim,
            )
            episode_rows = self._search_table(
                table="episodes",
                fts_table="episodes_fts",
                select_cols=(
                    "t.id, t.created_at, t.session_id, t.active_topic, "
                    "t.summary, t.archived_topics, t.facts_json, t.turn_count"
                ),
                like_cols=("active_topic", "summary", "archived_topics", "facts_json"),
                extra_where="",
                order_tiebreak="t.id DESC",
                clean_query=clean,
                terms=terms,
                limit=lim,
            )
            turn_rows: list[sqlite3.Row] = []
            if include_turns:
                turn_rows = self._search_table(
                    table="turns",
                    fts_table="turns_fts",
                    select_cols=(
                        "t.id, t.created_at, t.session_id, t.turn_id, "
                        "t.spoken, t.interrupted, t.tools_json"
                    ),
                    like_cols=("spoken", "tools_json"),
                    extra_where="",
                    order_tiebreak="t.id DESC",
                    clean_query=clean,
                    terms=terms,
                    limit=lim,
                )

        facts = [self._fact_dict(r) for r in fact_rows]
        episodes = [self._episode_dict(r) for r in episode_rows]
        turns = [self._turn_dict(r) for r in turn_rows]
        return {
            "query": clean,
            "facts": facts,
            "episodes": episodes,
            "turns": turns,
            "count": len(facts) + len(episodes) + len(turns),
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            episodes_n = int(self._conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            turns_n = int(self._conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0])
            active_facts_n = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM facts WHERE status = 'active'"
                ).fetchone()[0]
            )
        return {
            "episodes": episodes_n,
            "turns": turns_n,
            "active_facts": active_facts_n,
            "db_path": self._path.name if self._path is not None else ":memory:",
        }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _format_search_summary(self, res: dict[str, Any]) -> str:
        if res["count"] == 0:
            return f"本地记忆中暂未找到与「{res['query']}」相关的记录。"
        lines: list[str] = []
        if res["facts"]:
            fact_bits = [f"[{f['kind']}] {f['content']}" for f in res["facts"]]
            lines.append("用户偏好/事实：" + "；".join(fact_bits))
        if res["episodes"]:
            ep_bits = []
            for ep in res["episodes"]:
                topic = ep.get("active_topic") or ep.get("archived_topics") or ""
                body = _clean_text(ep.get("summary", ""), max_chars=140, single_line=True)
                ep_bits.append(f"{topic}：{body}" if topic and topic not in body else body)
            lines.append("历史话题归档：" + "；".join(ep_bits))
        if res["turns"]:
            turn_bits = [
                _clean_text(t.get("spoken", ""), max_chars=100, single_line=True)
                for t in res["turns"]
                if t.get("spoken")
            ]
            if turn_bits:
                lines.append("相关对话片段：" + "；".join(turn_bits))
        return _clean_text("\n".join(lines), max_chars=1200)

    def make_tools(self) -> list[Tool]:
        async def run_memory_search(args: dict[str, Any]) -> dict[str, Any]:
            raw_query = args.get("query")
            if not isinstance(raw_query, str) or not raw_query.strip():
                raise ToolError("请提供要搜索的记忆关键词。")
            raw_limit = args.get("limit", 5)
            if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
                limit = 5
            else:
                limit = max(1, min(10, raw_limit))
            try:
                res = await asyncio.to_thread(self.search, raw_query, limit=limit)
            except (RuntimeError, sqlite3.Error):
                raise ToolError("本地记忆库暂时不可用。") from None
            compact_facts = [
                {"id": f["id"], "kind": f["kind"], "content": f["content"]}
                for f in res["facts"]
            ]
            compact_episodes = [
                {
                    "id": e["id"],
                    "created_at": e["created_at"],
                    "active_topic": e["active_topic"],
                    "summary": _clean_text(e["summary"], max_chars=240, single_line=True),
                    "archived_topics": e["archived_topics"],
                }
                for e in res["episodes"]
            ]
            compact_turns = [
                {
                    "id": t["id"],
                    "created_at": t["created_at"],
                    "turn_id": t["turn_id"],
                    "spoken": _clean_text(t["spoken"], max_chars=160, single_line=True),
                }
                for t in res["turns"]
            ]
            return {
                "query": res["query"],
                "count": res["count"],
                "facts": compact_facts,
                "episodes": compact_episodes,
                "turns": compact_turns,
                "summary": self._format_search_summary(res),
            }

        async def run_memory_save(args: dict[str, Any]) -> dict[str, Any]:
            raw_fact = args.get("fact")
            if not isinstance(raw_fact, str) or not raw_fact.strip():
                raise ToolError("请提供需要记住的具体内容。")
            kind = str(args.get("kind") or "preference")
            try:
                saved = await asyncio.to_thread(self.save_fact, raw_fact, kind=kind)
            except ValueError as exc:
                raise ToolError(str(exc)) from None
            except (RuntimeError, sqlite3.Error):
                raise ToolError("本地记忆库暂时不可用。") from None
            return {
                "saved": True,
                "fact": saved["content"],
                "kind": saved["kind"],
            }

        search_tool = Tool(
            name="memory_search",
            title="搜索记忆",
            description=(
                "搜索本地历史对话、已归档的旧话题和用户偏好记忆。"
                "当用户提到之前聊过、上次说过、还记得吗，或需要回忆历史细节时调用。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_QUERY_CHARS,
                        "description": "要回忆的关键词、话题或偏好",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                        "description": "每类最多返回的条数，默认 5",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            run=run_memory_search,
            source="本地记忆",
            timeout=5,
            allow_auto=True,
        )
        save_tool = Tool(
            name="memory_save",
            title="保存记忆",
            description=(
                "将用户的长期偏好、明确要求、个人事实或不想再提的话题保存到本地记忆。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_FACT_CHARS,
                        "description": "简洁明了的记忆条目",
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["preference", "constraint", "fact", "dismissed_topic"],
                        "description": "记忆类型：preference、constraint、fact 或 dismissed_topic",
                    },
                },
                "required": ["fact"],
                "additionalProperties": False,
            },
            run=run_memory_save,
            source="本地记忆",
            timeout=5,
            allow_auto=True,
        )
        return [search_tool, save_tool]

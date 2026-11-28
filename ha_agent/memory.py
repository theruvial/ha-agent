"""Long-term notes and a documents folder, searched by meaning with nomic-embed-text.

Embeddings come from Ollama (Strata serves only the chat model), pinned to the CPU so the
graphics card stays free for Strata. nomic-embed-text wants a prefix on every input:
"search_query: " for questions and "search_document: " for stored text; results are
noticeably worse without them.

The store is a JSON file: text, a little metadata, and each vector as base64 float32
(about 4 KB per entry). Vectors are normalized when saved, so similarity is a dot
product. Plain Python is fast enough for a few thousand entries, so no numpy and no
database.
"""
from __future__ import annotations

import asyncio
import base64
import json
import math
import os
import re
import sqlite3
import stat
import time
from array import array
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable

import aiohttp

from . import web_read
from .files import is_direct_directory, is_linked

DEFAULT_EMBED_URL = "http://127.0.0.1:11434"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
EMBED_BATCH = 64            # chunks per Ollama request
# nomic scores unrelated text 0.40-0.50 and real matches 0.58+ (measured on real notes), so a
# hit must clear MIN_SCORE and be within MARGIN of the best one.
NOTE_MIN_SCORE = 0.50
DOC_MIN_SCORE = 0.50
MARGIN = 0.10
DOC_CHUNK_CHARS = 1200      # about a page; small enough to quote, big enough to keep context
DOC_SNIPPET_CHARS = 700     # how much of each hit goes back to the model
DOC_MAX_FILE_BYTES = 5_000_000
DOC_MAX_CHUNKS = 400        # per file, so one huge log can't swamp the index
DOC_REFRESH_SECONDS = 60    # re-scan the folder at most this often
TEXT_EXTS = {".txt", ".md", ".markdown", ".rst", ".log", ".csv", ".tsv", ".json", ".yaml",
             ".yml", ".ini", ".toml", ".html", ".htm", ".py", ".js", ".ts", ".cs", ".java",
             ".c", ".cpp", ".h", ".go", ".rs", ".sh", ".ps1", ".sql"}


class EmbedError(RuntimeError):
    """The embedding server couldn't be used. The message is safe to show the model."""


class Embedder:
    def __init__(self, url: str, model: str, session: Callable[[], aiohttp.ClientSession]):
        self.url, self.model, self._session = url.rstrip("/"), model, session

    async def embed(self, texts: list[str], kind: str) -> list[array]:
        """Unit-length vectors for texts; kind is "query" or "document"."""
        prefix = "search_query: " if kind == "query" else "search_document: "
        out: list[array] = []
        for i in range(0, len(texts), EMBED_BATCH):
            body = {"model": self.model, "input": [prefix + t for t in texts[i:i + EMBED_BATCH]],
                    "keep_alive": "10m", "options": {"num_gpu": 0}}   # CPU: leave VRAM to Strata
            try:
                async with self._session().post(f"{self.url}/api/embed", json=body,
                                                timeout=aiohttp.ClientTimeout(total=120)) as r:
                    data = await r.json(content_type=None)
                    if r.status >= 400:
                        raise EmbedError(f"embedding server error {r.status}: "
                                         f"{str(data.get('error', ''))[:200]}")
            except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as e:
                raise EmbedError(f"the embedding server (Ollama at {self.url}) isn't answering "
                                 f"({type(e).__name__})") from e
            out += [_unit(v) for v in data.get("embeddings", [])]
        if len(out) != len(texts):
            raise EmbedError("the embedding server returned the wrong number of vectors")
        return out


def _unit(v) -> array:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return array("f", (x / n for x in v))


def _dot(a: array, b: array) -> float:
    return sum(x * y for x, y in zip(a, b))


def _pack(v: array) -> str:
    return base64.b64encode(v.tobytes()).decode("ascii")


def _unpack(s: str) -> array:
    v = array("f")
    v.frombytes(base64.b64decode(s))
    return v


class _Store:
    """Entries (dicts) with a "vector" kept as an array in memory, base64 on disk."""

    def __init__(self, path: Path):
        self.path = path
        self.entries: list[dict] = []
        self.meta: dict = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            self.meta = data.get("meta", {})
            self.entries = [{**e, "vector": _unpack(e["vector"])} for e in data.get("entries", [])]
        except FileNotFoundError:
            pass
        except (ValueError, KeyError, TypeError) as e:
            # Keep the damaged file for a human; start empty rather than crash the bot.
            path.replace(path.with_suffix(f".broken-{int(time.time())}.json"))
            self.entries = []
            self.meta = {"recovered_from": str(e)[:200]}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"meta": self.meta,
                "entries": [{**e, "vector": _pack(e["vector"])} for e in self.entries]}
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)   # never leave a half-written index behind

    def ranked(self, query: array, min_score: float) -> list[tuple[float, dict]]:
        scored = sorted(((_dot(query, e["vector"]), e) for e in self.entries), key=lambda s: -s[0])
        if not scored or scored[0][0] < min_score:
            return []
        floor = max(min_score, scored[0][0] - MARGIN)
        return [s for s in scored if s[0] >= floor]


class Notes:
    """Durable facts, decisions, and preferences within a personal or conversation scope."""

    def __init__(self, path: Path, embedder: Embedder):
        self.embedder = embedder
        self.store = _Store(path)
        self._lock = asyncio.Lock()

    def has_notes(self, scope: str | None) -> bool:
        return any(e.get("scope") == scope for e in self.store.entries)

    async def save(self, text: str, by: str | None = None, scope: str | None = None, *,
                   preference: bool = False) -> str:
        text = " ".join((text or "").split())
        if not text:
            return "error: nothing to save"
        async with self._lock:
            for e in self.store.entries:
                if e.get("scope") == scope and e["text"].lower() == text.lower():
                    if preference and not e.get("preference"):
                        e["preference"] = True
                        self.store.save()
                    return f"already saved as note {e['id']}"
            [vec] = await self.embedder.embed([text], "document")
            nid = max((e["id"] for e in self.store.entries), default=0) + 1
            entry = {"id": nid, "text": text, "saved": datetime.now().strftime("%Y-%m-%d"),
                     "scope": scope, "model": self.embedder.model}
            if preference:
                entry["preference"] = True
            if by:
                entry["by"] = by
            self.store.entries.append({**entry, "vector": vec})
            if "legacy_model" not in self.store.meta:
                self.store.meta["legacy_model"] = self.store.meta.get("model", self.embedder.model)
            self.store.meta["model"] = self.embedder.model
            self.store.save()
        return f"saved as note {nid}"

    def preferences(self, scope: str | None, limit: int = 2) -> list[dict]:
        return [e for e in reversed(self.store.entries) if e.get("scope") == scope and e.get("preference")][:limit]

    def list(self, scope: str | None, contains: str = "") -> str:
        entries = [e for e in self.store.entries
                   if e.get("scope") == scope and contains.casefold() in e["text"].casefold()]
        recent = entries[-20:]
        output = [f"note {e['id']}: {e['text']}" for e in recent]
        if len(entries) > len(recent):
            output.append("[Showing the 20 most recent notes. Search to find older notes.]")
        return "\n".join(output) or "no notes saved yet"

    async def recall(self, query: str, scope: str | None, limit: int = 5) -> list[dict]:
        entries = [e for e in self.store.entries if e.get("scope") == scope]
        if not entries:
            return []
        [q] = await self.embedder.embed([query], "query")
        # Legacy notes have only store-level model metadata.
        old_model = self.store.meta.get("legacy_model", self.store.meta.get("model"))
        compatible = [e for e in entries if e.get("model", old_model) == self.embedder.model]
        return _rank(q, compatible, NOTE_MIN_SCORE)[:limit]

    async def search(self, query: str, limit: int = 5, scope: str | None = None) -> str:
        if not self.has_notes(scope):
            return "no notes saved yet"
        hits = await self.recall(query, scope, limit)
        if not hits:
            return f"no note matches {query!r}"
        return "\n".join(f"note {e['id']} ({e['saved']}{', from ' + e['by'] if e.get('by') else ''}): "
                         f"{e['text']}" for e in hits)

    async def delete(self, note_id: int, scope: str | None = None) -> str:
        async with self._lock:
            for i, e in enumerate(self.store.entries):
                if e["id"] == note_id and e.get("scope") == scope:
                    del self.store.entries[i]
                    self.store.save()
                    return f"deleted note {note_id}: {e['text']}"
        return f"error: there's no note {note_id}. Call search_notes to find the right number."

    async def edit(self, note_id: int, text: str, scope: str | None) -> str:
        text = " ".join(text.split())
        if not text:
            return "error: enter the corrected memory"
        async with self._lock:
            for i, entry in enumerate(self.store.entries):
                if entry["id"] == note_id and entry.get("scope") == scope:
                    [vector] = await self.embedder.embed([text], "document")
                    self.store.entries[i] = {**entry, "text": text, "vector": vector,
                                             "model": self.embedder.model}
                    self.store.save()
                    return f"updated note {note_id}"
        return f"error: there's no note {note_id} in this conversation's memory scope"


def _rank(query: array, entries: list[dict], minimum: float) -> list[dict]:
    scored = sorted(((_dot(query, e["vector"]), e) for e in entries if len(e["vector"]) == len(query)),
                    key=lambda item: -item[0])
    if not scored or scored[0][0] < minimum:
        return []
    floor = max(minimum, scored[0][0] - MARGIN)
    return [entry for score, entry in scored if score >= floor]


class ConversationMemory:
    """Bounded durable exchanges, indexed lazily with the configured embedding model."""

    def __init__(self, path: Path, embedder: Embedder):
        self.path = path
        self.embedder = embedder

    @contextmanager
    def _connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS exchanges (
                id INTEGER PRIMARY KEY AUTOINCREMENT, conversation TEXT NOT NULL, message TEXT,
                user_text TEXT, answer TEXT, model TEXT, vector TEXT,
                UNIQUE(conversation, message)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS exchanges_recent ON exchanges(conversation, id DESC)")
            yield db

    def claim(self, cid: str, message_id: str) -> bool:
        with self._connect() as db:
            result = db.execute("INSERT OR IGNORE INTO exchanges(conversation, message) VALUES (?, ?)",
                                (cid, message_id))
            if result.rowcount:
                self._prune(db, cid)
            return bool(result.rowcount)

    def record(self, cid: str, message_id: str | None, user: str | None, answer: str | None) -> None:
        if user is None and message_id is None:
            return
        with self._connect() as db:
            if message_id is None:
                db.execute("INSERT INTO exchanges(conversation, user_text, answer) VALUES (?, ?, ?)",
                           (cid, user, answer))
                self._prune(db, cid)
            elif user is not None:
                db.execute("UPDATE exchanges SET user_text = ?, answer = ? WHERE conversation = ? AND message = ?",
                           (user, answer, cid, message_id))

    @staticmethod
    def _prune(db: sqlite3.Connection, cid: str) -> None:
        db.execute("""DELETE FROM exchanges WHERE conversation = ? AND id < (
            SELECT id FROM exchanges WHERE conversation = ? ORDER BY id DESC LIMIT 1 OFFSET 499
        )""", (cid, cid))

    def recent(self, cid: str, limit: int) -> list[dict]:
        if limit <= 0:
            return []
        with self._connect() as db:
            rows = db.execute("""SELECT user_text, answer FROM exchanges
                WHERE conversation = ? AND user_text IS NOT NULL ORDER BY id DESC LIMIT ?""",
                              (cid, limit)).fetchall()
        return [{"role": role, "content": text} for user, answer in reversed(rows)
                for role, text in (("user", user), ("assistant", answer))]

    def forget(self, cid: str) -> None:
        with self._connect() as db:
            db.execute("DELETE FROM exchanges WHERE conversation = ? AND message IS NULL", (cid,))
            db.execute("""UPDATE exchanges SET user_text = NULL, answer = NULL, model = NULL, vector = NULL
                WHERE conversation = ?""", (cid,))

    async def recall(self, cid: str, query: str, recent: int = 0, limit: int = 4) -> list[str]:
        with self._connect() as db:
            rows = db.execute("""SELECT id, user_text, answer, model, vector FROM exchanges
                WHERE conversation = ? AND user_text IS NOT NULL ORDER BY id DESC LIMIT 500 OFFSET ?""",
                              (cid, recent)).fetchall()
        if not rows:
            return []
        entries = []
        pending = []
        for rowid, user, answer, model, vector in rows:
            entry = {"id": rowid, "text": f"User: {user}\nAssistant: {answer}"}
            if model == self.embedder.model and vector:
                entry["vector"] = _unpack(vector)
                entries.append(entry)
            else:
                pending.append(entry)
        # Prioritize unindexed exchanges with query terms, then backfill the rest over time.
        terms = set(re.findall(r"\w{3,}", query.casefold()))
        pending.sort(key=lambda entry: -len(terms.intersection(re.findall(r"\w{3,}", entry["text"].casefold()))))
        pending = pending[:24]
        [q] = await self.embedder.embed([query], "query")
        if pending:
            vectors = await self.embedder.embed([entry["text"] for entry in pending], "document")
            with self._connect() as db:
                for entry, vector in zip(pending, vectors):
                    result = db.execute("""UPDATE exchanges SET model = ?, vector = ?
                        WHERE id = ? AND conversation = ? AND user_text IS NOT NULL""",
                                        (self.embedder.model, _pack(vector), entry["id"], cid))
                    if result.rowcount:
                        entries.append({**entry, "vector": vector})
        return [entry["text"] for entry in _rank(q, entries, NOTE_MIN_SCORE)[:limit]]


class Docs:
    """A folder of the user's files, chunked and embedded; re-indexed when files change."""

    def __init__(self, folder: Path, path: Path, embedder: Embedder,
                 excluded: Callable[[Path], bool] | None = None):
        self.folder, self.embedder = folder, embedder
        self.excluded = excluded
        self.store = _Store(path)
        self._lock = asyncio.Lock()
        self._checked = 0.0

    def _files(self) -> dict[str, tuple[float, int]]:
        found = {}
        if not is_direct_directory(self.folder.absolute()):
            raise EmbedError("the documents folder must be a direct directory")
        for root, dirs, names in os.walk(self.folder):
            valid_dirs = []
            for directory in dirs:
                try:
                    path = Path(root, directory)
                    if (not directory.startswith(".") and not is_linked(path.lstat())
                            and (self.excluded is None or not self.excluded(path))):
                        valid_dirs.append(directory)
                except OSError:
                    continue
            dirs[:] = valid_dirs
            for n in names:
                p = Path(root, n)
                if p.suffix.lower() in TEXT_EXTS or (p.suffix.lower() == ".pdf" and _has_pdf()):
                    try:
                        st = p.lstat()
                    except OSError:
                        continue
                    if (not is_linked(st) and stat.S_ISREG(st.st_mode) and st.st_size <= DOC_MAX_FILE_BYTES
                            and (self.excluded is None or not self.excluded(p))):
                        found[str(p.relative_to(self.folder))] = (st.st_mtime, st.st_size)
        return found

    async def refresh(self, force: bool = False) -> str:
        """Embed new and changed files, drop deleted ones. Returns a one-line summary."""
        async with self._lock:
            if not force and time.monotonic() - self._checked < DOC_REFRESH_SECONDS:
                return ""
            if not self.folder.is_dir():
                raise EmbedError(f"the documents folder {self.folder} doesn't exist")
            files = await asyncio.to_thread(self._files)
            have = {e["file"]: (e["mtime"], e["size"]) for e in self.store.entries}
            source = str(self.folder.resolve())
            changed_index = (self.store.meta.get("model") != self.embedder.model
                             or self.store.meta.get("source") != source)
            entries = [] if changed_index else self.store.entries
            if changed_index:
                have = {}
            changed = [f for f, sig in files.items() if have.get(f) != tuple(sig)]
            gone = set(have) - set(files)
            keep = [e for e in entries if e["file"] not in gone and e["file"] not in changed]
            added = 0
            for f in changed:
                chunks = await asyncio.to_thread(_read_chunks, self.folder / f)
                if chunks:
                    vecs = await self.embedder.embed(chunks, "document")
                    mtime, size = files[f]
                    keep += [{"file": f, "part": i + 1, "text": c, "mtime": mtime, "size": size,
                              "vector": v} for i, (c, v) in enumerate(zip(chunks, vecs))]
                    added += 1
            if changed or gone or changed_index:
                self.store.entries = keep
                self.store.meta["model"] = self.embedder.model
                self.store.meta["source"] = source
                self.store.save()
            self._checked = time.monotonic()
            return f"indexed {added} file(s), removed {len(gone)}, {len(files)} in the folder"

    async def search(self, query: str, limit: int = 4) -> str:
        await self.refresh()
        if not self.store.entries:
            return f"the documents folder ({self.folder}) has no readable files"
        [q] = await self.embedder.embed([query], "query")
        hits = self.store.ranked(q, DOC_MIN_SCORE)[:limit]
        if not hits:
            return f"nothing in the documents folder matches {query!r}"
        out = []
        for _, e in hits:
            text = e["text"] if len(e["text"]) <= DOC_SNIPPET_CHARS else e["text"][:DOC_SNIPPET_CHARS] + "..."
            out.append(f"--- {e['file']} (part {e['part']}) ---\n{text}")
        return "\n".join(out)


def _has_pdf() -> bool:
    try:
        import pypdf  # noqa: F401
        return True
    except ImportError:
        return False


def _read_chunks(path: Path) -> list[str]:
    """A file's text split into about-a-page chunks at headings and blank lines."""
    try:
        if path.suffix.lower() == ".pdf":
            import pypdf
            text = "\n\n".join(p.extract_text() or "" for p in pypdf.PdfReader(str(path)).pages)
        else:
            text = path.read_text(encoding="utf-8", errors="replace")
            if path.suffix.lower() in (".html", ".htm"):
                text = web_read.extract(text)[0]
    except Exception:   # one unreadable file must not stop the rest of the folder
        return []
    text = text.strip()
    if not text:
        return []
    return [c for c in web_read.paginate(text, DOC_CHUNK_CHARS) if c.strip()][:DOC_MAX_CHUNKS]

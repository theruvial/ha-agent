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
import time
from array import array
from datetime import datetime
from pathlib import Path
from typing import Callable

import aiohttp

from . import web_read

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
    """Things the user asked the assistant to remember, shared by every conversation."""

    def __init__(self, path: Path, embedder: Embedder):
        self.embedder = embedder
        self.store = _Store(path)
        self._lock = asyncio.Lock()

    async def save(self, text: str, by: str | None = None) -> str:
        text = " ".join((text or "").split())
        if not text:
            return "error: nothing to save"
        async with self._lock:
            for e in self.store.entries:
                if e["text"].lower() == text.lower():
                    return f"already saved as note {e['id']}"
            [vec] = await self.embedder.embed([text], "document")
            nid = max((e["id"] for e in self.store.entries), default=0) + 1
            entry = {"id": nid, "text": text, "saved": datetime.now().strftime("%Y-%m-%d")}
            if by:
                entry["by"] = by
            self.store.entries.append({**entry, "vector": vec})
            self.store.meta["model"] = self.embedder.model
            self.store.save()
        return f"saved as note {nid}"

    async def search(self, query: str, limit: int = 5) -> str:
        if not self.store.entries:
            return "no notes saved yet"
        [q] = await self.embedder.embed([query], "query")
        hits = self.store.ranked(q, NOTE_MIN_SCORE)[:limit]
        if not hits:
            return f"no note matches {query!r}"
        return "\n".join(f"note {e['id']} ({e['saved']}{', from ' + e['by'] if e.get('by') else ''}): "
                         f"{e['text']}" for _, e in hits)

    async def delete(self, note_id: int) -> str:
        async with self._lock:
            for i, e in enumerate(self.store.entries):
                if e["id"] == note_id:
                    del self.store.entries[i]
                    self.store.save()
                    return f"deleted note {note_id}: {e['text']}"
        return f"error: there's no note {note_id}. Call search_notes to find the right number."


class Docs:
    """A folder of the user's files, chunked and embedded; re-indexed when files change."""

    def __init__(self, folder: Path, path: Path, embedder: Embedder):
        self.folder, self.embedder = folder, embedder
        self.store = _Store(path)
        self._lock = asyncio.Lock()
        self._checked = 0.0

    def _files(self) -> dict[str, tuple[float, int]]:
        found = {}
        for root, dirs, names in os.walk(self.folder):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for n in names:
                p = Path(root, n)
                if p.suffix.lower() in TEXT_EXTS or (p.suffix.lower() == ".pdf" and _has_pdf()):
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    if st.st_size <= DOC_MAX_FILE_BYTES:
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
            if self.store.meta.get("model") not in (None, self.embedder.model):
                have = {}                                   # new model: vectors don't compare
                self.store.entries = []
            changed = [f for f, sig in files.items() if have.get(f) != tuple(sig)]
            gone = set(have) - set(files)
            keep = [e for e in self.store.entries if e["file"] not in gone and e["file"] not in changed]
            added = 0
            for f in changed:
                chunks = await asyncio.to_thread(_read_chunks, self.folder / f)
                if chunks:
                    vecs = await self.embedder.embed(chunks, "document")
                    mtime, size = files[f]
                    keep += [{"file": f, "part": i + 1, "text": c, "mtime": mtime, "size": size,
                              "vector": v} for i, (c, v) in enumerate(zip(chunks, vecs))]
                    added += 1
            if changed or gone:
                self.store.entries = keep
                self.store.meta["model"] = self.embedder.model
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

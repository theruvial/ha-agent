"""Text-file tools for an explicitly configured, conversation-scoped workspace."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import stat
import tempfile
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from threading import Lock

from .attachments import Attachment, attachment_text


MAX_FILE_BYTES = 256 * 1024
MAX_READ_CHARS = 5000
_WINDOWS_DEVICE = re.compile(r"(?i)(?:con|prn|aux|nul|com[0-9¹²³]|lpt[0-9¹²³])(?:\.|$)")
_ALIAS = re.compile(r"[a-z][a-z0-9_-]{1,31}")


@dataclass(frozen=True)
class _Grant:
    path: Path
    access: str
    users: frozenset[str]
    conversations: frozenset[str]
    dm_access: bool


def is_linked(info: os.stat_result) -> bool:
    return (stat.S_ISLNK(info.st_mode)
            or bool(getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
            or (stat.S_ISREG(info.st_mode) and info.st_nlink > 1))


def is_direct_directory(path: Path) -> bool:
    """Recognize directory aliases such as Windows short names without following links."""
    try:
        return path.is_dir() and all(not is_linked(part.lstat()) for part in (path, *path.parents))
    except OSError:
        return False


class FileWorkspace:
    def __init__(self, root: Path, grants_path: Path | None = None):
        self.root = root.expanduser().resolve()
        self._lock = Lock()
        self.grants = {}
        self._state_files = frozenset({
            "notes.json", "notes.tmp", "timers.json", "timers.tmp", "learned.json", "learned.tmp",
            "docs_index.json", "docs_index.tmp", "conversations.sqlite3", "conversations.sqlite3-journal",
            "conversations.sqlite3-wal", "conversations.sqlite3-shm",
            "folder_access.json", "folder_access.tmp",
        })
        self._grants_file = grants_path.expanduser().resolve() if grants_path is not None else None
        self._approved_file = self.root.parent / "folder_access.json"
        self.grants = self._load_grants(self._grants_file) if self._grants_file else {}
        self._approved = self._load_grants(self._approved_file) if self._approved_file.exists() else {}

    @staticmethod
    def _load_grants(grants_path: Path) -> dict[str, _Grant]:
        data = json.loads(grants_path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("folder grants must be a JSON object")
        grants = {}
        for alias, grant in data.items():
            if not _ALIAS.fullmatch(alias) or alias == "attachment" or not isinstance(grant, dict):
                raise ValueError(f"invalid folder grant: {alias}")
            path_value = grant.get("path")
            if not isinstance(path_value, str) or not path_value:
                raise ValueError(f"invalid path for folder grant: {alias}")
            path = Path(path_value).expanduser()
            access = grant.get("access", "read_write")
            users = grant.get("discord_user_ids")
            channels = grant.get("conversation_ids", [])
            dm_access = grant.get("dm_access", True)
            if (not path.is_absolute() or access not in ("read", "read_write")
                    or not isinstance(users, list) or not users
                    or any(not isinstance(user, str) or not user.isascii() or not user.isdecimal() for user in users)
                    or not isinstance(channels, list)
                    or any(not isinstance(cid, str) or not cid.startswith("discord:") for cid in channels)
                    or not isinstance(dm_access, bool)):
                raise ValueError(f"invalid path, access, users, or conversations for folder grant: {alias}")
            grants[alias] = _Grant(path, access, frozenset(users), frozenset(channels), dm_access)
        return grants

    def approve(self, path: Path, access: str, user_id: str, cid: str, is_dm: bool) -> str:
        with self._lock:
            if not is_direct_directory(path) or self.is_private(path):
                raise ValueError("choose an existing local folder with no linked path components")
            path = path.resolve()
            grant = _Grant(path, access, frozenset({user_id}), frozenset() if is_dm else frozenset({cid}), is_dm)
            grants = {**self._approved, **self.grants}
            for alias, existing in grants.items():
                if existing == grant:
                    return alias
            base = re.sub(r"[^a-z0-9_-]+", "-", path.name.lower()).strip("-_")[:26]
            if not base or not base[0].isalpha() or base == "attachment":
                base = "folder-" + base[:19] if base else "folder"
            if len(base) < 2:
                base += "-folder"
            alias, suffix = base, 2
            while alias in grants:
                alias = f"{base}-{suffix}"
                suffix += 1
            updated = {**self._approved, alias: grant}
            payload = {name: {"path": str(item.path), "access": item.access, "discord_user_ids": sorted(item.users),
                              "conversation_ids": sorted(item.conversations), "dm_access": item.dm_access}
                       for name, item in updated.items()}
            self._approved_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._approved_file.with_suffix(".tmp")
            try:
                temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
                os.replace(temporary, self._approved_file)
            finally:
                temporary.unlink(missing_ok=True)
            self._approved = updated
            return alias

    def aliases(self, conversation_id: str, user_id: str | None, is_dm: bool) -> list[str]:
        return sorted(alias for alias, grant in {**self._approved, **self.grants}.items()
                      if user_id in grant.users
                      and ((is_dm and grant.dm_access) or conversation_id in grant.conversations))

    def _grant(self, alias: str) -> _Grant:
        return self.grants[alias] if alias in self.grants else self._approved[alias]

    def folder_context(self, cid: str, user_id: str | None, is_dm: bool) -> list[dict[str, str]]:
        folders = []
        for alias in self.aliases(cid, user_id, is_dm):
            grant = self._grant(alias)
            folders.append({"alias": f"{alias}:", "path": str(grant.path), "access": grant.access})
        return folders

    def _match_folder(self, path: Path, aliases: list[str], *, write: bool) -> tuple[str, Path] | None:
        if not aliases or ".." in path.parts:
            return None
        paths = (path,)
        if os.name == "nt" and any("~" in part for part in path.parts):
            # Windows can supply an 8.3 spelling of an approved directory.
            try:
                direct = self._path(Path(path.anchor), Path(*path.parts[1:]).as_posix(), directory=True)
                paths = (path, direct.resolve())
            except (OSError, ValueError):
                return None
        matches = []
        for alias in aliases:
            grant = self._grant(alias)
            if write and grant.access != "read_write":
                continue
            if not is_direct_directory(grant.path):
                continue
            bases = (grant.path, grant.path.resolve())
            for candidate in paths:
                base = next((base for base in bases if candidate.is_relative_to(base)), None)
                if base is not None:
                    matches.append((alias, candidate.relative_to(base), len(base.parts)))
                    break
        if matches:
            alias, relative, _ = max(matches, key=lambda match: match[2])
            return alias, relative
        return None

    def existing_access(self, path: Path, access: str, cid: str, user_id: str | None, is_dm: bool) -> str | None:
        with self._lock:
            match = self._match_folder(path, self.aliases(cid, user_id, is_dm), write=access == "read_write")
            if match:
                alias, relative = match
                try:
                    folder = self._path(self._grant(alias).path, relative.as_posix(), directory=True)
                    if is_direct_directory(folder) and not self.is_private(folder):
                        return f"{alias}:" + (relative.as_posix() if relative.parts else "")
                except (OSError, ValueError):
                    pass
        return None

    def allows_index(self, folder: Path, conversation_id: str, user_id: str | None, is_dm: bool) -> bool:
        folder = folder.expanduser().absolute()
        if not is_direct_directory(folder):
            return False
        source = folder.resolve()
        return any(is_direct_directory(base) and source == base.resolve()
                   for alias in self.aliases(conversation_id, user_id, is_dm)
                   for base in (self._grant(alias).path,))

    def run(self, conversation_id: str, user_id: str | None, is_dm: bool,
            attachments: tuple[Attachment, ...], operation: str, *args):
        # Tool calls in one model response can run concurrently.
        with self._lock:
            try:
                key = hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()
                root = self.root / key
                aliases = self.aliases(conversation_id, user_id, is_dm)

                def locate(name, *, write=False, directory=False):
                    absolute = Path(name)
                    if absolute.is_absolute():
                        match = self._match_folder(absolute, aliases, write=write)
                        if not match:
                            raise ValueError("path is outside folders authorized for this operation")
                        alias, suffix = match
                        relative = suffix.as_posix()
                    else:
                        alias, colon, relative = name.partition(":")
                        if not colon:
                            return self._path(root, name, directory=directory)
                    if alias not in aliases:
                        raise ValueError("folder alias is unavailable in this conversation")
                    grant = self._grant(alias)
                    base = grant.path
                    if write and grant.access != "read_write":
                        raise ValueError("folder grant is read-only")
                    if not is_direct_directory(base):
                        raise ValueError("granted folder is missing or uses a linked path")
                    candidate = self._path(base, relative or ".", directory=directory)
                    if self.is_private(candidate):
                        raise ValueError("agent data and configuration are unavailable through folder grants")
                    return candidate

                name, *arguments = args
                external = ":" in name or Path(name).is_absolute()
                if operation == "list_files":
                    folder = locate(name, directory=True)
                    listing = self.list_files(folder, granted=external)
                    if name == "." and aliases:
                        listing += "\nAuthorized folders: " + ", ".join(a + ":" for a in aliases)
                    return listing
                if operation in ("find_files", "search_file_contents"):
                    return self.search(locate(name, directory=True), *arguments, granted=external,
                                       contents=operation == "search_file_contents")
                if operation in ("read_file", "copy_file") and name.startswith("attachment:"):
                    index = name.removeprefix("attachment:")
                    if not index.isascii() or not index.isdecimal() or len(index) > 2:
                        raise ValueError("use an attachment reference shown in the prompt")
                    number = int(index)
                    if not 1 <= number <= len(attachments):
                        raise ValueError("attachment is unavailable")
                    item = attachments[number - 1]
                    attachment_text(item)
                    raw = item.data
                    if operation == "read_file":
                        return self.read_file(raw, *arguments)
                    dest = locate(arguments[0], write=True)
                    return self.create(dest, raw)
                if operation == "read_file":
                    return self.read_file(self._read(locate(name)), *arguments)
                if operation == "write_file":
                    return self.create(locate(name, write=True), self._encode(arguments[0]))
                if operation == "edit_file":
                    return self.edit_file(locate(name, write=True), *arguments)
                if operation == "copy_file":
                    return self.create(locate(arguments[0], write=True), self._read(locate(name)))
                if operation == "move_file":
                    source = locate(name, write=True)
                    dest = locate(arguments[0], write=True)
                    return self.move_file(source, dest)
                if operation == "send_file":
                    if external:
                        raise ValueError("copy the file to the conversation workspace before sending it")
                    source = locate(name)
                    return source.name, self._read(source)
                raise ValueError("unknown file operation")
            except (OSError, ValueError) as exc:
                reason = exc.strerror if isinstance(exc, OSError) else str(exc)
                return f"error: {reason or type(exc).__name__}"

    @staticmethod
    def _path(root: Path, name: str, *, directory: bool = False) -> Path:
        parts = [] if directory and name == "." else name.replace("\\", "/").split("/")
        for part in parts:
            if (not part or part.endswith((".", " ")) or _WINDOWS_DEVICE.match(part)
                    or any(c in '<>:"|?*' or ord(c) < 32 for c in part)):
                raise ValueError("use a relative workspace path without parent segments")
        path = root
        for part in (None, *parts):
            if part is not None:
                path = path / part
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if is_linked(info):
                raise ValueError("linked paths are unavailable in this workspace")
        return path

    def list_files(self, folder: Path, *, granted: bool) -> str:
        if not folder.exists():
            return "The workspace is empty."
        with os.scandir(folder) as entries:
            batch = list(islice(entries, 101))
        lines = [entry.name + ("/" if entry.is_dir(follow_symlinks=False) else "")
                 for entry in batch[:100] if self._search_path(folder, Path(entry.path), granted)]
        if len(batch) > 100:
            lines.append("[Showing the first 100 entries.]")
        return "\n".join(sorted(lines)) or "The directory is empty."

    def search(self, folder: Path, query: str, *, contents: bool, granted: bool) -> str:
        query = query.strip().casefold()
        if not query:
            raise ValueError("enter a filename fragment or literal text")
        matches = []
        checked = 0
        for visited, (directory, subdirs, names) in enumerate(os.walk(folder), 1):
            if visited > 500:
                return "\n".join(matches + ["[Search limit reached. Narrow the folder or query.]"])
            subdirs[:] = [name for name in subdirs if not name.startswith(".")
                          and self._search_path(folder, Path(directory, name), granted)]
            for name in names:
                checked += 1
                if checked > 500 or len(matches) >= 25:
                    return "\n".join(matches + ["[Search limit reached. Narrow the folder or query.]"])
                path = Path(directory, name)
                if not self._search_path(folder, path, granted):
                    continue
                relative = path.relative_to(folder).as_posix()
                if not contents:
                    if query in name.casefold():
                        matches.append(relative)
                    continue
                try:
                    lines = self._read(path).decode("utf-8-sig").splitlines()
                except (OSError, ValueError):
                    continue
                for number, line in enumerate(lines, 1):
                    offset = line.casefold().find(query)
                    if offset >= 0:
                        matches.append(f"{relative}:{number}: {line[max(0, offset - 45):offset + 115]}")
                        if len(matches) >= 25:
                            return "\n".join(matches + ["[Search limit reached. Narrow the folder or query.]"])
        return "\n".join(matches) or "No matches."

    def _search_path(self, folder: Path, path: Path, granted: bool) -> bool:
        try:
            self._path(folder, path.relative_to(folder).as_posix())
        except (OSError, ValueError):
            return False
        return not granted or not self.is_private(path)

    def is_private(self, path: Path) -> bool:
        path = path.resolve()
        name = path.name.lower()
        return (path == self._grants_file or path.is_relative_to(self.root)
                or (path.parent == self.root.parent
                    and (name in self._state_files or name.startswith(("notes.broken-", "docs_index.broken-")))))

    @staticmethod
    def _read(path: Path) -> bytes:
        if not path.is_file():
            raise ValueError("select an existing regular file")
        with path.open("rb") as file:
            raw = file.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES or b"\x00" in raw:
            raise ValueError("expected a UTF-8 text file of at most 256 KiB")
        try:
            raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("expected a UTF-8 text file") from None
        return raw

    def read_file(self, raw: bytes, start: int, limit: int) -> str:
        text = raw.decode("utf-8-sig")
        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()
        if not lines:
            return "The file is empty."
        if start > len(lines):
            return f"The file has {len(lines)} lines."
        result = []
        remaining = MAX_READ_CHARS
        for number, line in enumerate(lines[start - 1:start - 1 + limit], start):
            prefix = f"{number}: "
            if remaining <= len(prefix):
                break
            width = remaining - len(prefix) - 1
            result.append(prefix + line.rstrip("\r")[:width])
            remaining -= len(result[-1]) + 1
            if len(line.rstrip("\r")) > width:
                result[-1] += " [line truncated]"
                break
        next_line = start + len(result)
        if next_line <= len(lines):
            result.append(f"[Continue at line {next_line}.]")
        return "\n".join(result)

    @staticmethod
    def _encode(text: str, *, bom: bool = False) -> bytes:
        data = text.encode("utf-8-sig" if bom else "utf-8")
        if len(data) > MAX_FILE_BYTES or b"\x00" in data:
            raise ValueError("expected UTF-8 text of at most 256 KiB")
        return data

    @staticmethod
    def create(dest: Path, data: bytes) -> str:
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            with dest.open("xb") as file:
                try:
                    file.write(data)
                    file.flush()
                except OSError:
                    file.close()
                    dest.unlink()
                    raise
        except FileExistsError:
            return "error: file already exists. Use edit_file to change it."
        return f"Created {dest.name} ({len(data)} bytes)."

    def move_file(self, source: Path, dest: Path) -> str:
        raw = self._read(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                source.rename(dest)
                return f"Moved to {dest.name}."
            os.link(source, dest)
        except OSError as exc:
            if exc.errno != errno.EXDEV and getattr(exc, "winerror", None) != 17:
                raise
            result = self.create(dest, raw)
            if result.startswith("error:"):
                return result
        try:
            source.unlink()
        except OSError:
            dest.unlink()
            raise
        return f"Moved to {dest.name}."

    def edit_file(self, dest: Path, old: str, new: str) -> str:
        raw = self._read(dest)
        text = raw.decode("utf-8-sig")
        start = text.find(old)
        if "\r\n" in text:
            if start < 0:
                old = old.replace("\r\n", "\n").replace("\n", "\r\n")
                start = text.find(old)
            new = new.replace("\r\n", "\n").replace("\n", "\r\n")
        if not old or start < 0 or text.find(old, start + 1) >= 0:
            return "error: old text must match exactly once. Read the file and include more context."
        data = self._encode(text[:start] + new + text[start + len(old):], bom=raw.startswith(b"\xef\xbb\xbf"))
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as file:
            temp = Path(file.name)
        try:
            temp.write_bytes(data)
            temp.chmod(stat.S_IMODE(dest.stat().st_mode))
            os.replace(temp, dest)
        finally:
            temp.unlink(missing_ok=True)
        return f"Edited {dest.name} at line {text.count(chr(10), 0, start) + 1}."

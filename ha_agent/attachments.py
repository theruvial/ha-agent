"""Turn Discord uploads into bounded, one-turn model context."""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


MAX_ATTACHMENTS = 4
MAX_ATTACHMENT_BYTES = 256 * 1024
MAX_ATTACHMENT_CHARS = 3000


@dataclass(frozen=True)
class Attachment:
    filename: str
    data: bytes = b""
    error: str = ""


class DiscordAttachment(Protocol):
    filename: str
    size: int
    content_type: str | None

    async def read(self) -> bytes: ...


def attachment_text(attachment: Attachment) -> str:
    if attachment.error:
        raise ValueError(attachment.error)
    if len(attachment.data) > MAX_ATTACHMENT_BYTES:
        raise ValueError("file exceeds 256 KiB")
    try:
        text = attachment.data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError("expected a UTF-8 text file") from None
    if any(ord(char) < 32 and char not in "\t\r\n" for char in text):
        raise ValueError("expected a UTF-8 text file")
    return text


async def read_discord_attachments(uploads: Sequence[DiscordAttachment]) -> list[Attachment]:
    """Call after the cog has accepted the message and before it calls chat."""
    result = []
    for upload in uploads[:MAX_ATTACHMENTS]:
        if upload.size > MAX_ATTACHMENT_BYTES:
            result.append(Attachment(upload.filename, error="file exceeds 256 KiB"))
        elif (upload.content_type or "").startswith(("image/", "audio/", "video/")):
            result.append(Attachment(upload.filename, error="this upload requires media support"))
        else:
            try:
                data = await upload.read()
            except Exception:
                result.append(Attachment(upload.filename, error="download failed"))
            else:
                result.append(Attachment(upload.filename, data))
    if len(uploads) > MAX_ATTACHMENTS:
        result.append(Attachment("Additional uploads", error="only the first 4 uploads were read"))
    return result


def attachment_context(attachments: Sequence[Attachment]) -> tuple[str, list[str]]:
    entries = []
    errors = []
    for i, attachment in enumerate(attachments[:MAX_ATTACHMENTS], 1):
        name = " ".join(attachment.filename.split())[:200] or "upload"
        entry = {"filename": name}
        try:
            content = attachment_text(attachment)
        except ValueError as exc:
            entry["error"] = str(exc)[:200]
            errors.append(f"{name}: {entry['error']}")
        else:
            entry["reference"] = f"attachment:{i}"
            entry["text"] = content[:MAX_ATTACHMENT_CHARS]
            if len(content) > MAX_ATTACHMENT_CHARS:
                entry["truncated"] = True
        entries.append(entry)
    if len(attachments) > MAX_ATTACHMENTS:
        entries.append({"error": "additional uploads omitted (limit: 4)"})
        errors.append("Additional uploads omitted (limit: 4).")
    return "Uploaded file data (JSON):\n" + json.dumps(entries, ensure_ascii=False), errors

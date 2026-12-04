"""/uploads: video upload (streamed to disk, size-limited, probed) and Range-capable playback."""

from __future__ import annotations

import re
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import anyio
import cv2
from fastapi import APIRouter, Header, Query, Request, UploadFile
from fastapi.responses import StreamingResponse

from backend.api.deps import DbDep, MonitorDep, StateDep, user_from_token
from backend.api.errors import APIError, not_found, unauthorized
from backend.api.schemas import UploadOut
from backend.db.models import Upload

router = APIRouter(prefix="/uploads", tags=["uploads"])
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
_RANGE = re.compile(r"^bytes=(\d*)-(\d*)$")


@dataclass(frozen=True)
class UploadLimits:
    chunk_bytes: int = 1024 * 1024
    stream_chunk_bytes: int = 256 * 1024


@dataclass(frozen=True)
class VideoInfo:
    duration_s: float
    fps: float
    width: int
    height: int


def probe_video(path: Path) -> VideoInfo | None:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, _ = cap.read()
        if not cap.isOpened() or not ok or fps <= 0 or width <= 0 or height <= 0:
            return None
        return VideoInfo(round(frames / fps, 3) if frames > 0 else 0.0, round(fps, 3), width, height)
    finally:
        cap.release()


@router.post("", response_model=UploadOut, status_code=201)
async def upload(
    request: Request, file: UploadFile, user: MonitorDep, state: StateDep, db: DbDep
) -> UploadOut:
    filename = Path(file.filename or "video").name
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS or not (file.content_type or "video/").startswith("video/"):
        raise APIError(
            415, "unsupported_media_type", f"Upload a video file ({', '.join(sorted(ALLOWED_EXTENSIONS))})"
        )
    limit = state.settings.max_upload_mb * 1024 * 1024
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > limit + 1024 * 1024:
        raise APIError(413, "payload_too_large", f"Maximum upload size is {state.settings.max_upload_mb} MB")
    upload_id = uuid.uuid4()
    state.settings.upload_dir.mkdir(parents=True, exist_ok=True)
    path = state.settings.upload_dir / f"{upload_id}{ext}"
    size = 0
    try:
        async with await anyio.open_file(path, "wb") as out:
            while chunk := await file.read(UploadLimits.chunk_bytes):
                size += len(chunk)
                if size > limit:
                    raise APIError(
                        413, "payload_too_large", f"Maximum upload size is {state.settings.max_upload_mb} MB"
                    )
                await out.write(chunk)
        info = await anyio.to_thread.run_sync(probe_video, path)
        if info is None:
            raise APIError(415, "unsupported_media_type", "File is not a readable video")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    row = Upload(
        id=upload_id,
        user_id=user.id,
        filename=filename,
        stored_path=str(path),
        size_bytes=size,
        duration_s=info.duration_s,
        fps=info.fps,
        width=info.width,
        height=info.height,
    )
    db.add(row)
    await db.commit()
    return UploadOut(
        upload_id=upload_id,
        filename=filename,
        size_bytes=size,
        duration_s=info.duration_s,
        fps=info.fps,
        width=info.width,
        height=info.height,
    )


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Inclusive byte range, or None for the whole file. Raises 416 when unsatisfiable."""
    if not header:
        return None
    match = _RANGE.match(header.strip())
    if match is None or (not match.group(1) and not match.group(2)):
        raise APIError(
            416, "range_not_satisfiable", "Invalid Range header", {"Content-Range": f"bytes */{size}"}
        )
    if match.group(1):
        start = int(match.group(1))
        end = min(int(match.group(2)), size - 1) if match.group(2) else size - 1
    else:
        start, end = max(0, size - int(match.group(2))), size - 1
    if start > end or start >= size:
        raise APIError(
            416, "range_not_satisfiable", "Range outside file", {"Content-Range": f"bytes */{size}"}
        )
    return start, end


async def _file_chunks(path: Path, start: int, end: int) -> AsyncIterator[bytes]:
    remaining = end - start + 1
    async with await anyio.open_file(path, "rb") as handle:
        await handle.seek(start)
        while remaining > 0:
            chunk = await handle.read(min(UploadLimits.stream_chunk_bytes, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


@router.get("/{upload_id}/video")
async def video(
    upload_id: uuid.UUID,
    state: StateDep,
    db: DbDep,
    token: Annotated[str | None, Query()] = None,
    range_header: Annotated[str | None, Header(alias="range")] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> StreamingResponse:
    bearer = authorization.removeprefix("Bearer ").strip() if authorization else None
    if await user_from_token(state, db, token or bearer) is None:
        raise unauthorized("Invalid or expired token")
    row = await db.get(Upload, upload_id)
    path = Path(row.stored_path) if row is not None else None
    if row is None or path is None or not path.is_file():
        raise not_found("Upload")
    size = path.stat().st_size
    byte_range = parse_range(range_header, size)
    start, end = byte_range if byte_range is not None else (0, size - 1)
    media = {
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".mov": "video/quicktime",
        ".avi": "video/x-msvideo",
    }
    headers = {"Accept-Ranges": "bytes", "Content-Length": str(end - start + 1)}
    if byte_range is not None:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return StreamingResponse(
        _file_chunks(path, start, end),
        status_code=206 if byte_range is not None else 200,
        media_type=media.get(path.suffix.lower(), "video/mp4"),
        headers=headers,
    )

"""Project files (*.acsproj, JSON).

A project stores a *reference* to the source video (never a copy, never a
modification), a fingerprint to detect that the source changed, the current
position, keyframes and per-project settings. Later stages add mask caches
under the project's work directory.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from config.settings import APP_VERSION, TEMP_DIR
from core.video_loader import VideoInfo

log = logging.getLogger(__name__)

PROJECT_EXT = ".acsproj"
FORMAT_VERSION = 1
_CHUNK = 4 * 1024 * 1024


class ProjectError(RuntimeError):
    pass


def file_fingerprint(path: str | Path) -> dict:
    """Size + mtime + SHA-256 of the first and last 4 MB (fast on huge files)."""
    p = Path(path)
    st = p.stat()
    h = hashlib.sha256()
    with p.open("rb") as fh:  # read-only
        h.update(fh.read(_CHUNK))
        if st.st_size > 2 * _CHUNK:
            fh.seek(-_CHUNK, os.SEEK_END)
            h.update(fh.read(_CHUNK))
    return {"size": st.st_size, "mtime": int(st.st_mtime), "partial_sha256": h.hexdigest()}


@dataclass
class Project:
    source_path: str
    source_fingerprint: dict
    video_info: dict
    current_frame: int = 0
    keyframes: list[int] = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    # character selection clicks: {"frame index": [[x, y], ...]} in source pixels
    selections: dict = field(default_factory=dict)
    # video editor timeline (core.edit_timeline.Timeline.to_dict()), empty if not used
    edit: dict = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    modified: float = field(default_factory=time.time)
    format_version: int = FORMAT_VERSION
    app_version: str = APP_VERSION

    @property
    def id(self) -> str:
        return self.source_fingerprint.get("partial_sha256", "")[:16] or "unknown"

    @property
    def info(self) -> VideoInfo:
        return VideoInfo.from_dict(self.video_info)

    def work_dir(self) -> Path:
        """Per-project folder for intermediate results (masks, resume state)."""
        d = TEMP_DIR / self.id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def selection_points(self) -> dict[int, list[tuple[float, float]]]:
        return {int(k): [(float(x), float(y)) for x, y in v] for k, v in self.selections.items() if v}

    def add_selection_point(self, idx: int, x: float, y: float) -> None:
        self.selections.setdefault(str(idx), []).append([float(x), float(y)])

    def remove_selection_point(self, idx: int, x: float, y: float, radius: float) -> bool:
        pts = self.selections.get(str(idx), [])
        if not pts:
            return False
        d = [((px - x) ** 2 + (py - y) ** 2, i) for i, (px, py) in enumerate(pts)]
        dist, i = min(d)
        if dist > radius * radius:
            return False
        pts.pop(i)
        if not pts:
            self.selections.pop(str(idx), None)
        return True

    def toggle_keyframe(self, idx: int) -> bool:
        """Returns True if the frame is now a keyframe."""
        if idx in self.keyframes:
            self.keyframes.remove(idx)
            return False
        self.keyframes.append(idx)
        self.keyframes.sort()
        return True

    def source_changed(self) -> bool:
        p = Path(self.source_path)
        if not p.is_file():
            return True
        try:
            return file_fingerprint(p) != self.source_fingerprint
        except OSError:
            return True


def new_project(info: VideoInfo) -> Project:
    return Project(
        source_path=info.path,
        source_fingerprint=file_fingerprint(info.path),
        video_info=info.to_dict(),
    )


def save_project(project: Project, path: str | Path) -> Path:
    p = Path(path)
    if p.suffix.lower() != PROJECT_EXT:
        p = p.with_suffix(PROJECT_EXT)
    if p.resolve() == Path(project.source_path).resolve():
        raise ProjectError("Нельзя сохранять проект поверх исходного видео")
    project.modified = time.time()
    data = asdict(project)
    tmp = p.with_name(p.name + ".tmp")
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)  # atomic: a crash never leaves a half-written project
    except OSError as exc:
        raise ProjectError(f"Не удалось сохранить проект: {exc}") from exc
    log.info("Проект сохранён: %s", p)
    return p


def load_project(path: str | Path) -> Project:
    p = Path(path)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectError(f"Не удалось прочитать проект: {exc}") from exc
    if not isinstance(data, dict) or data.get("format_version", 0) > FORMAT_VERSION:
        raise ProjectError("Проект создан более новой версией программы или повреждён")
    try:
        known = Project.__dataclass_fields__
        proj = Project(**{k: v for k, v in data.items() if k in known})
        VideoInfo.from_dict(proj.video_info)
    except (TypeError, KeyError) as exc:
        raise ProjectError(f"Файл проекта повреждён: {exc}") from exc
    proj.keyframes = sorted({int(k) for k in proj.keyframes})
    if not isinstance(proj.selections, dict):
        proj.selections = {}
    if not isinstance(proj.edit, dict):
        proj.edit = {}
    return proj

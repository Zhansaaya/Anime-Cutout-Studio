"""Model registry, download and SHA-256 verification.

Rules:
* A model is downloaded only from the URL in models/registry.json (https only).
* Bytes are hashed while downloading; a file whose SHA-256 differs from the
  registry is discarded and never loaded.
* Files placed into models/ manually are verified the same way.
* A successful verification is cached (size + mtime) so the 176 MB file is
  not re-hashed on every start.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

from config.settings import APP_NAME, APP_VERSION, MODELS_DIR

log = logging.getLogger(__name__)

ProgressCb = Callable[[int, int], None]   # done_bytes, total_bytes (0 = unknown)
StopCb = Callable[[], bool]

_VERIFIED_CACHE = ".verified.json"
_CHUNK = 1024 * 1024


class ModelError(RuntimeError):
    pass


class DownloadCancelled(ModelError):
    pass


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    file: str
    source_url: str
    sha256: str | None
    size_mb: float
    license: str
    runtime: str
    stage: int
    role: str = ""

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.file


def load_registry(models_dir: Path = MODELS_DIR) -> list[ModelSpec]:
    try:
        data = json.loads((models_dir / "registry.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelError(f"Не удалось прочитать реестр моделей: {exc}") from exc
    specs = []
    for m in data.get("models", []):
        try:
            specs.append(ModelSpec(
                id=m["id"], name=m["name"], file=m["file"], source_url=m["source_url"],
                sha256=(m.get("sha256") or None), size_mb=float(m.get("size_mb", 0)),
                license=m.get("license", "?"), runtime=m.get("runtime", ""),
                stage=int(m.get("stage", 0)), role=m.get("role", ""),
            ))
        except (KeyError, TypeError, ValueError) as exc:
            log.error("Некорректная запись в реестре моделей: %s (%s)", m, exc)
    return specs


def get_spec(model_id: str) -> ModelSpec:
    for s in load_registry():
        if s.id == model_id:
            return s
    raise ModelError(f"Модель {model_id} отсутствует в models/registry.json")


# --- hashing / verification ---------------------------------------------------
def sha256_file(path: Path, progress: ProgressCb | None = None, should_stop: StopCb | None = None) -> str:
    h = hashlib.sha256()
    total = path.stat().st_size
    done = 0
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
            done += len(chunk)
            if progress:
                progress(done, total)
            if should_stop and should_stop():
                raise DownloadCancelled("Проверка прервана")
    return h.hexdigest()


def _cache_path(path: Path) -> Path:
    return path.parent / _VERIFIED_CACHE


def _read_cache(path: Path) -> dict:
    try:
        return json.loads(_cache_path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _write_cache(path: Path, sha: str) -> None:
    cache = _read_cache(path)
    st = path.stat()
    cache[path.name] = {"size": st.st_size, "mtime": int(st.st_mtime), "sha256": sha}
    try:
        _cache_path(path).write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except OSError as exc:
        log.warning("Не удалось записать кэш проверки моделей: %s", exc)


def is_installed(spec: ModelSpec) -> bool:
    return spec.path.is_file()


def verify_model(spec: ModelSpec, path: Path | None = None, progress: ProgressCb | None = None,
                 should_stop: StopCb | None = None) -> Path:
    """Return the path if the file matches the registry SHA-256, else raise ModelError."""
    path = path or spec.path
    if not path.is_file():
        raise ModelError(f"Файл модели не найден: {path}")
    if not spec.sha256:
        raise ModelError(f"Для {spec.name} в реестре нет SHA-256 — загрузка запрещена")
    st = path.stat()
    cached = _read_cache(path).get(path.name)
    if cached and cached.get("size") == st.st_size and cached.get("mtime") == int(st.st_mtime) \
            and cached.get("sha256") == spec.sha256:
        return path
    log.info("Проверка SHA-256: %s", path)
    actual = sha256_file(path, progress, should_stop)
    if actual != spec.sha256:
        raise ModelError(
            f"Файл {path.name} не совпадает с официальным (SHA-256).\n"
            f"Ожидалось: {spec.sha256}\nПолучено:   {actual}\n"
            "Удалите файл из папки models и скачайте модель заново.")
    _write_cache(path, actual)
    return path


# --- download -----------------------------------------------------------------
def user_agent() -> str:
    """HTTP headers must be latin-1: keep only the ASCII part of the version ("0.2.0 (Этап 2)" -> "0.2.0")."""
    version = APP_VERSION.split()[0].encode("ascii", "ignore").decode() or "0"
    return f"{APP_NAME}/{version}"


def _check_source(url: str) -> None:
    if urlparse(url).scheme != "https":
        raise ModelError(f"Разрешены только https-источники: {url}")


def download_model(spec: ModelSpec, progress: ProgressCb | None = None, should_stop: StopCb | None = None,
                   timeout: float = 60.0, _check: Callable[[str], None] = _check_source) -> Path:
    """Download into models/<file>.part, verify SHA-256 on the fly, then rename."""
    _check(spec.source_url)
    if not spec.sha256:
        raise ModelError(f"Для {spec.name} нет SHA-256 в реестре — скачивание запрещено")
    spec.path.parent.mkdir(parents=True, exist_ok=True)
    part = spec.path.with_name(spec.path.name + ".part")
    req = urllib.request.Request(spec.source_url, headers={"User-Agent": user_agent()})
    h = hashlib.sha256()
    done = 0
    t0 = time.monotonic()
    log.info("Скачивание %s из %s", spec.name, spec.source_url)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            while True:
                if should_stop and should_stop():
                    raise DownloadCancelled("Скачивание отменено")
                chunk = resp.read(_CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                h.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)
    except DownloadCancelled:
        _safe_unlink(part)
        raise
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        _safe_unlink(part)
        raise ModelError(f"Не удалось скачать модель: {exc}\nПроверьте интернет или скачайте файл вручную:\n"
                         f"{spec.source_url}\nи положите его в папку models.") from exc
    actual = h.hexdigest()
    if actual != spec.sha256:
        _safe_unlink(part)
        raise ModelError(f"Скачанный файл не прошёл проверку SHA-256 и удалён.\n"
                         f"Ожидалось: {spec.sha256}\nПолучено:   {actual}")
    os.replace(part, spec.path)
    _write_cache(spec.path, actual)
    log.info("Модель скачана и проверена: %s (%.1f МБ за %.0f с)", spec.path, done / 1024**2,
             time.monotonic() - t0)
    return spec.path


def _safe_unlink(p: Path) -> None:
    try:
        p.unlink(missing_ok=True)
    except OSError:
        pass

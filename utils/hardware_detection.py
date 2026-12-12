"""Detect CPU / RAM / NVIDIA GPU and what inference backends can actually use.

Nothing here is assumed: CUDA counts as usable only if ONNX Runtime reports
CUDAExecutionProvider (or torch.cuda.is_available() is True).
"""
from __future__ import annotations

import ctypes
import logging
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field

log = logging.getLogger(__name__)
_CREATE_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class GpuInfo:
    name: str
    memory_total_mb: int
    driver: str


@dataclass
class HardwareInfo:
    os: str
    python: str
    cpu_name: str
    cpu_threads: int
    ram_total_gb: float | None
    ram_available_gb: float | None
    nvidia_gpus: list[GpuInfo] = field(default_factory=list)
    onnx_version: str | None = None
    onnx_providers: list[str] = field(default_factory=list)
    torch_version: str | None = None
    torch_cuda: bool = False

    @property
    def onnx_cuda(self) -> bool:
        return "CUDAExecutionProvider" in self.onnx_providers

    @property
    def onnx_dml(self) -> bool:
        return "DmlExecutionProvider" in self.onnx_providers

    @property
    def cuda_usable(self) -> bool:
        return self.onnx_cuda or self.torch_cuda

    @property
    def gpu_usable(self) -> bool:
        """GPU inference for ONNX models: CUDA or DirectML."""
        return self.onnx_cuda or self.onnx_dml

    @property
    def gpu_backend(self) -> str | None:
        if self.onnx_cuda:
            return "CUDA"
        if self.onnx_dml:
            return "DirectML"
        return None

    def summary_lines(self) -> list[str]:
        lines = [
            f"ОС: {self.os}",
            f"Python: {self.python}",
            f"CPU: {self.cpu_name} ({self.cpu_threads} потоков)",
        ]
        if self.ram_total_gb is not None:
            lines.append(f"RAM: {self.ram_total_gb:.1f} ГБ (свободно {self.ram_available_gb or 0:.1f} ГБ)")
        if self.nvidia_gpus:
            for g in self.nvidia_gpus:
                lines.append(f"GPU: {g.name}, {g.memory_total_mb} МБ, драйвер {g.driver}")
        else:
            lines.append("GPU NVIDIA: не обнаружен")
        lines.append(
            f"ONNX Runtime: {self.onnx_version or 'не установлен'}"
            + (f" — провайдеры: {', '.join(self.onnx_providers)}" if self.onnx_providers else "")
        )
        lines.append(
            f"PyTorch: {self.torch_version or 'не установлен'}"
            + (" (CUDA доступна)" if self.torch_cuda else "")
        )
        if self.gpu_usable:
            lines.append(f"Ускорение GPU: доступно ({self.gpu_backend})")
        elif self.nvidia_gpus:
            lines.append("Ускорение GPU: недоступно — запустите install_gpu.bat (DirectML)")
        else:
            lines.append("Ускорение GPU: недоступно — будет использован CPU")
        return lines


def _cpu_name() -> str:
    if sys.platform.startswith("win"):
        try:
            import winreg  # type: ignore[import-not-found]
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    elif sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "неизвестно"


def ram_gb() -> tuple[float | None, float | None]:
    try:
        import psutil  # optional
        vm = psutil.virtual_memory()
        return vm.total / 1024**3, vm.available / 1024**3
    except ImportError:
        pass
    if sys.platform.startswith("win"):
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
            return st.ullTotalPhys / 1024**3, st.ullAvailPhys / 1024**3
        return None, None
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                k, v = line.split(":", 1)
                info[k] = int(v.strip().split()[0])  # kB
        return info["MemTotal"] / 1024**2, info.get("MemAvailable", 0) / 1024**2
    except (OSError, KeyError, ValueError):
        return None, None


def _nvidia_gpus() -> list[GpuInfo]:
    exe = shutil.which("nvidia-smi")
    if not exe and sys.platform.startswith("win"):
        cand = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe")
        exe = cand if os.path.isfile(cand) else None
    if not exe:
        return []
    try:
        res = subprocess.run(
            [exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            capture_output=True, timeout=10, check=False, creationflags=_CREATE_FLAGS,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.info("nvidia-smi недоступен: %s", exc)
        return []
    gpus = []
    for line in res.stdout.decode("utf-8", "replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                gpus.append(GpuInfo(parts[0], int(float(parts[1])), parts[2]))
            except ValueError:
                continue
    return gpus


def detect_hardware(check_torch: bool = True) -> HardwareInfo:
    total, avail = ram_gb()
    hw = HardwareInfo(
        os=f"{platform.system()} {platform.release()} ({platform.version()})",
        python=sys.version.split()[0],
        cpu_name=_cpu_name(),
        cpu_threads=os.cpu_count() or 1,
        ram_total_gb=total,
        ram_available_gb=avail,
        nvidia_gpus=_nvidia_gpus(),
    )
    try:
        import onnxruntime as ort
        hw.onnx_version = ort.__version__
        hw.onnx_providers = list(ort.get_available_providers())
    except Exception as exc:  # broken install must not crash the app
        log.info("ONNX Runtime недоступен: %s", exc)
    if check_torch:
        try:
            import torch
            hw.torch_version = torch.__version__
            hw.torch_cuda = bool(torch.cuda.is_available())
        except Exception as exc:
            log.info("PyTorch недоступен: %s", exc)
    for line in hw.summary_lines():
        log.info(line)
    return hw


def resolve_device(preference: str, hw: HardwareInfo) -> tuple[str, str]:
    """Map the user's choice (auto / cuda = any GPU / cpu) to what ONNX models will use."""
    if preference == "cpu":
        return "cpu", "выбран CPU"
    if hw.gpu_usable:
        return "gpu", f"видеокарта через {hw.gpu_backend}"
    if hw.nvidia_gpus:
        why = "видеокарта есть, но GPU-версия ONNX Runtime не установлена (install_gpu.bat)"
    else:
        why = "видеокарта для ускорения не найдена"
    return "cpu", f"{why} — используется CPU"

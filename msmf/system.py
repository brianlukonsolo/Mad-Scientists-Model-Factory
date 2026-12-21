"""GPU and environment information. Uses NVML so the API process never has to import torch."""

from __future__ import annotations

import platform
import sys
from importlib import metadata

_nvml_ready: bool | None = None


def _nvml():
    global _nvml_ready
    try:
        import pynvml

        if _nvml_ready is None:
            pynvml.nvmlInit()
            _nvml_ready = True
        return pynvml if _nvml_ready else None
    except Exception:
        _nvml_ready = False
        return None


def gpu_info(index: int = 0) -> dict | None:
    nv = _nvml()
    if nv is None:
        return None
    try:
        if nv.nvmlDeviceGetCount() <= index:
            return None
        h = nv.nvmlDeviceGetHandleByIndex(index)
        name = nv.nvmlDeviceGetName(h)
        name = name.decode() if isinstance(name, bytes) else name
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        util = nv.nvmlDeviceGetUtilizationRates(h)
        info = {"name": name.replace("NVIDIA GeForce ", ""), "full_name": name, "util": int(util.gpu),
                "mem_used_gb": round(mem.used / 1e9, 2), "mem_total_gb": round(mem.total / 1e9, 2)}
        try:
            info["temp_c"] = int(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
            info["power_w"] = round(nv.nvmlDeviceGetPowerUsage(h) / 1000)
            info["power_limit_w"] = round(nv.nvmlDeviceGetEnforcedPowerLimit(h) / 1000)
        except Exception:
            pass
        return info
    except Exception:
        return None


def versions() -> dict:
    def v(pkg: str) -> str | None:
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    return {"python": sys.version.split()[0], "torch": v("torch"), "scikit-learn": v("scikit-learn"),
            "platform": platform.platform(terse=True)}

"""Registra el hardware y el software usados en los experimentos -> hardware.json."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import psutil
from mpi4py import MPI

SALIDA = Path(__file__).resolve().parent / "hardware.json"
BYTES_POR_GB = 1024 ** 3
PRIMER_BUILD_WINDOWS_11 = 22000


def sistema_operativo() -> str:
    """platform.release() dice "10" también en Windows 11: se corrige por el build."""
    nombre, version = platform.system(), platform.release()
    if nombre == "Windows":
        build = int(platform.version().split(".")[-1])
        version = "11" if build >= PRIMER_BUILD_WINDOWS_11 else version
    return f"{nombre} {version} ({platform.version()})"


def nombre_cpu() -> str:
    """Nombre comercial de la CPU según el sistema operativo."""
    try:
        if platform.system() == "Windows":
            cmd = ["powershell", "-NoProfile", "-Command",
                   "(Get-CimInstance Win32_Processor).Name"]
            return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
        if platform.system() == "Linux":
            for linea in Path("/proc/cpuinfo").read_text().splitlines():
                if linea.startswith("model name"):
                    return linea.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def main() -> None:
    info = {
        "cpu": nombre_cpu(),
        "nucleos_fisicos": psutil.cpu_count(logical=False),
        "nucleos_logicos": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / BYTES_POR_GB, 1),
        "sistema_operativo": sistema_operativo(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "mpi": MPI.Get_library_version().strip(),
        "mpi_estandar": "%d.%d" % MPI.Get_version(),
    }
    SALIDA.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

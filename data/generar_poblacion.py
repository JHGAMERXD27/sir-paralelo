"""Genera los datos sintéticos públicos y reproducibles.

Por cada tamaño crea:
  - estado_inicial_<n>.npy : int8 n x n, todo S (0) con focos I (1) al azar;
  - susceptibilidad_<n>.npy: float32 n x n, uniforme en [sus_min, sus_max),
    multiplica a beta en cada celda.
Para los tamaños pequeños (<= --max-csv) también se escriben en .csv.
La semilla (semilla_datos del config) fija el resultado: cualquiera puede
regenerar exactamente las mismas matrices.

Uso:
    python data/generar_poblacion.py --tamanos 20 50 500 1000
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comun import io as cio  # noqa: E402
from comun.modelo import CONFIG_POR_DEFECTO, leer_config, parametros_desde_config  # noqa: E402

MAX_CSV_POR_DEFECTO = 50
TAMANOS_POR_DEFECTO = (20, 50, 500, 1000)


def generar(n: int, config: Path, max_csv: int) -> None:
    p = dataclasses.replace(parametros_desde_config(leer_config(config)), n=n)
    estado = cio.generar_estado_inicial(p)
    sus = cio.generar_susceptibilidad(p)
    cio.DIR_DATOS.mkdir(exist_ok=True)
    np.save(cio.ruta_estado(n), estado)
    np.save(cio.ruta_sus(n), sus)
    if n <= max_csv:
        np.savetxt(cio.ruta_estado(n).with_suffix(".csv"), estado, fmt="%d", delimiter=",")
        np.savetxt(cio.ruta_sus(n).with_suffix(".csv"), sus, fmt="%.6f", delimiter=",")
    print(f"n={n}: {int((estado == 1).sum())} focos, "
          f"susceptibilidad media {sus.mean():.4f} -> {cio.ruta_estado(n).name}, "
          f"{cio.ruta_sus(n).name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tamanos", type=int, nargs="+", default=list(TAMANOS_POR_DEFECTO))
    parser.add_argument("--config", type=Path, default=CONFIG_POR_DEFECTO)
    parser.add_argument("--max-csv", type=int, default=MAX_CSV_POR_DEFECTO)
    args = parser.parse_args()
    for n in args.tamanos:
        generar(n, args.config, args.max_csv)


if __name__ == "__main__":
    main()

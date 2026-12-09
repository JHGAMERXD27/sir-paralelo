"""SIR estocástico en retícula, versión secuencial (referencia).

Uso:
    python secuencial/sir_seq.py --estado-inicial data/estado_inicial_1000.npy \
        --susceptibilidad data/susceptibilidad_1000.npy --salida resultados/seq
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comun import io as cio  # noqa: E402
from comun.modelo import (N_VECTOR, TIPO_ESTADO, Parametros,  # noqa: E402
                          actualizar_region, agregar_argumentos_modelo, avanzar_vector,
                          claves_celdas, parametros_desde_args, prob_no_contagio,
                          vector_inicial)

HALO = 1
COLUMNAS_TIEMPOS = ("repeticion", "t_total")


@dataclass
class Resultado:
    """Salida de una corrida."""
    estado_final: np.ndarray
    serie: np.ndarray                      # (dias+1) x N_VECTOR
    dias_frames: list[int] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)
    segundos: float = 0.0


def simular(p: Parametros, estado0: np.ndarray, sus: np.ndarray,
            frame_cada: int = 0) -> Resultado:
    """Corre p.dias días sobre la grilla completa.

    El halo de la grilla completa queda en S (0) para siempre: frontera fija,
    nadie se contagia desde fuera.
    """
    n = p.n
    actual = np.zeros((n + 2 * HALO, n + 2 * HALO), dtype=TIPO_ESTADO)
    siguiente = np.zeros_like(actual)
    actual[HALO:-HALO, HALO:-HALO] = estado0
    q = prob_no_contagio(p.beta, np.asarray(sus))
    claves = claves_celdas(np.arange(n), np.arange(n), n)

    serie = np.zeros((p.dias + 1, N_VECTOR), dtype=np.int64)
    serie[0] = vector_inicial(np.asarray(estado0))
    res = Resultado(estado_final=actual, serie=serie)
    if frame_cada:
        res.dias_frames.append(0)
        res.frames.append(actual[HALO:-HALO, HALO:-HALO].copy())

    t0 = time.perf_counter()
    for dia in range(1, p.dias + 1):
        conteos = actualizar_region(actual, siguiente, q, claves, p, dia, 0, n, 0, n)
        serie[dia] = avanzar_vector(serie[dia - 1], conteos)
        actual, siguiente = siguiente, actual          # doble buffer
        if frame_cada and dia % frame_cada == 0:
            res.dias_frames.append(dia)
            res.frames.append(actual[HALO:-HALO, HALO:-HALO].copy())
    res.segundos = time.perf_counter() - t0
    res.estado_final = actual[HALO:-HALO, HALO:-HALO].copy()
    return res


def anotar_tiempo(ruta: Path, repeticion: int, segundos: float) -> None:
    """Agrega una fila al CSV de tiempos de la versión secuencial."""
    nuevo = not ruta.exists()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(COLUMNAS_TIEMPOS)
        w.writerow([repeticion, f"{segundos:.6f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_modelo(parser)
    parser.add_argument("--salida", type=Path, default=Path("resultados/seq"),
                        help="carpeta de salida")
    parser.add_argument("--frame-cada", type=int, default=0,
                        help="guardar un snapshot cada N días (0 = no)")
    parser.add_argument("--tiempos", type=Path,
                        help="CSV donde anotar el tiempo del bucle (sin E/S)")
    parser.add_argument("--repeticion", type=int, default=1)
    parser.add_argument("--solo-tiempos", action="store_true",
                        help="no escribir grilla final ni CSV (para el scaling)")
    args = parser.parse_args()
    p = parametros_desde_args(args)

    estado0, sus = cio.cargar_datos(p, args.estado_inicial, args.susceptibilidad)
    res = simular(p, estado0, sus, args.frame_cada)
    if args.tiempos:
        anotar_tiempo(args.tiempos, args.repeticion, res.segundos)
    if args.solo_tiempos:
        print(json.dumps({"segundos": res.segundos}))
        return

    args.salida.mkdir(parents=True, exist_ok=True)
    np.save(args.salida / "estado_final.npy", res.estado_final)
    resumen = cio.escribir_estadisticas(args.salida / "estadisticas_diarias.csv", res.serie, p)
    resumen["segundos"] = res.segundos
    if args.frame_cada:
        cio.guardar_frames(args.salida / "frames.npz", res.dias_frames, res.frames)
    with open(args.salida / "resumen.json", "w", encoding="utf-8") as f:
        json.dump({"parametros": p.como_dict(), **resumen}, f, indent=2)
    print(json.dumps(resumen, indent=2))


if __name__ == "__main__":
    main()

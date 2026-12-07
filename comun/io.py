"""Entrada/salida: datos sintéticos, CSV de estadísticas y frames."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from comun.modelo import (COLUMNAS_VECTOR, INFECTADO, SUSCEPTIBLE, TIPO_ESTADO,
                          V_ACUM, V_FALL, V_I, V_NINF, V_REC, Parametros, r0_empirico, r_efectivo)

DIR_DATOS = Path(__file__).resolve().parents[1] / "data"
TIPO_SUS = np.float32
DECIMALES_CSV = 6


# ------------------------------------------------------------ datos sintéticos
def generar_estado_inicial(p: Parametros) -> np.ndarray:
    """Grilla n x n toda susceptible con focos infectados al azar (semilla fija)."""
    rng = np.random.default_rng(p.semilla_datos)
    total = p.n * p.n
    focos = max(p.min_infectados, int(round(p.frac_infectados * total)))
    estado = np.full(total, SUSCEPTIBLE, dtype=TIPO_ESTADO)
    estado[rng.choice(total, size=focos, replace=False)] = INFECTADO
    return estado.reshape(p.n, p.n)


def generar_susceptibilidad(p: Parametros) -> np.ndarray:
    """Multiplicador de beta por celda, uniforme en [sus_min, sus_max)."""
    if not p.usar_susceptibilidad:
        return np.ones((p.n, p.n), dtype=TIPO_SUS)
    # Semilla distinta a la de los focos para que sean independientes.
    rng = np.random.default_rng([p.semilla_datos, 1])
    return rng.uniform(p.sus_min, p.sus_max, size=(p.n, p.n)).astype(TIPO_SUS)


def ruta_estado(n: int) -> Path:
    return DIR_DATOS / f"estado_inicial_{n}.npy"


def ruta_sus(n: int) -> Path:
    return DIR_DATOS / f"susceptibilidad_{n}.npy"


def cargar_datos(p: Parametros, ruta_e: Path | None, ruta_s: Path | None,
                 mmap: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Carga los .npy si se indican; si no, los genera en memoria.

    Con mmap=True cada proceso MPI lee solo su bloque del disco.
    """
    modo = "r" if mmap else None
    estado = np.load(ruta_e, mmap_mode=modo) if ruta_e else generar_estado_inicial(p)
    if not p.usar_susceptibilidad:
        sus = np.ones(estado.shape, dtype=TIPO_SUS)
    else:
        sus = np.load(ruta_s, mmap_mode=modo) if ruta_s else generar_susceptibilidad(p)
    if estado.shape != (p.n, p.n) or sus.shape != (p.n, p.n):
        raise ValueError(f"los datos no son de {p.n}x{p.n}: {estado.shape}, {sus.shape}")
    return estado, sus


# --------------------------------------------------------- CSV de estadísticas
COLUMNAS_CSV: tuple[str, ...] = ("dia", *COLUMNAS_VECTOR, "R", "R_eff")


def escribir_estadisticas(ruta: Path, serie: np.ndarray, p: Parametros) -> dict[str, float]:
    """Escribe estadisticas_diarias.csv (una fila por día, 0..dias).

    serie: matriz (dias+1) x N_VECTOR con los conteos globales ya reducidos.
    Devuelve un resumen (pico, día del pico, muertes, R0 empírico).
    """
    previos = np.concatenate([[serie[0, V_I]], serie[:-1, V_I]])
    r_eff = r_efectivo(serie[:, V_NINF], previos, p)
    r_eff[0] = np.nan  # el día 0 no tiene contagios
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNAS_CSV)
        for dia, fila in enumerate(serie):
            removidos = int(fila[V_REC] + fila[V_FALL])
            reff = "" if np.isnan(r_eff[dia]) else f"{r_eff[dia]:.{DECIMALES_CSV}f}"
            w.writerow([dia, *map(int, fila), removidos, reff])
    pico = int(np.argmax(serie[:, V_I]))
    return {
        "pico_infectados": int(serie[pico, V_I]),
        "dia_pico": pico,
        "fallecidos_totales": int(serie[-1, V_FALL]),
        "recuperados_totales": int(serie[-1, V_REC]),
        "infectados_acumulados": int(serie[-1, V_ACUM]),
        "r0_empirico": r0_empirico(r_eff, p),
    }


def leer_estadisticas(ruta: Path) -> dict[str, np.ndarray]:
    """Lee el CSV como columnas de NumPy."""
    with open(ruta, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    return {c: np.array([float(r[c]) if r[c] != "" else np.nan for r in filas])
            for c in COLUMNAS_CSV}


# -------------------------------------------------------------------- frames
def guardar_frames(ruta: Path, dias: list[int], frames: list[np.ndarray],
                   **meta: np.ndarray) -> None:
    """Guarda los snapshots (int8) comprimidos, con metadatos opcionales."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, dias=np.array(dias), frames=np.stack(frames), **meta)

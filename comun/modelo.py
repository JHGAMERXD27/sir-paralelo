"""Modelo SIR estocástico en retícula: parámetros, RNG por contador y kernel.

Estados de cada celda (una persona por celda):
    S = 0 susceptible, I = 1 infectado, R = 2 recuperado, D = 3 fallecido.
D se comporta como R (no contagia ni se contagia); se cuenta aparte.

Reproducibilidad bit a bit: el número aleatorio de la celda (i, j) en el día t
es un hash splitmix64 de (semilla, día, índice global i*n + j). No hay estado
compartido, así que el resultado no depende de cómo se reparta la grilla.
Además el kernel solo usa sumas, restas, productos y comparaciones IEEE-754
(nada de exp/log/pow, cuyas versiones SIMD podrían diferir por posición),
por lo que cada celda da exactamente el mismo resultado en cualquier bloque.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# ---------------------------------------------------------------- estados
SUSCEPTIBLE: int = 0
INFECTADO: int = 1
RECUPERADO: int = 2
FALLECIDO: int = 3
TIPO_ESTADO = np.int8

# Vecindad de Moore: 8 desplazamientos (fila, columna).
VECINDAD_MOORE: tuple[tuple[int, int], ...] = tuple(
    (df, dc) for df in (-1, 0, 1) for dc in (-1, 0, 1) if (df, dc) != (0, 0)
)
K_CONTACTOS: int = len(VECINDAD_MOORE)

# ------------------------------------------------- constantes de splitmix64
MASCARA_64: int = (1 << 64) - 1
PHI_64 = np.uint64(0x9E3779B97F4A7C15)       # incremento de Weyl (razón áurea)
MULT_1 = np.uint64(0xBF58476D1CE4E5B9)
MULT_2 = np.uint64(0x94D049BB133111EB)
DESP_1, DESP_2, DESP_3 = np.uint64(30), np.uint64(27), np.uint64(31)
BITS_MANTISA: int = 53                        # doble precisión: 53 bits útiles
DESP_UNIFORME = np.uint64(64 - BITS_MANTISA)
ESCALA_UNIFORME: float = 2.0 ** -BITS_MANTISA
DESP_SEMILLA: int = 32                        # la semilla ocupa los bits altos de la clave del día

RAIZ = Path(__file__).resolve().parents[1]
CONFIG_POR_DEFECTO = RAIZ / "config.yaml"


# ------------------------------------------------------------- parámetros
@dataclass(frozen=True)
class Parametros:
    """Parámetros del modelo y de los datos."""
    beta: float = 0.06
    gamma: float = 0.10
    mu: float = 0.005
    dias: int = 365
    semilla: int = 42
    n: int = 1000
    frac_infectados: float = 0.0001
    min_infectados: int = 1
    usar_susceptibilidad: bool = True
    sus_min: float = 0.5
    sus_max: float = 1.5
    semilla_datos: int = 42
    dias_r0: int = 10

    @property
    def gamma_mas_mu(self) -> float:
        return self.gamma + self.mu

    def como_dict(self) -> dict[str, Any]:
        return asdict(self)


def leer_config(ruta: Path = CONFIG_POR_DEFECTO) -> dict[str, Any]:
    """Lee el YAML completo (modelo, datos, experimentos, animación)."""
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def parametros_desde_config(cfg: dict[str, Any]) -> Parametros:
    """Aplana las secciones del YAML que definen el modelo."""
    plano = {**cfg["modelo"], **cfg["datos"], **cfg["estadisticas"]}
    validos = {k: v for k, v in plano.items() if k in Parametros.__dataclass_fields__}
    return Parametros(**validos)


def agregar_argumentos_modelo(parser: argparse.ArgumentParser) -> None:
    """Argumentos de CLI comunes; si no se dan, mandan los del config."""
    parser.add_argument("--config", type=Path, default=CONFIG_POR_DEFECTO)
    parser.add_argument("--beta", type=float)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--mu", type=float)
    parser.add_argument("--dias", type=int)
    parser.add_argument("--semilla", type=int)
    parser.add_argument("--n", type=int, help="lado de la grilla")
    parser.add_argument("--frac-infectados", type=float)
    parser.add_argument("--dias-r0", type=int)
    parser.add_argument("--sin-susceptibilidad", action="store_true",
                        help="usar susceptibilidad 1 en todas las celdas")
    parser.add_argument("--estado-inicial", type=Path,
                        help=".npy con el estado del día 0 (si no, se genera)")
    parser.add_argument("--susceptibilidad", type=Path,
                        help=".npy con la susceptibilidad (si no, se genera)")


def parametros_desde_args(args: argparse.Namespace) -> Parametros:
    """Combina config + argumentos de CLI (la CLI tiene prioridad)."""
    base = parametros_desde_config(leer_config(args.config)).como_dict()
    for clave in ("beta", "gamma", "mu", "dias", "semilla", "n",
                  "frac_infectados", "dias_r0"):
        valor = getattr(args, clave, None)
        if valor is not None:
            base[clave] = valor
    if getattr(args, "sin_susceptibilidad", False):
        base["usar_susceptibilidad"] = False
    return Parametros(**base)


# ------------------------------------------------- RNG basado en contador
def _splitmix64_escalar(x: int) -> int:
    """splitmix64 sobre un entero de Python (para la clave del día)."""
    x = (x + int(PHI_64)) & MASCARA_64
    x = ((x ^ (x >> 30)) * int(MULT_1)) & MASCARA_64
    x = ((x ^ (x >> 27)) * int(MULT_2)) & MASCARA_64
    return x ^ (x >> 31)


def clave_dia(semilla: int, dia: int) -> np.uint64:
    """Desplazamiento pseudoaleatorio que depende solo de (semilla, día)."""
    return np.uint64(_splitmix64_escalar(((semilla << DESP_SEMILLA) ^ dia) & MASCARA_64))


def claves_celdas(filas: np.ndarray, columnas: np.ndarray, n: int) -> np.ndarray:
    """Contador de Weyl por celda: índice_global * phi (mod 2^64).

    filas y columnas son índices GLOBALES; el resultado tiene forma
    (len(filas), len(columnas)) y se calcula una sola vez por proceso.
    """
    indice = (filas.astype(np.uint64)[:, None] * np.uint64(n)
              + columnas.astype(np.uint64)[None, :])
    return indice * PHI_64


def uniformes(claves: np.ndarray, semilla: int, dia: int) -> np.ndarray:
    """Hash splitmix64 vectorizado -> uniformes en [0, 1) con 53 bits."""
    z = claves + clave_dia(semilla, dia)
    z = (z ^ (z >> DESP_1)) * MULT_1
    z = (z ^ (z >> DESP_2)) * MULT_2
    z = z ^ (z >> DESP_3)
    return (z >> DESP_UNIFORME).astype(np.float64) * ESCALA_UNIFORME


# ------------------------------------------------------------------ kernel
def prob_no_contagio(beta: float, susceptibilidad: np.ndarray) -> np.ndarray:
    """q = 1 - beta*s por celda, recortado a [0, 1]. Se calcula una vez."""
    return np.clip(1.0 - beta * susceptibilidad.astype(np.float64), 0.0, 1.0)


def contar_vecinos_infectados(est_pad: np.ndarray, f0: int, f1: int,
                              c0: int, c1: int) -> np.ndarray:
    """k = número de vecinos de Moore infectados para las celdas propias
    [f0, f1) x [c0, c1). est_pad tiene un halo de 1 celda (índice +1)."""
    k = np.zeros((f1 - f0, c1 - c0), dtype=np.uint8)
    for df, dc in VECINDAD_MOORE:
        k += est_pad[1 + f0 + df:1 + f1 + df, 1 + c0 + dc:1 + c1 + dc] == INFECTADO
    return k


def potencia_entera(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """q**k por multiplicaciones repetidas (exacto y reproducible, k <= 8)."""
    resultado = np.ones_like(q)
    for j in range(1, K_CONTACTOS + 1):
        resultado = np.where(k >= j, resultado * q, resultado)
    return resultado


# Índices del vector de conteos que devuelve el kernel.
C_NUEVOS_INF, C_NUEVOS_REC, C_NUEVAS_MUERTES = 0, 1, 2
N_CONTEOS_KERNEL = 3


def actualizar_region(est_pad: np.ndarray, sig_pad: np.ndarray,
                      q: np.ndarray, claves: np.ndarray, p: Parametros,
                      dia: int, f0: int, f1: int, c0: int, c1: int) -> np.ndarray:
    """Calcula el día `dia` en la región propia [f0,f1)x[c0,c1).

    Lee solo est_pad (día t-1) y escribe solo sig_pad (día t): doble buffer.
    q y claves están indexados en coordenadas propias (sin halo).
    Devuelve [nuevos infectados, nuevas recuperaciones, nuevas muertes].
    """
    conteos = np.zeros(N_CONTEOS_KERNEL, dtype=np.int64)
    if f1 <= f0 or c1 <= c0:
        return conteos
    actual = est_pad[1 + f0:1 + f1, 1 + c0:1 + c1]
    nuevo = actual.copy()

    # Contagio: P = 1 - q^k; ocurre si u < P.
    k = contar_vecinos_infectados(est_pad, f0, f1, c0, c1)
    candidatos = (actual == SUSCEPTIBLE) & (k > 0)
    if candidatos.any():
        u = uniformes(claves[f0:f1, c0:c1][candidatos], p.semilla, dia)
        q_k = potencia_entera(q[f0:f1, c0:c1][candidatos], k[candidatos])
        contagia = u < 1.0 - q_k
        idx = np.flatnonzero(candidatos)[contagia]
        nuevo.flat[idx] = INFECTADO
        conteos[C_NUEVOS_INF] = idx.size

    # Recuperación (u < gamma) o muerte (gamma <= u < gamma+mu): excluyentes.
    infectados = actual == INFECTADO
    if infectados.any():
        u = uniformes(claves[f0:f1, c0:c1][infectados], p.semilla, dia)
        pos = np.flatnonzero(infectados)
        recupera = u < p.gamma
        muere = (~recupera) & (u < p.gamma_mas_mu)
        nuevo.flat[pos[recupera]] = RECUPERADO
        nuevo.flat[pos[muere]] = FALLECIDO
        conteos[C_NUEVOS_REC] = int(recupera.sum())
        conteos[C_NUEVAS_MUERTES] = int(muere.sum())

    sig_pad[1 + f0:1 + f1, 1 + c0:1 + c1] = nuevo
    return conteos


# ------------------------------------------------------ estadísticas diarias
# Vector por día (una sola reducción): orden fijo de columnas.
COLUMNAS_VECTOR: tuple[str, ...] = (
    "S", "I", "recuperados", "fallecidos",
    "nuevos_infectados", "nuevas_recuperaciones", "nuevas_muertes",
    "infectados_acumulados",
)
N_VECTOR: int = len(COLUMNAS_VECTOR)
V_S, V_I, V_REC, V_FALL, V_NINF, V_NREC, V_NMUE, V_ACUM = range(N_VECTOR)


def vector_inicial(estado: np.ndarray) -> np.ndarray:
    """Conteos del día 0 para un bloque (o la grilla completa)."""
    cuenta = np.bincount(estado.ravel().astype(np.intp), minlength=4)
    v = np.zeros(N_VECTOR, dtype=np.int64)
    v[V_S], v[V_I] = cuenta[SUSCEPTIBLE], cuenta[INFECTADO]
    v[V_REC], v[V_FALL] = cuenta[RECUPERADO], cuenta[FALLECIDO]
    v[V_ACUM] = cuenta[INFECTADO]
    return v


def avanzar_vector(previo: np.ndarray, conteos: np.ndarray) -> np.ndarray:
    """Actualiza los conteos locales con lo que pasó en el día."""
    ni, nr, nm = conteos[C_NUEVOS_INF], conteos[C_NUEVOS_REC], conteos[C_NUEVAS_MUERTES]
    v = previo.copy()
    v[V_S] -= ni
    v[V_I] += ni - nr - nm
    v[V_REC] += nr
    v[V_FALL] += nm
    v[V_NINF], v[V_NREC], v[V_NMUE] = ni, nr, nm
    v[V_ACUM] += ni
    return v


def r_efectivo(nuevos: np.ndarray, infectados_previos: np.ndarray,
               p: Parametros) -> np.ndarray:
    """R_eff(t) = nuevos(t) / I(t-1) * 1/(gamma+mu). NaN si I(t-1) = 0."""
    nuevos = nuevos.astype(np.float64)
    previos = infectados_previos.astype(np.float64)
    con_datos = previos > 0
    salida = np.full_like(nuevos, np.nan)
    salida[con_datos] = nuevos[con_datos] / previos[con_datos] / p.gamma_mas_mu
    return salida


def r0_teorico(p: Parametros, susceptibilidad_media: float = 1.0) -> float:
    """R0 ~ beta * <k> * <s> / (gamma + mu), con <k> = 8 (Moore)."""
    return p.beta * K_CONTACTOS * susceptibilidad_media / p.gamma_mas_mu


def r0_empirico(r_eff: np.ndarray, p: Parametros) -> float:
    """Media de R_eff en los días 1..dias_r0 (fase inicial, S ~ N)."""
    tramo = r_eff[1:1 + p.dias_r0]
    tramo = tramo[~np.isnan(tramo)]
    return float(tramo.mean()) if tramo.size else float("nan")


# -------------------------------------------------- reparto del dominio
def reparto_1d(n: int, partes: int, i: int) -> tuple[int, int]:
    """Rango [inicio, fin) del trozo i; los primeros n % partes reciben 1 más."""
    base, resto = divmod(n, partes)
    inicio = i * base + min(i, resto)
    return inicio, inicio + base + (1 if i < resto else 0)


def cortes(n: int, partes: int) -> list[int]:
    """Fronteras de los trozos: [0, ..., n] (para dibujar los bloques)."""
    return [reparto_1d(n, partes, i)[0] for i in range(partes)] + [n]

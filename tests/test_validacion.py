"""Validación (pytest): H1 secuencial, H2 equivalencia paralela, H3 estadísticas.

Correr:  python -m pytest -v tests
Los tests paralelos lanzan `mpiexec -n p`; se saltan si no hay mpiexec.
"""
from __future__ import annotations

import dataclasses
import filecmp
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from comun import io as cio  # noqa: E402
from comun.modelo import (INFECTADO, K_CONTACTOS, N_VECTOR, Parametros,  # noqa: E402
                          V_FALL, V_I, V_REC, V_S, claves_celdas, cortes,
                          leer_config, parametros_desde_config, r_efectivo,
                          reparto_1d, uniformes)
from secuencial.sir_seq import simular  # noqa: E402

MPIEXEC = shutil.which("mpiexec")
PROCESOS = (1, 2, 4, 8)
PROCESOS_EXTRA = (3, 6)          # repartos con residuo en ambos ejes
SCRIPT_SEQ = RAIZ / "secuencial" / "sir_seq.py"
SCRIPT_MPI = RAIZ / "paralelo" / "sir_mpi.py"

BASE = parametros_desde_config(leer_config())


def params(**cambios) -> Parametros:
    return dataclasses.replace(BASE, **cambios)


# ======================================================== H1: secuencial
def test_frente_determinista_un_anillo_por_dia() -> None:
    """beta=1, gamma=mu=0: el día t están infectadas exactamente las celdas
    a distancia de Chebyshev <= t del foco (un anillo nuevo por día)."""
    n, centro = 20, 10
    p = params(n=n, beta=1.0, gamma=0.0, mu=0.0, dias=12, usar_susceptibilidad=False)
    estado0 = np.zeros((n, n), dtype=np.int8)
    estado0[centro, centro] = INFECTADO
    res = simular(p, estado0, np.ones((n, n), np.float32), frame_cada=1)

    filas, cols = np.indices((n, n))
    chebyshev = np.maximum(abs(filas - centro), abs(cols - centro))
    for dia, frame in zip(res.dias_frames, res.frames):
        esperado = np.where(chebyshev <= dia, INFECTADO, 0).astype(np.int8)
        assert np.array_equal(frame, esperado), f"día {dia}"
        anillo = (chebyshev == dia).sum()
        if dia > 0 and anillo:
            assert res.serie[dia, 4] == anillo, "nuevos infectados = tamaño del anillo"


def test_frontera_fija_no_entra_contagio_de_fuera() -> None:
    """Con todo susceptible y beta=1 no aparece ningún infectado."""
    n = 20
    p = params(n=n, beta=1.0, dias=5, usar_susceptibilidad=False)
    res = simular(p, np.zeros((n, n), np.int8), np.ones((n, n), np.float32))
    assert not res.estado_final.any()


@pytest.mark.parametrize("n", [20, 50])
def test_conservacion_s_i_r_igual_n(n: int) -> None:
    """S + I + R(recuperados + fallecidos) = N en cada día, y coincide con la grilla."""
    p = params(n=n, frac_infectados=0.02, dias=120)
    estado0, sus = cio.cargar_datos(p, None, None)
    res = simular(p, estado0, sus, frame_cada=1)
    totales = res.serie[:, [V_S, V_I, V_REC, V_FALL]].sum(axis=1)
    assert np.all(totales == n * n)
    for dia, frame in zip(res.dias_frames, res.frames):
        cuenta = np.bincount(frame.ravel().astype(np.intp), minlength=4)
        assert np.array_equal(cuenta, res.serie[dia, [V_S, V_I, V_REC, V_FALL]])


def sir_campo_medio(p: Parametros, i0: float, susceptibilidad: float) -> np.ndarray:
    """EDO de campo medio con tasa de contacto beta*<k>*<s> (fracciones)."""
    tasa = p.beta * K_CONTACTOS * susceptibilidad

    def f(_t: float, y: np.ndarray) -> list[float]:
        s, i, _r, _d = y
        return [-tasa * s * i, tasa * s * i - p.gamma_mas_mu * i, p.gamma * i, p.mu * i]

    t = np.arange(p.dias + 1)
    sol = solve_ivp(f, (0, p.dias), [1 - i0, i0, 0, 0], t_eval=t, rtol=1e-8, atol=1e-10)
    return sol.y


def test_curva_media_contra_campo_medio() -> None:
    """Comparación cualitativa con el SIR de campo medio (EDO):
    la epidemia en retícula crece, llega a un pico y decae como la EDO, pero
    el contagio local la hace más lenta, con un pico más bajo y más tardío,
    y con menor tamaño final (los vecinos se agotan: saturación local)."""
    n, semillas = 50, 8
    curvas, finales = [], []
    for semilla in range(semillas):
        p = params(n=n, frac_infectados=0.01, dias=200, semilla=semilla,
                   semilla_datos=semilla)
        estado0, sus = cio.cargar_datos(p, None, None)
        res = simular(p, estado0, sus)
        curvas.append(res.serie[:, V_I] / (n * n))
        finales.append((res.serie[-1, V_REC] + res.serie[-1, V_FALL]) / (n * n))
    media = np.mean(curvas, axis=0)
    i0 = media[0]
    y = sir_campo_medio(p, i0, susceptibilidad=1.0)
    edo, final_edo = y[1], y[2, -1] + y[3, -1]

    pico_ret, pico_edo = int(np.argmax(media)), int(np.argmax(edo))
    assert media[pico_ret] > 2 * i0, "la epidemia en retícula debe crecer"
    assert media[-1] < media[pico_ret] / 2, "y luego decaer"
    assert edo[pico_edo] > media[pico_ret], "pico EDO más alto"
    assert pico_edo < pico_ret, "pico EDO más temprano"
    assert np.mean(finales) < final_edo, "tamaño final menor que en la EDO"


# ===================================================== RNG por contador
def test_rng_no_depende_del_bloque() -> None:
    """Las uniformes de un sub-bloque son las de la grilla completa recortada."""
    n, semilla, dia = 37, 42, 5
    completa = uniformes(claves_celdas(np.arange(n), np.arange(n), n), semilla, dia)
    bloque = uniformes(claves_celdas(np.arange(10, 20), np.arange(3, 30), n), semilla, dia)
    assert np.array_equal(completa[10:20, 3:30], bloque)
    assert completa.min() >= 0.0 and completa.max() < 1.0
    assert abs(completa.mean() - 0.5) < 0.02


@pytest.mark.parametrize("n,partes", [(1000, 3), (1000, 7), (50, 4), (50, 8)])
def test_reparto_con_residuo(n: int, partes: int) -> None:
    trozos = [reparto_1d(n, partes, i) for i in range(partes)]
    tamanos = [b - a for a, b in trozos]
    assert sum(tamanos) == n and max(tamanos) - min(tamanos) <= 1
    assert cortes(n, partes) == [a for a, _ in trozos] + [n]


# ==================================================== H3: estadísticas
def test_r_efectivo_formula() -> None:
    p = params()
    r = r_efectivo(np.array([21, 0]), np.array([100, 0]), p)
    assert r[0] == pytest.approx(21 / 100 / (p.gamma + p.mu))
    assert np.isnan(r[1])


# ============================================= H2/H3: paralelo == secuencial
def correr(cmd: list[str]) -> None:
    salida = subprocess.run(cmd, cwd=RAIZ, capture_output=True, text=True)
    assert salida.returncode == 0, salida.stderr[-2000:]


def argumentos_datos(n: int) -> list[str]:
    return ["--n", str(n), "--estado-inicial", str(cio.ruta_estado(n)),
            "--susceptibilidad", str(cio.ruta_sus(n))]


@pytest.fixture(scope="module")
def datos_generados() -> None:
    faltan = [n for n in (50, 1000) if not cio.ruta_estado(n).exists()]
    if faltan:
        correr([sys.executable, "data/generar_poblacion.py", "--tamanos",
                *map(str, faltan)])


@pytest.fixture(scope="module")
def referencia_50(tmp_path_factory, datos_generados) -> Path:
    carpeta = tmp_path_factory.mktemp("seq50")
    correr([sys.executable, str(SCRIPT_SEQ), *argumentos_datos(50),
            "--frame-cada", "1", "--salida", str(carpeta)])
    return carpeta


@pytest.mark.skipif(MPIEXEC is None, reason="no hay mpiexec")
@pytest.mark.parametrize("procesos", PROCESOS + PROCESOS_EXTRA)
def test_paralelo_identico_50x50_cada_dia(procesos: int, referencia_50: Path,
                                          tmp_path: Path) -> None:
    correr([MPIEXEC, "-n", str(procesos), sys.executable, str(SCRIPT_MPI),
            *argumentos_datos(50), "--frame-cada", "1", "--salida", str(tmp_path)])
    seq = np.load(referencia_50 / "frames.npz")
    par = np.load(tmp_path / "frames.npz")
    assert seq["frames"].shape[0] == BASE.dias + 1
    assert np.array_equal(seq["dias"], par["dias"])
    assert np.array_equal(seq["frames"], par["frames"]), "grillas distintas en algún día"
    assert filecmp.cmp(referencia_50 / "estadisticas_diarias.csv",
                       tmp_path / "estadisticas_diarias.csv", shallow=False)


@pytest.fixture(scope="module")
def referencia_1000(tmp_path_factory, datos_generados) -> Path:
    carpeta = tmp_path_factory.mktemp("seq1000")
    correr([sys.executable, str(SCRIPT_SEQ), *argumentos_datos(1000),
            "--salida", str(carpeta)])
    return carpeta


@pytest.mark.skipif(MPIEXEC is None, reason="no hay mpiexec")
@pytest.mark.parametrize("procesos", PROCESOS)
def test_paralelo_identico_1000x1000_dia_365(procesos: int, referencia_1000: Path,
                                             tmp_path: Path) -> None:
    correr([MPIEXEC, "-n", str(procesos), sys.executable, str(SCRIPT_MPI),
            *argumentos_datos(1000), "--salida", str(tmp_path)])
    seq = np.load(referencia_1000 / "estado_final.npy")
    par = np.load(tmp_path / "estado_final.npy")
    assert seq.shape == (1000, 1000)
    assert np.array_equal(seq, par)
    assert filecmp.cmp(referencia_1000 / "estadisticas_diarias.csv",
                       tmp_path / "estadisticas_diarias.csv", shallow=False)


def test_vector_de_reduccion_tiene_8_campos() -> None:
    """Todas las estadísticas del día viajan en un solo vector (una reducción)."""
    assert N_VECTOR == 8

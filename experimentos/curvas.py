"""Figuras epidemiológicas para el informe (no miden tiempos).

- curvas_epidemicas.png: S, I, R, fallecidos y R_eff del caso 1000x1000.
- campo_medio.png: curva media de I en 50x50 (varias semillas) contra la EDO.
- epidemia.json: R0 teórico/empírico, pico, día del pico, muertes.
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from comun import io as cio  # noqa: E402
from comun.modelo import (V_I, leer_config, parametros_desde_config,  # noqa: E402
                          r0_empirico, r0_teorico)
from secuencial.sir_seq import simular  # noqa: E402
from tests.test_validacion import sir_campo_medio  # noqa: E402

DIR_FIG = RAIZ / "informe" / "figuras"
CSV_1000 = RAIZ / "resultados" / "seq1000" / "estadisticas_diarias.csv"
N_PEQ, SEMILLAS, FRAC_PEQ, DIAS_PEQ = 50, 8, 0.01, 200
COLORES = {"S": "#9e9e9e", "I": "#e03131", "recuperados": "#1c7ed6", "fallecidos": "#000000"}
DPI, TAM = 150, (5.2, 3.3)


def figura_curvas(p) -> dict:
    st = cio.leer_estadisticas(CSV_1000)
    total = p.n * p.n
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.3))
    for col, color in COLORES.items():
        ax.plot(st["dia"], st[col] / total, color=color, label=col)
    ax.set(xlabel="día", ylabel="fracción de la población",
           title="Curvas epidémicas 1000×1000")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax2.plot(st["dia"], st["R_eff"], color="#5f3dc4", lw=1)
    ax2.axhline(1, color="k", ls="--", lw=0.8)
    ax2.axvspan(1, p.dias_r0, color="#ffd43b", alpha=0.4, label=f"días 1–{p.dias_r0} (R0 emp.)")
    ax2.set(xlabel="día", ylabel="R_eff(t)", title="Número reproductivo efectivo", ylim=(0, 5))
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR_FIG / "curvas_epidemicas.png", dpi=DPI)
    pico = int(np.argmax(st["I"]))
    sus = np.load(cio.ruta_sus(p.n))
    return {"r0_teorico": r0_teorico(p, float(sus.mean())),
            "r0_empirico": r0_empirico(st["R_eff"], p),
            "pico_infectados": int(st["I"][pico]), "dia_pico": pico,
            "fallecidos": int(st["fallecidos"][-1]),
            "recuperados": int(st["recuperados"][-1]),
            "infectados_acumulados": int(st["infectados_acumulados"][-1]),
            "susceptibles_finales": int(st["S"][-1]),
            "infectados_finales": int(st["I"][-1])}


def figura_campo_medio(p) -> dict:
    curvas = []
    for semilla in range(SEMILLAS):
        q = dataclasses.replace(p, n=N_PEQ, frac_infectados=FRAC_PEQ, dias=DIAS_PEQ,
                                semilla=semilla, semilla_datos=semilla)
        estado0, sus = cio.cargar_datos(q, None, None)
        curvas.append(simular(q, estado0, sus).serie[:, V_I] / N_PEQ ** 2)
    curvas = np.array(curvas)
    edo = sir_campo_medio(q, curvas[0, 0], 1.0)[1]
    t = np.arange(DIAS_PEQ + 1)
    fig, ax = plt.subplots(figsize=TAM)
    for c in curvas:
        ax.plot(t, c, color="#e03131", alpha=0.2, lw=0.8)
    ax.plot(t, curvas.mean(axis=0), color="#e03131", lw=2, label=f"retícula, media de {SEMILLAS}")
    ax.plot(t, edo, color="k", ls="--", label="EDO campo medio")
    ax.set(xlabel="día", ylabel="I / N", title=f"Retícula {N_PEQ}×{N_PEQ} vs campo medio")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR_FIG / "campo_medio.png", dpi=DPI)
    media = curvas.mean(axis=0)
    return {"pico_reticula": float(media.max()), "dia_pico_reticula": int(media.argmax()),
            "pico_edo": float(edo.max()), "dia_pico_edo": int(edo.argmax())}


def main() -> None:
    p = parametros_desde_config(leer_config())
    DIR_FIG.mkdir(parents=True, exist_ok=True)
    resumen = {**figura_curvas(p), "campo_medio": figura_campo_medio(p)}
    (RAIZ / "resultados" / "epidemia.json").write_text(json.dumps(resumen, indent=2),
                                                       encoding="utf-8")
    print(json.dumps(resumen, indent=2))


if __name__ == "__main__":
    main()

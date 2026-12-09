"""Lee tiempos.csv -> resumen (mediana, desviación), speed-up, eficiencia y Amdahl.

Salidas en experimentos/: resumen_scaling.csv, amdahl.json, speedup.png,
eficiencia.png, desglose.png.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402

DIR = Path(__file__).resolve().parent
FASES = ("t_total", "t_computo", "t_comunicacion", "t_reduccion")
DPI = 150
TAM_FIG = (5.0, 3.6)
COLOR_MEDIDO = "#1f5fbf"
COLOR_IDEAL = "#888888"
COLOR_AMDAHL = "#d9480f"
COLOR_SEQ = "#2b8a3e"


def leer_tiempos(ruta: Path) -> dict[int, dict[str, np.ndarray]]:
    por_p: dict[int, dict[str, list[float]]] = {}
    with open(ruta, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            d = por_p.setdefault(int(fila["procesos"]), {k: [] for k in FASES})
            for k in FASES:
                d[k].append(float(fila[k]))
    return {p: {k: np.array(v) for k, v in d.items()} for p, d in sorted(por_p.items())}


def leer_secuencial(ruta: Path) -> np.ndarray:
    """Tiempos (s) de la versión secuencial independiente, una fila por repetición."""
    with open(ruta, encoding="utf-8") as f:
        return np.array([float(fila["t_total"]) for fila in csv.DictReader(f)])


def amdahl(p: np.ndarray, f: float) -> np.ndarray:
    """Speed-up de Amdahl con fracción serial f."""
    return 1.0 / (f + (1.0 - f) / p)


def main() -> None:
    datos = leer_tiempos(DIR / "tiempos.csv")
    procesos = np.array(list(datos))
    med = {k: np.array([np.median(datos[p][k]) for p in procesos]) for k in FASES}
    desv = {k: np.array([np.std(datos[p][k], ddof=1) for p in procesos]) for k in FASES}
    t1 = med["t_total"][procesos == 1][0]
    speedup = t1 / med["t_total"]
    eficiencia = speedup / procesos
    # Error del speed-up por propagación (aprox. de primer orden).
    err_s = speedup * desv["t_total"] / med["t_total"]
    # Speed-up respecto a la versión secuencial (sir_seq.py, sin MPI).
    t_seq_todos = leer_secuencial(DIR / "tiempos_secuencial.csv")
    t_seq, desv_seq = float(np.median(t_seq_todos)), float(np.std(t_seq_todos, ddof=1))
    speedup_seq = t_seq / med["t_total"]
    eficiencia_seq = speedup_seq / procesos

    (f_serial,), cov = curve_fit(amdahl, procesos, speedup, p0=[0.1], bounds=(0, 1))
    # Ajuste aparte solo con los núcleos físicos (p <= 4), sin el efecto SMT.
    fisicos = procesos <= 4
    (f_fis,), _ = curve_fit(amdahl, procesos[fisicos], speedup[fisicos], p0=[0.1], bounds=(0, 1))

    with open(DIR / "resumen_scaling.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["procesos", *[f"{k}_mediana" for k in FASES],
                    *[f"{k}_desv" for k in FASES], "speedup", "eficiencia",
                    "speedup_vs_secuencial", "eficiencia_vs_secuencial"])
        for i, p in enumerate(procesos):
            w.writerow([p, *[f"{med[k][i]:.4f}" for k in FASES],
                        *[f"{desv[k][i]:.4f}" for k in FASES],
                        f"{speedup[i]:.3f}", f"{eficiencia[i]:.3f}",
                        f"{speedup_seq[i]:.3f}", f"{eficiencia_seq[i]:.3f}"])
    resumen = {"fraccion_serial_amdahl": f_serial,
               "error_fraccion_serial": float(np.sqrt(cov[0, 0])),
               "fraccion_serial_p_hasta_4": f_fis,
               "speedup_max_amdahl": 1.0 / f_serial if f_serial > 0 else None,
               "t_secuencial_mediana": t_seq, "t_secuencial_desv": desv_seq}
    (DIR / "amdahl.json").write_text(json.dumps(resumen, indent=2), encoding="utf-8")

    p_fino = np.linspace(1, procesos.max(), 100)
    fig, ax = plt.subplots(figsize=TAM_FIG)
    ax.plot(procesos, procesos, "--", color=COLOR_IDEAL, label="ideal lineal")
    ax.plot(p_fino, amdahl(p_fino, f_serial), ":", color=COLOR_AMDAHL,
            label=f"Amdahl, f = {f_serial:.3f}")
    ax.errorbar(procesos, speedup, yerr=err_s, fmt="o-", color=COLOR_MEDIDO,
                capsize=3, label="T1(MPI, p=1) / Tp")
    ax.plot(procesos, speedup_seq, "s--", color=COLOR_SEQ, label="T(secuencial) / Tp")
    ax.set(xlabel="procesos p", ylabel="speed-up (mediana de 5)", xticks=procesos,
           title="Strong scaling 1000×1000, 365 días")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIR / "speedup.png", dpi=DPI)

    fig, ax = plt.subplots(figsize=TAM_FIG)
    ax.axhline(1.0, ls="--", color=COLOR_IDEAL, label="ideal")
    ax.plot(procesos, eficiencia, "o-", color=COLOR_MEDIDO, label="respecto a MPI p=1")
    ax.plot(procesos, eficiencia_seq, "s--", color=COLOR_SEQ, label="respecto a secuencial")
    ax.set(xlabel="procesos p", ylabel="eficiencia E(p) = S(p)/p", xticks=procesos,
           ylim=(0, 1.1), title="Eficiencia paralela")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIR / "eficiencia.png", dpi=DPI)

    fig, ax = plt.subplots(figsize=TAM_FIG)
    abajo = np.zeros(len(procesos))
    for k, color in zip(FASES[1:], ("#1f5fbf", "#d9480f", "#2b8a3e")):
        ax.bar([str(p) for p in procesos], med[k], bottom=abajo, color=color,
               label=k.replace("t_", ""))
        abajo += med[k]
    ax.set(xlabel="procesos p", ylabel="segundos (proceso más lento)",
           title="Desglose del tiempo")
    ax.legend()
    fig.tight_layout()
    fig.savefig(DIR / "desglose.png", dpi=DPI)

    for i, p in enumerate(procesos):
        print(f"p={p}: T={med['t_total'][i]:.3f}±{desv['t_total'][i]:.3f} s  "
              f"S={speedup[i]:.2f}  E={eficiencia[i]:.2f}")
    print(f"secuencial: T={t_seq:.3f}±{desv_seq:.3f} s; S_seq(p) = "
          + ", ".join(f"{p}:{s:.2f}" for p, s in zip(procesos, speedup_seq)))
    print(f"Amdahl: f={f_serial:.4f} (p<=4: f={f_fis:.4f})")


if __name__ == "__main__":
    main()

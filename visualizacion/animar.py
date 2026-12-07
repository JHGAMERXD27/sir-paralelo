"""Animación lado a lado: Secuencial | Paralelo (8 procesos) | Diferencia.

Corre (si hace falta) las dos simulaciones de 500x500 guardando un frame cada
N días y arma brote_side_by_side.mp4 (ffmpeg) y brote_side_by_side.gif (pillow).
Debajo, una mini-curva S/I/R/fallecidos con el día actual marcado.

Uso:
    python visualizacion/animar.py            # usa config.yaml (sección animacion)
    python visualizacion/animar.py --rehacer  # vuelve a simular
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from comun import io as cio  # noqa: E402
from comun.modelo import leer_config  # noqa: E402

DIR = Path(__file__).resolve().parent
DIR_RES = RAIZ / "resultados"
# S gris claro, I rojo, R azul, fallecidos negro (en el orden de los códigos 0..3).
COLORES_ESTADO = ["#d9d9d9", "#e03131", "#1c7ed6", "#000000"]
COLOR_CURVA_S = "#7a7a7a"   # más oscuro que en la grilla para que se vea sobre blanco
NOMBRES_CURVA = (("S", "S", COLOR_CURVA_S), ("recuperados", "R", COLORES_ESTADO[2]),
                 ("fallecidos", "fallecidos", COLORES_ESTADO[3]))
COLOR_FRONTERA = "#ffd43b"
COLOR_DIFERENCIA = ["#ffffff", "#ff00ff"]
TAM_FIG = (13.0, 6.4)
DPI_MP4 = 100
DPI_GIF = 55
BITRATE_KBPS = 2500


def simular_si_falta(n: int, procesos: int, frame_cada: int, rehacer: bool) -> tuple[Path, Path]:
    seq, par = DIR_RES / f"anim_seq_{n}", DIR_RES / f"anim_mpi{procesos}_{n}"
    datos = ["--n", str(n), "--estado-inicial", str(cio.ruta_estado(n)),
             "--susceptibilidad", str(cio.ruta_sus(n)), "--frame-cada", str(frame_cada)]
    if rehacer or not cio.ruta_estado(n).exists():
        subprocess.run([sys.executable, "data/generar_poblacion.py", "--tamanos", str(n)],
                       cwd=RAIZ, check=True)
    if rehacer or not (seq / "frames.npz").exists():
        subprocess.run([sys.executable, "secuencial/sir_seq.py", *datos, "--salida", str(seq)],
                       cwd=RAIZ, check=True, stdout=subprocess.DEVNULL)
    if rehacer or not (par / "frames.npz").exists():
        mpiexec = shutil.which("mpiexec") or "mpiexec"
        subprocess.run([mpiexec, "-n", str(procesos), sys.executable, "paralelo/sir_mpi.py",
                        *datos, "--salida", str(par)], cwd=RAIZ, check=True,
                       stdout=subprocess.DEVNULL)
    return seq, par


def dibujar_bloques(ax: plt.Axes, cortes_f: np.ndarray, cortes_c: np.ndarray) -> None:
    """Fronteras de los bloques de cada proceso y su número de rank."""
    for c in cortes_c[1:-1]:
        ax.axvline(c - 0.5, color=COLOR_FRONTERA, lw=1.2)
    for f in cortes_f[1:-1]:
        ax.axhline(f - 0.5, color=COLOR_FRONTERA, lw=1.2)
    columnas = len(cortes_c) - 1
    for i in range(len(cortes_f) - 1):
        for j in range(columnas):
            ax.text((cortes_c[j] + cortes_c[j + 1]) / 2, (cortes_f[i] + cortes_f[i + 1]) / 2,
                    f"P{i * columnas + j}", color=COLOR_FRONTERA, ha="center", va="center",
                    fontsize=9, fontweight="bold", alpha=0.8)


def construir(seq: Path, par: Path, procesos: int):
    fs, fp = np.load(seq / "frames.npz"), np.load(par / "frames.npz")
    if not np.array_equal(fs["dias"], fp["dias"]):
        raise ValueError("los frames no corresponden a los mismos días")
    dias, a, b = fs["dias"], fs["frames"], fp["frames"]
    stats = cio.leer_estadisticas(seq / "estadisticas_diarias.csv")
    n = a.shape[1]
    total = n * n

    fig = plt.figure(figsize=TAM_FIG)
    rejilla = fig.add_gridspec(2, 3, height_ratios=[3.2, 1], hspace=0.25, wspace=0.08,
                               top=0.86, bottom=0.08, left=0.05, right=0.95)
    ejes = [fig.add_subplot(rejilla[0, i]) for i in range(3)]
    curva = fig.add_subplot(rejilla[1, :])
    cmap = ListedColormap(COLORES_ESTADO)
    im_s = ejes[0].imshow(a[0], cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    im_p = ejes[1].imshow(b[0], cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    im_d = ejes[2].imshow(a[0] != b[0], cmap=ListedColormap(COLOR_DIFERENCIA),
                          vmin=0, vmax=1, interpolation="nearest")
    dibujar_bloques(ejes[1], fp["cortes_filas"], fp["cortes_columnas"])
    ejes[0].set_title("Secuencial")
    ejes[1].set_title(f"Paralelo ({procesos} procesos)")
    titulo_dif = ejes[2].set_title("")
    for ax in ejes:
        ax.set_xticks([])
        ax.set_yticks([])

    dias_todos = stats["dia"]
    for col, nombre, color in NOMBRES_CURVA:
        curva.plot(dias_todos, stats[col] / total, color=color, lw=1.6, label=nombre)
    curva.set(xlim=(0, dias_todos[-1]), ylim=(0, 1), xlabel="día", ylabel="fracción")
    # I es mucho menor que S y R: va en su propio eje (derecha) para que se vea.
    eje_i = curva.twinx()
    eje_i.plot(dias_todos, stats["I"] / total, color=COLORES_ESTADO[1], lw=1.6, label="I (eje der.)")
    eje_i.set_ylim(0, 1.15 * np.nanmax(stats["I"]) / total)
    eje_i.set_ylabel("I / N", color=COLORES_ESTADO[1])
    lineas = curva.get_lines() + eje_i.get_lines()
    curva.legend(lineas, [l.get_label() for l in lineas], loc="center left", ncol=4, fontsize=8)
    curva.grid(alpha=0.3)
    linea = curva.axvline(0, color="k", lw=1)
    titulo = fig.suptitle("", y=0.985)
    leyenda = [plt.Rectangle((0, 0), 1, 1, color=c) for c in COLORES_ESTADO]
    fig.legend(leyenda, ["S", "I", "R (recuperado)", "fallecido"], loc="upper center",
               bbox_to_anchor=(0.5, 0.94), ncol=4, fontsize=9, frameon=False)

    def actualizar(k: int):
        im_s.set_data(a[k])
        im_p.set_data(b[k])
        distintas = int((a[k] != b[k]).sum())
        im_d.set_data(a[k] != b[k])
        titulo_dif.set_text(f"Diferencia celda a celda: {distintas}")
        linea.set_xdata([dias[k], dias[k]])
        d = int(dias[k])
        titulo.set_text(f"SIR estocástico {n}×{n} — día {d:3d}   "
                        f"I = {int(stats['I'][d]):,}   fallecidos = {int(stats['fallecidos'][d]):,}")
        return im_s, im_p, im_d, linea, titulo, titulo_dif

    return fig, actualizar, len(dias), int(np.sum(a != b))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rehacer", action="store_true")
    args = parser.parse_args()
    cfg = leer_config()["animacion"]
    seq, par = simular_si_falta(cfg["n"], cfg["procesos"], cfg["frame_cada"], args.rehacer)

    fig, actualizar, cuadros, distintas = construir(seq, par, cfg["procesos"])
    mp4 = DIR / "brote_side_by_side.mp4"
    FuncAnimation(fig, actualizar, frames=cuadros).save(
        mp4, writer=FFMpegWriter(fps=cfg["fps"], bitrate=BITRATE_KBPS), dpi=DPI_MP4)
    gif = DIR / "brote_side_by_side.gif"
    FuncAnimation(fig, actualizar, frames=range(0, cuadros, cfg["gif_cada"])).save(
        gif, writer=PillowWriter(fps=cfg["fps"] // cfg["gif_cada"]), dpi=DPI_GIF)
    actualizar(cuadros - 1)
    fig.savefig(DIR / "ultimo_frame.png", dpi=DPI_MP4)
    for ruta in (mp4, gif):
        print(f"{ruta.name}: {ruta.stat().st_size / 1e6:.1f} MB")
    print(f"celdas distintas en todos los frames: {distintas}")


if __name__ == "__main__":
    main()

"""Arma informe.md (plantilla + números reales) y lo convierte a informe.pdf.

Necesita pandoc >= 3.1 y typst (motor PDF), y comprueba que el PDF tenga
como máximo 4 páginas.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from pypdf import PdfReader  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from comun.modelo import leer_config, parametros_desde_config  # noqa: E402

DIR = Path(__file__).resolve().parent
FIG = DIR / "figuras"
EXP = RAIZ / "experimentos"
MAX_PAGINAS = 4
DPI = 170
# Tamaño de página, letra y márgenes van en el encabezado YAML de plantilla.md.
OPCIONES_PANDOC = ["--pdf-engine=typst"]


def unir_imagenes(rutas: list[Path], destino: Path, alto_pulg: float) -> None:
    """Pone varias figuras PNG lado a lado en una sola imagen."""
    imgs = [mpimg.imread(r) for r in rutas]
    anchos = [i.shape[1] / i.shape[0] for i in imgs]
    fig, ejes = plt.subplots(1, len(imgs), figsize=(alto_pulg * sum(anchos), alto_pulg),
                             gridspec_kw={"width_ratios": anchos})
    for ax, im in zip(ejes, imgs):
        ax.imshow(im)
        ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1, wspace=0.01)
    fig.savefig(destino, dpi=DPI)
    plt.close(fig)


def tabla_scaling(ruta: Path = EXP / "resumen_scaling.csv"
                  ) -> tuple[str, dict[int, dict[str, float]]]:
    with open(ruta, encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    lineas = ["| p | T total (s) | cómputo | comunicación | reducción | S(p) | E(p) "
              "| S vs. sec. |",
              "|--:|--:|--:|--:|--:|--:|--:|--:|"]
    datos = {}
    for r in filas:
        p = int(r["procesos"])
        datos[p] = {k: float(v) for k, v in r.items()}
        s_seq = r.get("speedup_vs_secuencial")
        s_seq_txt = f"{float(s_seq):.2f}" if s_seq else ""
        lineas.append(
            f"| {p} | {float(r['t_total_mediana']):.2f} ± {float(r['t_total_desv']):.2f} "
            f"| {float(r['t_computo_mediana']):.2f} | {float(r['t_comunicacion_mediana']):.2f} "
            f"| {float(r['t_reduccion_mediana']):.2f} | {float(r['speedup']):.2f} "
            f"| {float(r['eficiencia']):.2f} | {s_seq_txt} |")
    amd = json.loads((EXP / "amdahl.json").read_text(encoding="utf-8"))
    if "t_secuencial_mediana" in amd and ruta == EXP / "resumen_scaling.csv":
        lineas.append(f"| sec. | {amd['t_secuencial_mediana']:.2f} ± "
                      f"{amd['t_secuencial_desv']:.2f} | | | | | | 1.00 |")
    return "\n".join(lineas), datos


def contar_tests() -> int:
    salida = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "tests"],
                            cwd=RAIZ, capture_output=True, text=True).stdout
    m = re.search(r"(\d+) tests? collected", salida)
    return int(m.group(1)) if m else 0


def valores() -> dict[str, str]:
    p = parametros_desde_config(leer_config())
    epi = json.loads((RAIZ / "resultados" / "epidemia.json").read_text(encoding="utf-8"))
    hw = json.loads((EXP / "hardware.json").read_text(encoding="utf-8"))
    amd = json.loads((EXP / "amdahl.json").read_text(encoding="utf-8"))
    tabla, sc = tabla_scaling()
    _, sin_yield = tabla_scaling(EXP / "resumen_scaling_sin_yield.csv")
    cm = epi["campo_medio"]
    total = p.n * p.n
    miles = lambda x: f"{x:,}".replace(",", " ")  # noqa: E731
    return {
        "fecha": dt.date.today().isoformat(),
        "focos": str(round(p.frac_infectados * total)),
        "beta": str(p.beta), "gamma": str(p.gamma), "mu": str(p.mu), "semilla": str(p.semilla),
        "r0_teorico": f"{epi['r0_teorico']:.2f}", "r0_empirico": f"{epi['r0_empirico']:.2f}",
        "dias_r0": str(p.dias_r0),
        "pico_ret": f"{100 * cm['pico_reticula']:.1f}", "dia_pico_ret": str(cm["dia_pico_reticula"]),
        "pico_edo": f"{100 * cm['pico_edo']:.1f}", "dia_pico_edo": str(cm["dia_pico_edo"]),
        "pico_inf": miles(epi["pico_infectados"]), "dia_pico": str(epi["dia_pico"]),
        "fallecidos": miles(epi["fallecidos"]), "recuperados": miles(epi["recuperados"]),
        "acumulados": miles(epi["infectados_acumulados"]),
        "ataque": f"{100 * epi['infectados_acumulados'] / total:.1f}",
        "s_final": miles(epi["susceptibles_finales"]), "i_final": miles(epi["infectados_finales"]),
        "n_tests": str(contar_tests()),
        "cpu": hw["cpu"], "fisicos": str(hw["nucleos_fisicos"]),
        "logicos": str(hw["nucleos_logicos"]), "ram": str(hw["ram_gb"]),
        "so": hw["sistema_operativo"].split(" (")[0], "python": hw["python"], "mpi": hw["mpi"],
        "tabla_scaling": tabla,
        "s4": f"{sc[4]['speedup']:.2f}", "e4": f"{sc[4]['eficiencia']:.2f}",
        "s8": f"{sc[8]['speedup']:.2f}", "e8": f"{sc[8]['eficiencia']:.2f}",
        "s8_sin_yield": f"{sin_yield[8]['speedup']:.2f}",
        "t_seq": f"{amd['t_secuencial_mediana']:.2f}",
        "t1": f"{sc[1]['t_total_mediana']:.2f}",
        "s4_seq": f"{sc[4]['speedup_vs_secuencial']:.2f}",
        "s8_seq": f"{sc[8]['speedup_vs_secuencial']:.2f}",
        "n_anim": str(leer_config()["animacion"]["n"]),
        "f_amdahl": f"{amd['fraccion_serial_amdahl']:.3f}",
        "f_fis": f"{amd['fraccion_serial_p_hasta_4']:.3f}",
        "smax": f"{amd['speedup_max_amdahl']:.1f}",
    }


def main() -> None:
    FIG.mkdir(exist_ok=True)
    unir_imagenes([FIG / "campo_medio.png", RAIZ / "visualizacion" / "ultimo_frame.png"],
                  FIG / "campo_y_frame.png", alto_pulg=3.0)
    unir_imagenes([EXP / "speedup.png", EXP / "eficiencia.png", EXP / "desglose.png"],
                  FIG / "scaling.png", alto_pulg=3.0)

    texto = (DIR / "plantilla.md").read_text(encoding="utf-8")
    for clave, valor in valores().items():
        texto = texto.replace(f"«{clave}»", valor)
    faltan = re.findall(r"«(\w+)»", texto)
    if faltan:
        raise ValueError(f"marcadores sin valor: {faltan}")
    md = DIR / "informe.md"
    md.write_text(texto, encoding="utf-8")

    pandoc = shutil.which("pandoc")
    if pandoc is None:
        raise SystemExit("falta pandoc (y typst) para generar el PDF")
    pdf = DIR / "informe.pdf"
    subprocess.run([pandoc, md.name, "-o", pdf.name, *OPCIONES_PANDOC], cwd=DIR, check=True)
    paginas = len(PdfReader(pdf).pages)
    print(f"{pdf} -> {paginas} páginas")
    if paginas > MAX_PAGINAS:
        raise SystemExit(f"el informe tiene {paginas} páginas (máximo {MAX_PAGINAS})")


if __name__ == "__main__":
    main()

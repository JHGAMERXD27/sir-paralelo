# SIR estocástico en retícula — Monte-Carlo secuencial y paralelo (MPI)

Simulación epidemiológica SIR estocástica en una grilla 2-D de **1000 × 1000 personas durante 365 días**, en una versión secuencial y en otra paralela con MPI (bloques 2-D + ghost-cells). Las dos dan **la misma grilla, bit a bit, en cada día y con cualquier número de procesos**, gracias a un RNG basado en contador (splitmix64 de semilla, día y celda).

![animación](visualizacion/brote_side_by_side.gif)

## Resultados

| Métrica (1000 × 1000, β = 0.06, γ = 0.10, μ = 0.005, semilla 42) | Valor |
|---|---|
| Pico de infectados | **27 433** el día **228** |
| Fallecidos totales (día 365) | **32 616** |
| Recuperados (día 365) | 656 801 |
| Infectados acumulados | 706 392 (70.6 %) |
| R0 teórico β·8·⟨s⟩/(γ+μ) | 4.57 |
| R0 empírico (media de R_eff, días 1–10) | 3.13 |

Strong scaling (mediana de 5 repeticiones, AMD Ryzen 5 7235HS de 4 núcleos y 8 hilos, 11.7 GB RAM, Windows 11, Microsoft MPI 10.1):

| p | T total (s) | cómputo | comunicación | reducción | speed-up | eficiencia |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 6.92 ± 0.18 | 6.89 | 0.03 | 0.01 | 1.00 | 1.00 |
| 2 | 4.12 ± 0.32 | 3.98 | 0.03 | 0.19 | 1.68 | 0.84 |
| 4 | 2.97 ± 0.24 | 2.70 | 0.05 | 0.41 | 2.33 | 0.58 |
| 8 | 2.74 ± 0.21 | 1.80 | 0.15 | 1.01 | 2.52 | 0.32 |

Ajuste de Amdahl: fracción serial efectiva f ≈ 0.29. Las causas (solo 4 núcleos físicos, desbalance del frente epidémico y ancho de banda de memoria) se analizan en el [informe](informe/informe.pdf). Sin `MPICH_PROGRESS_SPIN_LIMIT=1`, la espera activa de MS-MPI hacía que p = 8 fuera *más lento* que p = 4 (S = 1.43; ver `experimentos/tiempos_sin_yield.csv`).

| ![speed-up](experimentos/speedup.png) | ![eficiencia](experimentos/eficiencia.png) |
|---|---|

## Estructura

```
sir-paralelo/
  config.yaml          parámetros por defecto (todo configurable por CLI)
  comun/               modelo.py (kernel, RNG por contador, parámetros, R0), io.py
  secuencial/          sir_seq.py
  paralelo/            sir_mpi.py (Create_cart, Isend/Irecv + Create_subarray, Allreduce)
  data/                generar_poblacion.py + matrices .npy (y .csv para 20x20 y 50x50)
  tests/               test_validacion.py (pytest)
  experimentos/        run_scaling.ps1/.sh, tiempos.csv, speedup.png, eficiencia.png,
                       desglose.png, amdahl.json, hardware.json, curvas.py
  visualizacion/       animar.py, brote_side_by_side.mp4 y .gif
  informe/             plantilla.md -> informe.md -> informe.pdf (3 páginas)
  resultados/          estadisticas_diarias.csv de cada corrida, epidemia.json
  run_all.ps1 / run_all.sh / Makefile   comando maestro
```

## Requisitos e instalación

Python 3.11+, un MPI y ffmpeg (para el mp4). Para el PDF: pandoc ≥ 3.1 y typst.

**Windows (MS-MPI)**

1. Instalar [Microsoft MPI](https://learn.microsoft.com/message-passing-interface/microsoft-mpi) (`msmpisetup.exe`). Así `mpiexec` queda en `C:\Program Files\Microsoft MPI\Bin`.
2. Instalar las dependencias y las herramientas:

```powershell
python -m pip install -r requirements.txt
```

```powershell
winget install Gyan.FFmpeg JohnMacFarlane.Pandoc Typst.Typst
```

**Linux (OpenMPI)**

```bash
sudo apt install openmpi-bin libopenmpi-dev ffmpeg pandoc   # typst: https://github.com/typst/typst/releases
python3 -m pip install -r requirements.txt
```

## Reproducir todo

Un solo comando hace todo de cero: datos → tests → corridas → scaling → curvas → animación → informe.

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

En Linux: `make all` (o `bash run_all.sh`).

Paso a paso:

```powershell
python data/generar_poblacion.py --tamanos 20 50 500 1000      # datos sintéticos (semilla 42)
python -m pytest -v tests                                      # validación (22 tests)
python secuencial/sir_seq.py --estado-inicial data/estado_inicial_1000.npy --susceptibilidad data/susceptibilidad_1000.npy --salida resultados/seq1000
mpiexec -n 8 python paralelo/sir_mpi.py --estado-inicial data/estado_inicial_1000.npy --susceptibilidad data/susceptibilidad_1000.npy --salida resultados/mpi8_1000
powershell -ExecutionPolicy Bypass -File experimentos/run_scaling.ps1   # tiempos.csv + gráficas
python experimentos/curvas.py                                  # figuras epidemiológicas
python visualizacion/animar.py --rehacer                       # mp4 + gif
python informe/generar_informe.py                              # informe.pdf
```

Cualquier parámetro se cambia por CLI, por ejemplo `--beta 0.08 --gamma 0.07 --mu 0.01 --dias 200 --semilla 7 --n 500 --sin-susceptibilidad`. Usa `--help` en cada script.

## Datos

`data/generar_poblacion.py` crea, con `numpy.random.default_rng(42)`:

- `estado_inicial_<n>.npy` (int8): todo S, con `round(0.0001·n²)` focos I al azar (mínimo 1);
- `susceptibilidad_<n>.npy` (float32): uniforme en [0.5, 1.5), multiplica a β en cada celda.

Para 20 × 20 y 50 × 50 también se escriben en `.csv`. Son datos sintéticos públicos: cualquiera los regenera idénticos con el mismo comando.

## Modelo

Estados: S = 0, I = 1, R = 2 (recuperado) y D = 3 (fallecido, que cuenta como R). Un susceptible con k vecinos de Moore infectados se contagia con probabilidad P = 1 − (1 − β·s)^k. Un infectado se recupera con probabilidad γ o muere con probabilidad μ (excluyentes). La actualización es síncrona con doble buffer y la frontera es fija.

## Diseño paralelo

```
  malla 4x2 (p=8)            bloque local (h+2) x (w+2)
 +------+------+            g g g g g g g g g   g = ghost (copia del vecino)
 |  P0  |  P1  |  250 filas  g b b b b b b b g   b = borde propio (se envía)
 +------+------+            g b i i i i i b g   i = interior (no usa el halo)
 |  P2  |  P3  |            g b b b b b b b g
 +------+------+            g g g g g g g g g
 |  P4  |  P5  |
 +------+------+            8 vecinos (N, S, E, O + 4 diagonales)
 |  P6  |  P7  |  500 col.  fuera de la grilla: MPI.PROC_NULL
 +------+------+
```

- `MPI.Compute_dims` + `Create_cart` no periódico. Las filas y columnas se reparten con residuo, así que funciona aunque n no sea divisible (probado con 1, 2, 3, 4, 6 y 8 procesos).
- Halo de 1 celda con 8 `Irecv`/`Isend` no bloqueantes. Primero se calcula el interior (solapado con la comunicación), y tras `Waitall` se calculan los bordes. Los tipos derivados `Create_subarray` describen filas, columnas no contiguas y esquinas sin copias manuales.
- Un solo `Allreduce` por día con un vector de 8 enteros: S, I, recuperados, fallecidos, nuevos infectados, nuevas recuperaciones, nuevas muertes e infectados acumulados.
- Tiempos con `MPI.Wtime`, separados en cómputo, comunicación (halos) y reducción, sin contar la E/S. Se reporta el proceso más lento.

## Mapa de la rúbrica

| Punto | Archivos que lo cumplen |
|---|---|
| H1 Secuencial validado (3) | `secuencial/sir_seq.py`, `comun/modelo.py`; tests `test_frente_determinista_un_anillo_por_dia`, `test_conservacion_s_i_r_igual_n[20,50]`, `test_curva_media_contra_campo_medio`, `test_frontera_fija_...`; figura `informe/figuras/campo_medio.png` |
| H2 Bloques y ghost-cells (6) | `paralelo/sir_mpi.py` (Compute_dims, Create_cart, Isend/Irecv, Create_subarray, solape interior/borde); diagrama arriba y en el informe; tests `test_paralelo_identico_50x50_cada_dia[1,2,4,8,3,6]`, `test_paralelo_identico_1000x1000_dia_365[1,2,4,8]`, `test_reparto_con_residuo` |
| H3 Reducción, acumulados y R0 (3) | `Allreduce` de un vector en `paralelo/sir_mpi.py`; `r_efectivo`, `r0_teorico`, `r0_empirico` en `comun/modelo.py`; `resultados/seq1000/estadisticas_diarias.csv` = `resultados/mpi8_1000/estadisticas_diarias.csv` (tests comparan el CSV byte a byte) |
| H4 Strong scaling (4) | `experimentos/run_scaling.ps1/.sh`, `tiempos.csv`, `resumen_scaling.csv`, `speedup.png`, `eficiencia.png`, `desglose.png`, `amdahl.json`, `hardware.json` |
| H5 Animación (2) | `visualizacion/animar.py`, `brote_side_by_side.mp4` (3.3 MB), `brote_side_by_side.gif`: secuencial, paralelo (8 procesos) con fronteras de bloques, diferencia celda a celda (= 0) y mini-curva |
| H6 README e informe (2) | este `README.md`, `informe/informe.pdf` (3 páginas, 6 secciones), `run_all.ps1`, `run_all.sh`, `Makefile` |

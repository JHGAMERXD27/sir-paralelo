# Stochastic lattice SIR: sequential and parallel (MPI) Monte-Carlo

This project simulates a stochastic SIR epidemic on a 2-D grid of 1000 × 1000 people over 365 days. A sequential version and an MPI version (2-D blocks with ghost cells) produce exactly the same grid, bit for bit, on every day and with any number of processes. They can, because every random number comes from a counter-based RNG: splitmix64 applied to the seed, the day and the cell index, with no shared generator state.

![animation](visualizacion/brote_side_by_side.gif)

## Results

| Metric (1000 × 1000, β = 0.06, γ = 0.10, μ = 0.005, seed 42) | Value |
|---|---|
| Infection peak | 27,433 on day 228 |
| Total deaths (day 365) | 32,616 |
| Recovered (day 365) | 656,801 |
| Cumulative infected | 706,392 (70.6 %) |
| Theoretical R0 β·8·⟨s⟩/(γ+μ) | 4.57 |
| Empirical R0 (approximation: mean R_eff over days 1 to 10) | 3.13 |

Strong scaling, median of 5 repetitions on an AMD Ryzen 5 7235HS with 11.7 GB RAM, Windows 11 and Microsoft MPI 10.1. The CPU has 4 physical cores and 8 logical processors (SMT), so 8 MPI processes do not get 8 full cores.

The speed-up column uses the MPI version run with one process as the baseline (T1 = 5.67 s). The last column uses the standalone sequential program, `sir_seq.py`, timed in the same 5 repetitions (5.48 s). Other applications were closed during the measurement.

| p | total T (s) | compute | communication | reduction | speed-up | efficiency | speed-up vs. sequential |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 5.67 ± 0.17 | 5.64 | 0.02 | 0.01 | 1.00 | 1.00 | 0.97 |
| 2 | 3.35 ± 0.19 | 3.26 | 0.02 | 0.12 | 1.69 | 0.85 | 1.64 |
| 4 | 2.58 ± 0.05 | 2.32 | 0.04 | 0.58 | 2.19 | 0.55 | 2.12 |
| 8 | 2.16 ± 0.12 | 1.45 | 0.11 | 0.79 | 2.62 | 0.33 | 2.53 |
| sequential | 5.48 ± 0.54 | | | | | | 1.00 |

An Amdahl fit gives an effective serial fraction of f ≈ 0.29. The [report](informe/informe.pdf), written in Spanish, explains why the speed-up stays below ideal. The CPU has only 4 physical cores, the epidemic front leaves some blocks with much more work than others, and the kernel is limited by memory bandwidth.

With MS-MPI's default settings, processes waiting in `Waitall` or `Allreduce` spin on the CPU and slow down the process sharing their core, so p = 8 ran slower than p = 4 (S = 1.43). Setting `MPICH_PROGRESS_SPIN_LIMIT=1` fixed it. The earlier timings are in `experimentos/tiempos_sin_yield.csv`.

| ![speed-up](experimentos/speedup.png) | ![efficiency](experimentos/eficiencia.png) |
|---|---|

## Layout

Folder and file names are in Spanish because they follow the structure set in the assignment.

```
sir-paralelo/
  config.yaml          default parameters (all of them can be overridden from the CLI)
  comun/               modelo.py (kernel, counter-based RNG, parameters, R0), io.py
  secuencial/          sir_seq.py — sequential version
  paralelo/            sir_mpi.py — MPI version (Create_cart, Isend/Irecv + Create_subarray, Allreduce)
  data/                generar_poblacion.py + .npy matrices (.csv too for 20x20 and 50x50)
  tests/               test_validacion.py (pytest)
  experimentos/        run_scaling.ps1/.sh, tiempos.csv, speedup.png, eficiencia.png,
                       desglose.png, amdahl.json, hardware.json, curvas.py
  visualizacion/       animar.py, brote_side_by_side.mp4 and .gif
  informe/             plantilla.md -> informe.md -> informe.pdf (report, 3 pages)
  resultados/          estadisticas_diarias.csv for each run, epidemia.json
  run_all.ps1 / run_all.sh / Makefile   master command
```

## Requirements and installation

You need Python 3.11+, an MPI implementation and ffmpeg for the mp4. Building the PDF report also needs pandoc 3.1 or later and typst.

### Windows (MS-MPI)

1. Install [Microsoft MPI](https://learn.microsoft.com/message-passing-interface/microsoft-mpi) (`msmpisetup.exe`), which puts `mpiexec` in `C:\Program Files\Microsoft MPI\Bin`.
2. Install the Python packages and the tools:

```powershell
python -m pip install -r requirements.txt
```

```powershell
winget install Gyan.FFmpeg JohnMacFarlane.Pandoc Typst.Typst
```

### Linux (OpenMPI)

```bash
sudo apt install openmpi-bin libopenmpi-dev ffmpeg pandoc   # typst: https://github.com/typst/typst/releases
python3 -m pip install -r requirements.txt
```

## Reproducing everything

One command rebuilds the whole project from scratch, in this order: data, tests, runs, scaling, curves, animation and report.

```powershell
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

On Linux, run `make all` (or `bash run_all.sh`).

The same steps one at a time:

```powershell
python data/generar_poblacion.py --tamanos 20 50 500 1000      # synthetic data (seed 42)
python -m pytest -v tests                                      # validation (22 tests)
python secuencial/sir_seq.py --estado-inicial data/estado_inicial_1000.npy --susceptibilidad data/susceptibilidad_1000.npy --salida resultados/seq1000
mpiexec -n 8 python paralelo/sir_mpi.py --estado-inicial data/estado_inicial_1000.npy --susceptibilidad data/susceptibilidad_1000.npy --salida resultados/mpi8_1000
powershell -ExecutionPolicy Bypass -File experimentos/run_scaling.ps1   # tiempos.csv + plots
python experimentos/curvas.py                                  # epidemiological figures
python visualizacion/animar.py --rehacer                       # mp4 + gif
python informe/generar_informe.py                              # informe.pdf
```

Any parameter can be changed from the command line, for example `--beta 0.08 --gamma 0.07 --mu 0.01 --dias 200 --semilla 7 --n 500 --sin-susceptibilidad`. Each script lists its options with `--help`.

## Data

`data/generar_poblacion.py` uses `numpy.random.default_rng(42)` to create two files per grid size:

- `estado_inicial_<n>.npy` (int8): every cell starts as S, except `round(0.0001·n²)` randomly placed infected cells (at least 1);
- `susceptibilidad_<n>.npy` (float32): a per-cell factor drawn uniformly from [0.5, 1.5) that multiplies β.

The 20 × 20 and 50 × 50 matrices are also saved as `.csv`. They are synthetic random matrices generated with fixed seeds, not real population data from a public source, and running the same command regenerates identical files.

## Model

Each cell is in one of four states: S = 0, I = 1, R = 2 (recovered) or D = 3 (dead, treated like R).

- A susceptible cell with k infected Moore neighbours becomes infected with probability P = 1 − (1 − β·s)^k.
- An infected cell recovers with probability γ or dies with probability μ, never both on the same day.
- All cells update at once from the previous day's state (double buffer). The boundary is fixed, so no infection enters from outside the grid.

## Parallel design

```
  4x2 mesh (p=8)             local block (h+2) x (w+2)
 +------+------+            g g g g g g g g g   g = ghost (copy from neighbour)
 |  P0  |  P1  |  250 rows   g b b b b b b b g   b = own border (sent)
 +------+------+            g b i i i i i b g   i = interior (does not need the halo)
 |  P2  |  P3  |            g b b b b b b b g
 +------+------+            g g g g g g g g g
 |  P4  |  P5  |
 +------+------+            8 neighbours (N, S, E, W + 4 diagonals)
 |  P6  |  P7  |  500 cols  outside the grid: MPI.PROC_NULL
 +------+------+
```

`MPI.Compute_dims` and a non-periodic `Create_cart` lay the processes out in a 2-D mesh. Rows and columns are split so that the first blocks take one extra row or column when n does not divide evenly; the tests run it with 1, 2, 3, 4, 6 and 8 processes.

Each block keeps a 1-cell halo, exchanged every day with 8 non-blocking `Irecv`/`Isend` calls. The interior is computed while those messages travel, and the border after `Waitall`. `Create_subarray` derived datatypes describe the rows, the non-contiguous columns and the corners, so nothing is copied by hand.

Once a day, every process sends an 8-integer vector through a single `Allreduce`: S, I, recovered, dead, new infections, new recoveries, new deaths and cumulative infected.

Times are measured with `MPI.Wtime` and split into compute, communication (halos) and reduction, leaving out I/O. Each phase reports the slowest process.

## Rubric map

| Item | Files |
|---|---|
| H1 Validated sequential code (3) | `secuencial/sir_seq.py` and `comun/modelo.py`. Tests: `test_frente_determinista_un_anillo_por_dia`, `test_conservacion_s_i_r_igual_n[20,50]`, `test_curva_media_contra_campo_medio`, `test_frontera_fija_...`. Figure: `informe/figuras/campo_medio.png` |
| H2 Blocks and ghost cells (6) | `paralelo/sir_mpi.py` (Compute_dims, Create_cart, Isend/Irecv, Create_subarray, interior/border overlap) and the diagram above and in the report. Tests: `test_paralelo_identico_50x50_cada_dia[1,2,4,8,3,6]`, `test_paralelo_identico_1000x1000_dia_365[1,2,4,8]`, `test_reparto_con_residuo` |
| H3 Reduction, cumulative counts and R0 (3) | Single-vector `Allreduce` in `paralelo/sir_mpi.py`; `r_efectivo`, `r0_teorico` and `r0_empirico` in `comun/modelo.py`. `resultados/seq1000/estadisticas_diarias.csv` and `resultados/mpi8_1000/estadisticas_diarias.csv` are identical, and the tests compare them byte by byte |
| H4 Strong scaling (4) | `experimentos/`: `run_scaling.ps1/.sh`, `tiempos.csv`, `tiempos_secuencial.csv`, `resumen_scaling.csv`, `speedup.png`, `eficiencia.png`, `desglose.png`, `amdahl.json`, `hardware.json` |
| H5 Animation (2) | `visualizacion/animar.py`, `brote_side_by_side.mp4` (3.3 MB) and `brote_side_by_side.gif`, on a 500 × 500 grid so the video stays small. Panels: sequential, parallel (8 processes) with block borders, cell-by-cell difference (always 0), and a small SIR curve |
| H6 README and report (2) | this `README.md`, `informe/informe.pdf` (3 pages, 6 sections), `run_all.ps1`, `run_all.sh`, `Makefile` |

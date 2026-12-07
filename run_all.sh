#!/usr/bin/env bash
# Reproduce todo el proyecto desde cero (Linux + OpenMPI).
# Uso:  bash run_all.sh      (o: make all)
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
DATOS=(--estado-inicial data/estado_inicial_1000.npy --susceptibilidad data/susceptibilidad_1000.npy)
paso() { printf '\n=== %s ===\n' "$1"; }

paso "1. Datos sintéticos"
"$PYTHON" data/generar_poblacion.py --tamanos 20 50 500 1000

paso "2. Tests (pytest)"
"$PYTHON" -m pytest -v tests | tee resultados_tests.txt

paso "3. Corridas 1000x1000: secuencial y paralela (8 procesos)"
"$PYTHON" secuencial/sir_seq.py "${DATOS[@]}" --salida resultados/seq1000
mpiexec --oversubscribe -n 8 "$PYTHON" paralelo/sir_mpi.py "${DATOS[@]}" --salida resultados/mpi8_1000
cmp resultados/seq1000/estadisticas_diarias.csv resultados/mpi8_1000/estadisticas_diarias.csv
echo "estadisticas_diarias.csv idéntico en secuencial y paralelo"

paso "4. Strong scaling"
PYTHON="$PYTHON" bash experimentos/run_scaling.sh

paso "5. Curvas epidemiológicas y campo medio"
"$PYTHON" experimentos/curvas.py

paso "6. Animación lado a lado"
"$PYTHON" visualizacion/animar.py --rehacer

paso "7. Informe PDF"
"$PYTHON" informe/generar_informe.py

paso "Listo"

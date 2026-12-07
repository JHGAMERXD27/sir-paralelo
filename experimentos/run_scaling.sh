#!/usr/bin/env bash
# Strong scaling: 1000x1000, 365 días, 1/2/4/8 procesos, 5 repeticiones.
# Uso (desde la raíz del repo):  bash experimentos/run_scaling.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PROCESOS="${PROCESOS:-1 2 4 8}"
REPETICIONES="${REPETICIONES:-5}"
N="${N:-1000}"
PYTHON="${PYTHON:-python3}"
CSV=experimentos/tiempos.csv
rm -f "$CSV"

for r in $(seq 1 "$REPETICIONES"); do
  for p in $PROCESOS; do
    echo "p=$p repeticion=$r"
    # --oversubscribe permite 8 procesos aunque haya menos núcleos (OpenMPI)
    mpiexec --oversubscribe -n "$p" "$PYTHON" paralelo/sir_mpi.py --n "$N" \
      --estado-inicial "data/estado_inicial_$N.npy" \
      --susceptibilidad "data/susceptibilidad_$N.npy" \
      --solo-tiempos --tiempos "$CSV" --repeticion "$r" > /dev/null
  done
done
"$PYTHON" experimentos/hardware.py
"$PYTHON" experimentos/graficar_scaling.py

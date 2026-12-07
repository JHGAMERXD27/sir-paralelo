# Reproduce todo el proyecto desde cero (Windows + MS-MPI).
# Uso:  powershell -ExecutionPolicy Bypass -File run_all.ps1
param([string]$Python = "python")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Paso([string]$texto) { Write-Host "`n=== $texto ===" -ForegroundColor Cyan }
function Revisar([string]$que) { if ($LASTEXITCODE -ne 0) { throw "falló: $que" } }

$datos1000 = @("--estado-inicial", "data/estado_inicial_1000.npy",
               "--susceptibilidad", "data/susceptibilidad_1000.npy")

Paso "1. Datos sintéticos"
& $Python data/generar_poblacion.py --tamanos 20 50 500 1000; Revisar "datos"

Paso "2. Tests (pytest)"
& $Python -m pytest -v tests | Tee-Object -FilePath resultados_tests.txt; Revisar "tests"

Paso "3. Corridas 1000x1000: secuencial y paralela (8 procesos)"
& $Python secuencial/sir_seq.py @datos1000 --salida resultados/seq1000; Revisar "secuencial"
mpiexec -n 8 $Python paralelo/sir_mpi.py @datos1000 --salida resultados/mpi8_1000; Revisar "mpi"
fc.exe /b resultados\seq1000\estadisticas_diarias.csv resultados\mpi8_1000\estadisticas_diarias.csv | Out-Null
Revisar "los CSV secuencial y paralelo deben ser idénticos"
Write-Host "estadisticas_diarias.csv idéntico en secuencial y paralelo"

Paso "4. Strong scaling (1, 2, 4, 8 procesos x 5 repeticiones)"
powershell -ExecutionPolicy Bypass -File experimentos/run_scaling.ps1 -Python $Python; Revisar "scaling"

Paso "5. Curvas epidemiológicas y campo medio"
& $Python experimentos/curvas.py; Revisar "curvas"

Paso "6. Animación lado a lado"
& $Python visualizacion/animar.py --rehacer; Revisar "animación"

Paso "7. Informe PDF"
& $Python informe/generar_informe.py; Revisar "informe"

Paso "Listo"

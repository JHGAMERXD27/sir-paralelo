# Strong scaling: 1000x1000, 365 días, 1/2/4/8 procesos, 5 repeticiones.
# Uso (desde la raíz del repo):  powershell -ExecutionPolicy Bypass -File experimentos/run_scaling.ps1
param(
    [int[]]$Procesos = @(1, 2, 4, 8),
    [int]$Repeticiones = 5,
    [int]$N = 1000,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
$raiz = Split-Path -Parent $PSScriptRoot
Set-Location $raiz
$csv = "experimentos/tiempos.csv"
if (Test-Path $csv) { Remove-Item $csv }

foreach ($r in 1..$Repeticiones) {          # repetición por fuera: reparte el ruido entre p
    foreach ($p in $Procesos) {
        Write-Host "p=$p repeticion=$r"
        mpiexec -n $p $Python paralelo/sir_mpi.py --n $N `
            --estado-inicial "data/estado_inicial_$N.npy" `
            --susceptibilidad "data/susceptibilidad_$N.npy" `
            --solo-tiempos --tiempos $csv --repeticion $r | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "falló mpiexec con p=$p" }
    }
}
& $Python experimentos/hardware.py
& $Python experimentos/graficar_scaling.py

---
title: "Simulación SIR estocástica en retícula: Monte-Carlo paralelo con MPI"
subtitle: "Grilla 1000 × 1000, 365 días, descomposición 2-D con ghost-cells"
date: "2026-12-07"
lang: es
papersize: a4
fontsize: 9.5pt
margin:
  x: 1.6cm
  y: 1.4cm
---

# 1. Introducción

Una simulación Monte-Carlo de epidemias repite un proceso de contagio aleatorio para estimar el rango de resultados posibles: pico de infectados, duración, muertes y R0. Aquí simulamos 10⁶ personas (una por celda de una grilla 1000 × 1000) durante 365 días con un SIR estocástico en el que solo se contagian los vecinos. Comparamos una versión secuencial de referencia con una versión MPI de bloques con ghost-cells. Las dos dan **la misma grilla, bit a bit, cada día y con cualquier número de procesos**, y medimos su strong scaling con 1, 2, 4 y 8 procesos. Todo sale de `run_all.ps1` (o `make all`) a partir de datos sintéticos con semilla fija, que se regeneran con `data/generar_poblacion.py`: los estados iniciales (int8) tienen 100 focos al azar (0.01 %), y la susceptibilidad por celda es uniforme en [0.5, 1.5) y multiplica a β.

# 2. Modelo matemático

Cada celda está en S = 0, I = 1, R = 2 (recuperado) o D = 3 (fallecido, que cuenta como removido). Cada día, de forma síncrona (doble buffer: el día t+1 se calcula solo con el día t):

- un susceptible con $k$ vecinos de Moore infectados ($0 \le k \le 8$) se infecta con probabilidad $P = 1 - (1 - \beta s_{ij})^{k}$, donde $s_{ij}$ es su susceptibilidad;
- un infectado se recupera con probabilidad $\gamma$ o muere con probabilidad $\mu$ (excluyentes: con un solo uniforme $u$, recupera si $u<\gamma$ y muere si $\gamma \le u < \gamma+\mu$);
- frontera fija: fuera de la grilla no hay infectados.

Parámetros: β = 0.06, γ = 0.1, μ = 0.005, semilla 42. Si la población estuviera bien mezclada, con $\langle k\rangle = 8$ contactos, el modelo tendería al SIR de campo medio

$$\frac{dS}{dt} = -\frac{\beta' S I}{N},\quad \frac{dI}{dt} = \frac{\beta' S I}{N} - (\gamma+\mu) I,\quad \frac{dR}{dt} = \gamma I,\quad \frac{dD}{dt} = \mu I,$$

con $\beta' = \beta\langle k\rangle\langle s\rangle$ (para β pequeño, $1-(1-\beta)^k \approx k\beta$). De ahí sale $R_0 \approx \beta\langle k\rangle\langle s\rangle/(\gamma+\mu) =$ **4.57**. Medimos $R_\text{eff}(t) = \text{nuevos}(t)/I(t-1)\cdot 1/(\gamma+\mu)$, y el R0 empírico es su media en los días 1–10 (con S ≈ N): **3.13**. Es menor que el teórico porque en la retícula los infectados forman cúmulos y sus vecinos ya están infectados o removidos (saturación local). La figura 2 (izquierda) lo confirma: la curva media de I en 50 × 50 (8 semillas) tiene un pico de 15.4 % el día 31, contra 45.1 % el día 16 en la EDO. Es más bajo y más tardío, como se espera de un contagio local.

# 3. Diseño paralelo

**Descomposición.** `MPI.Compute_dims(p, 2)` y `Create_cart` (no periódico) dan una malla de procesos (8 → 4 × 2). Cada eje se reparte con residuo: los primeros $n \bmod d$ trozos llevan una fila o columna más, así que funciona aunque 1000 no sea divisible (se prueba también con 3 y 6 procesos). Cada proceso guarda su bloque con **halo de 1 celda**:

```
  malla 4x2 (p=8)            bloque local (h+2) x (w+2)
 +------+------+            g g g g g g g g g   g = ghost (copia del vecino)
 |  P0  |  P1  |  250 filas  g b b b b b b b g   b = borde propio (se envía)
 +------+------+            g b i i i i i b g   i = interior (no usa el halo)
 |  P2  |  P3  |            g b i i i i i b g
 +------+------+            g b b b b b b b g
 |  P4  |  P5  |            g g g g g g g g g
 +------+------+
 |  P6  |  P7  |  500 col.  8 vecinos: N, S, E, O y 4 diagonales (Moore)
 +------+------+            fuera de la grilla: MPI.PROC_NULL (frontera fija)
```

**Ghost-cells.** Cada día se postean 8 `Irecv` y 8 `Isend` no bloqueantes (las 4 esquinas son necesarias para la vecindad de Moore). Mientras viajan los mensajes se calcula el **interior**, que no depende del halo; después de `Waitall` se calculan las 4 franjas del **borde**. Las filas, columnas (no contiguas) y esquinas se describen con tipos derivados `Create_subarray` sobre el mismo buffer con halo. Así no hay copias manuales y sirven para los dos buffers del doble buffer.

**RNG por contador.** El uniforme de la celda $(i,j)$ el día $t$ es $u = \text{mix}_{64}\big((i\,n + j)\,\varphi + h(\text{semilla}, t)\big) / 2^{64}$ (finalizador splitmix64, contador de Weyl con $\varphi$ = razón áurea y 53 bits de mantisa), vectorizado en NumPy con uint64. No tiene estado compartido, así que no depende del reparto. Además el kernel solo usa +, −, × y comparaciones IEEE: $q^k$ se calcula con multiplicaciones, no con `pow`. Eso garantiza la igualdad bit a bit.

**Reducción.** Por día, cada proceso arma un vector int64 con S, I, recuperados, fallecidos, nuevos infectados, nuevas recuperaciones, nuevas muertes e infectados acumulados, y hace **un solo `Allreduce`**. La raíz escribe `estadisticas_diarias.csv`, idéntico byte a byte al secuencial (test de pytest).

**Complejidad.** Por día, el cómputo es $O(n^2/p)$ y la comunicación $O(n/\sqrt{p})$ (perímetro del bloque, 8 mensajes), más $O(\log p)$ del `Allreduce`. La razón comunicación/cómputo $\sim \sqrt{p}/n$ es pequeña para n = 1000.

# 4. Resultados

![Curvas S, I, R y fallecidos de la corrida 1000 × 1000 (idénticas en secuencial y paralelo) y R_eff(t).](figuras/curvas_epidemicas.png){width=100%}

Caso completo: pico de **27 433 infectados el día 228**, **32 616 fallecidos** y 656 801 recuperados; 706 392 personas se infectaron alguna vez (70.6 % de la población). Al día 365 quedan 293 608 susceptibles y 16 975 infectados: el frente aún no ha cubierto toda la grilla. Los tests (`tests/test_validacion.py`, 22 tests) verifican: el frente determinista (β = 1, γ = μ = 0) avanza exactamente un anillo de Chebyshev por día; S+I+R = N en cada día; la comparación con la EDO; y la igualdad paralela con 1, 2, 3, 4, 6 y 8 procesos en todos los días de 50 × 50 y en el día 365 de 1000 × 1000, junto con el CSV.

![Izquierda: retícula 50 × 50 contra campo medio. Derecha: último frame de la animación (secuencial, paralelo con fronteras de bloques y diferencia = 0).](figuras/campo_y_frame.png){width=100%}

**Hardware:** AMD Ryzen 5 7235HS (4 núcleos físicos, 8 lógicos), 11.7 GB RAM, Windows 11, Python 3.11.5, Microsoft MPI 10.1.12498.18. Mediana de 5 repeticiones, `MPI.Wtime`, tiempo del proceso más lento, sin E/S:

| p | T total (s) | cómputo | comunicación | reducción | S(p) | E(p) |
|--:|--:|--:|--:|--:|--:|--:|
| 1 | 6.92 ± 0.18 | 6.89 | 0.03 | 0.01 | 1.00 | 1.00 |
| 2 | 4.12 ± 0.32 | 3.98 | 0.03 | 0.19 | 1.68 | 0.84 |
| 4 | 2.97 ± 0.24 | 2.70 | 0.05 | 0.41 | 2.33 | 0.58 |
| 8 | 2.74 ± 0.21 | 1.80 | 0.15 | 1.01 | 2.52 | 0.32 |

![Speed-up contra el ideal y Amdahl, eficiencia y desglose del tiempo por fase.](figuras/scaling.png){width=100%}

# 5. Análisis

El speed-up no es ideal, y lo explicamos sin esconderlo. (1) **Hardware:** la CPU tiene 4 núcleos físicos. Con 8 procesos, dos comparten cada núcleo por SMT y compiten por las mismas unidades vectoriales, que son las que usa NumPy, así que no se puede esperar mucho más de ~4×. Con p = 8 el speed-up es 2.52 y la eficiencia baja a 0.32. Un hallazgo: con la configuración por defecto de MS-MPI, el proceso que espera en `Waitall`/`Allreduce` hace espera activa y le roba el núcleo a su hermano SMT. Así, p = 8 daba S = 1.43, *peor* que p = 4 (`experimentos/tiempos_sin_yield.csv`). Con `MPICH_PROGRESS_SPIN_LIMIT=1`, que cede la CPU al esperar (en OpenMPI, `mpi_yield_when_idle`), sube a 2.52. (2) **Desbalance de carga:** el trabajo de cada bloque depende de cuántos susceptibles con vecinos infectados y cuántos infectados tiene, y eso cambia con la epidemia (focos aleatorios). El proceso con el frente más activo marca el ritmo y los demás esperan en el `Allreduce`. Por eso la columna de reducción crece con p: es sobre todo espera, no costo de la red. (3) **Ancho de banda de memoria:** el kernel hace pocas operaciones por byte, así que varios procesos saturan la memoria compartida. (4) **Comunicación:** los halos son pequeños (O(n/√p)) y se solapan con el interior, así que pesan poco. El ajuste de Amdahl da una fracción serial efectiva **f = 0.288** (solo p ≤ 4: f = 0.234), lo que limita el speed-up a ~3.5×. Esa f no es código serial real: resume el desbalance, la sincronización diaria y la saturación de memoria y de núcleos.

# 6. Conclusiones y trabajo futuro

La versión MPI reproduce exactamente la secuencial gracias al RNG por contador y a un kernel sin funciones trascendentes, lo que permite validar la paralelización celda por celda (también se ve en la animación `visualizacion/brote_side_by_side.mp4`). El esquema de bloques con halo de Moore, `Isend`/`Irecv` solapados y una sola reducción por día escala bien hasta los núcleos físicos (S(4) = 2.33, E = 0.58). Trabajo futuro: balance de carga dinámico (bloques más finos o reparto según el frente), un kernel compilado con Numba o C para subir la intensidad aritmética, MPI+hilos para aprovechar SMT, correr en un clúster con más núcleos y lotes Monte-Carlo de muchas semillas para dar intervalos de confianza del pico y de las muertes.

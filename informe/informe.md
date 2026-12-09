---
title: "Simulación SIR estocástica en retícula: Monte-Carlo paralelo con MPI"
subtitle: "Grilla 1000 × 1000, 365 días, descomposición 2-D con ghost-cells"
date: "2026-12-08"
lang: es
papersize: a4
fontsize: 9.5pt
margin:
  x: 1.6cm
  y: 1.4cm
---

# 1. Introducción

Una simulación Monte-Carlo de epidemias repite un proceso de contagio aleatorio muchas veces para estimar qué resultados son posibles: el pico de infectados, la duración, las muertes y R0. Aquí simulamos 10⁶ personas, una por celda de una grilla 1000 × 1000, durante 365 días, con un SIR estocástico en el que cada persona solo puede contagiar a sus vecinos. Comparamos una versión secuencial de referencia con una versión MPI de bloques con ghost-cells; las dos producen la misma grilla, bit a bit, cada día y con cualquier número de procesos. Medimos el strong scaling con 1, 2, 4 y 8 procesos. Todos los resultados salen de `run_all.ps1` (o `make all`). Los datos no son una población real ni vienen de una fuente pública: son matrices sintéticas aleatorias, generadas con semillas fijas por `data/generar_poblacion.py`, que cualquiera puede regenerar idénticas. El estado inicial (int8) tiene 100 focos al azar (0.01 % de la población) y cada celda tiene una susceptibilidad uniforme en [0.5, 1.5) que multiplica a β.

# 2. Modelo matemático

Cada celda está en S = 0, I = 1, R = 2 (recuperado) o D = 3 (fallecido, que cuenta como removido). Todas las celdas se actualizan a la vez: el día t+1 se calcula solo con el día t, usando dos buffers. Cada día:

- un susceptible con $k$ vecinos de Moore infectados ($0 \le k \le 8$) se infecta con probabilidad $P = 1 - (1 - \beta s_{ij})^{k}$, donde $s_{ij}$ es su susceptibilidad;
- un infectado se recupera con probabilidad $\gamma$ o muere con probabilidad $\mu$, nunca las dos cosas. Con un solo uniforme $u$, se recupera si $u<\gamma$ y muere si $\gamma \le u < \gamma+\mu$;
- la frontera es fija: fuera de la grilla no hay infectados.

Los parámetros son β = 0.06, γ = 0.1, μ = 0.005 y semilla 42. Si la población estuviera bien mezclada, con $\langle k\rangle = 8$ contactos, el modelo tendería al SIR de campo medio

$$\frac{dS}{dt} = -\frac{\beta' S I}{N},\quad \frac{dI}{dt} = \frac{\beta' S I}{N} - (\gamma+\mu) I,\quad \frac{dR}{dt} = \gamma I,\quad \frac{dD}{dt} = \mu I,$$

con $\beta' = \beta\langle k\rangle\langle s\rangle$, porque para β pequeño $1-(1-\beta)^k \approx k\beta$. De ahí sale $R_0 \approx \beta\langle k\rangle\langle s\rangle/(\gamma+\mu) =$ 4.57. Medimos $R_\text{eff}(t) = \text{nuevos}(t)/I(t-1)\cdot 1/(\gamma+\mu)$ y estimamos R0 con la media de $R_\text{eff}$ en los días 1 a 10, cuando todavía S ≈ N. Ese «R0 empírico» es una aproximación, no una medición directa de R0, y da 3.13. Sale menor que el teórico porque en la retícula los infectados forman cúmulos y muchos de sus vecinos ya están infectados o removidos. La figura 2 (izquierda) muestra el mismo efecto: en 50 × 50, la curva media de I de 8 semillas llega a un pico de 15.4 % el día 31, mientras que la EDO llega a 45.1 % el día 16.

# 3. Diseño paralelo

`MPI.Compute_dims(p, 2)` y `Create_cart` (no periódico) organizan los procesos en una malla; con 8 procesos queda de 4 × 2. Cada eje se reparte con residuo: los primeros $n \bmod d$ trozos llevan una fila o columna más, así que el programa funciona aunque 1000 no sea divisible entre el número de bloques (también se prueba con 3 y 6 procesos). Cada proceso guarda su bloque con un halo de 1 celda:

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

Cada día, cada proceso postea 8 `Irecv` y 8 `Isend` no bloqueantes; hacen falta también las 4 esquinas porque la vecindad de Moore incluye las diagonales. Mientras viajan los mensajes se calcula el interior del bloque, que no depende del halo, y después de `Waitall` se calculan las 4 franjas del borde. Las filas, las columnas (no contiguas) y las esquinas se describen con tipos derivados `Create_subarray` sobre el buffer con halo, así que MPI lee y escribe directamente ahí sin copias manuales, y los mismos tipos sirven para los dos buffers.

El uniforme de la celda $(i,j)$ el día $t$ es $u = \text{mix}_{64}\big((i\,n + j)\,\varphi + h(\text{semilla}, t)\big) / 2^{64}$: el finalizador de splitmix64 aplicado a un contador de Weyl, con $\varphi$ la razón áurea y 53 bits de mantisa, vectorizado en NumPy con uint64. Como este RNG no guarda estado, el número de cada celda no depende de cómo se reparta la grilla. Además, el kernel solo usa sumas, restas, productos y comparaciones IEEE ($q^k$ se calcula multiplicando, sin `pow`), y con eso la versión paralela da exactamente los mismos bits que la secuencial.

Cada día, cada proceso arma un vector int64 con S, I, recuperados, fallecidos, nuevos infectados, nuevas recuperaciones, nuevas muertes e infectados acumulados, y todos se suman con un solo `Allreduce`. La raíz escribe `estadisticas_diarias.csv`, y un test de pytest comprueba que es idéntico byte a byte al de la versión secuencial.

Por día, el cómputo cuesta $O(n^2/p)$ y la comunicación $O(n/\sqrt{p})$ (el perímetro del bloque, en 8 mensajes), más $O(\log p)$ del `Allreduce`. La razón comunicación/cómputo es del orden de $\sqrt{p}/n$, pequeña para n = 1000.

# 4. Resultados

![Curvas S, I, R y fallecidos de la corrida 1000 × 1000 (idénticas en secuencial y paralelo) y R_eff(t).](figuras/curvas_epidemicas.png){width=100%}

En el caso completo, el pico es de 27 433 infectados el día 228. Al final hay 32 616 fallecidos y 656 801 recuperados, y 706 392 personas se infectaron alguna vez (70.6 % de la población). Al día 365 todavía quedan 293 608 susceptibles y 16 975 infectados, porque el frente no ha llegado a toda la grilla. Los 22 tests de `tests/test_validacion.py` comprueban que el frente determinista (β = 1, γ = μ = 0) avanza exactamente un anillo de Chebyshev por día, que S+I+R = N todos los días y que la retícula se compara con la EDO como se espera. También comprueban que la versión paralela con 1, 2, 3, 4, 6 y 8 procesos da la misma grilla en todos los días del caso 50 × 50 y en el día 365 del caso 1000 × 1000, y el mismo CSV.

![Izquierda: retícula 50 × 50 contra campo medio. Derecha: último frame de la animación, hecha sobre una grilla 500 × 500 para que el video pese poco (secuencial, paralelo con 8 procesos y sus fronteras de bloques, y diferencia = 0).](figuras/campo_y_frame.png){width=100%}

Medimos en un AMD Ryzen 5 7235HS con 11.7 GB de RAM, Windows 11, Python 3.11.5 y Microsoft MPI 10.1.12498.18. Esa CPU tiene 4 núcleos físicos y 8 procesadores lógicos (SMT), así que 8 procesos MPI no equivalen a 8 núcleos: a partir de p = 5 dos procesos comparten un núcleo. La tabla da la mediana de 5 repeticiones, tomada en el proceso más lento y sin contar la E/S. $S(p) = T_1/T_p$ usa como referencia la versión MPI con un proceso ($T_1$ = 5.67 s); la última columna usa en cambio la versión secuencial independiente, `sir_seq.py`, cronometrada en las mismas 5 repeticiones ($T_\text{sec}$ = 5.48 s). Las dos referencias casi coinciden porque con p = 1 no hay vecinos y MPI no añade trabajo. La medición se hizo con las demás aplicaciones cerradas.

| p | T total (s) | cómputo | comunicación | reducción | S(p) | E(p) | S vs. sec. |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 | 5.67 ± 0.17 | 5.64 | 0.02 | 0.01 | 1.00 | 1.00 | 0.97 |
| 2 | 3.35 ± 0.19 | 3.26 | 0.02 | 0.12 | 1.69 | 0.85 | 1.64 |
| 4 | 2.58 ± 0.05 | 2.32 | 0.04 | 0.58 | 2.19 | 0.55 | 2.12 |
| 8 | 2.16 ± 0.12 | 1.45 | 0.11 | 0.79 | 2.62 | 0.33 | 2.53 |
| sec. | 5.48 ± 0.54 | | | | | | 1.00 |

![Speed-up contra el ideal y Amdahl, eficiencia y desglose del tiempo por fase.](figuras/scaling.png){width=100%}

# 5. Análisis

Hay cuatro razones por las que el speed-up queda lejos del ideal.

1. La CPU tiene solo 4 núcleos físicos. Con 8 procesos, cada par comparte un núcleo por SMT y compite por las mismas unidades vectoriales que usa NumPy, así que no se puede esperar mucho más de 4×. Con p = 8 el speed-up es 2.62 (o 2.53 respecto a la versión secuencial) y la eficiencia baja a 0.33. Con la configuración por defecto de MS-MPI era peor: el proceso que espera en `Waitall` o `Allreduce` sigue ocupando la CPU y frena al proceso que comparte su núcleo, y p = 8 llegaba solo a S = 1.43, menos que p = 4 (`experimentos/tiempos_sin_yield.csv`). Con `MPICH_PROGRESS_SPIN_LIMIT=1`, que hace ceder la CPU al esperar (en OpenMPI, `mpi_yield_when_idle`), subió a 2.62.
2. El trabajo de cada bloque depende de cuántos infectados y cuántos susceptibles con vecinos infectados tiene, y eso cambia según dónde cayeron los focos y hacia dónde avanza la epidemia. El proceso con el frente más activo marca el ritmo y los demás lo esperan en el `Allreduce`, por eso la columna de reducción crece con p aunque enviar 8 enteros cueste muy poco.
3. El kernel hace pocas operaciones por byte leído, así que varios procesos a la vez saturan el ancho de banda de la memoria compartida.
4. Los halos son pequeños, O(n/√p), y se solapan con el cálculo del interior, así que la comunicación pesa poco.

El ajuste de Amdahl da una fracción serial efectiva f = 0.285 (f = 0.264 si solo se usan p ≤ 4), lo que limita el speed-up a unas 3.5 veces. El programa casi no tiene código serial: esa f resume el desbalance, la sincronización de cada día y la saturación de la memoria y de los núcleos.

# 6. Conclusiones y trabajo futuro

La versión MPI reproduce exactamente la secuencial gracias al RNG por contador y a un kernel sin funciones trascendentes, y eso permitió validar la paralelización celda por celda. La animación `visualizacion/brote_side_by_side.mp4` lo muestra con un panel de diferencia que se queda en cero. Los bloques con halo de Moore, los `Isend`/`Irecv` solapados con el cálculo y una sola reducción por día escalan bien hasta llenar los núcleos físicos: S(4) = 2.19 (o 2.12 respecto a la versión secuencial), con eficiencia 0.55. Como trabajo futuro quedan un balance de carga dinámico (bloques más finos, o un reparto que siga al frente), un kernel compilado con Numba o C que haga más cálculo por byte, MPI con hilos para aprovechar el SMT, pruebas en un clúster con más núcleos y lotes Monte-Carlo con muchas semillas para dar intervalos de confianza del pico y de las muertes.

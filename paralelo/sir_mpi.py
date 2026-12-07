"""SIR estocástico en retícula, versión paralela con MPI (mpi4py).

Descomposición 2-D en bloques (MPI.Compute_dims + Create_cart), halo de 1
celda intercambiado cada día con Isend/Irecv no bloqueantes a los 8 vecinos
(incluye diagonales, que la vecindad de Moore necesita), solapando la
comunicación con el cálculo del interior del bloque. Las filas y columnas del
halo se describen con tipos derivados MPI (Create_subarray), así no hay copias
manuales: MPI lee y escribe directamente sobre el buffer con halo.

Uso:
    mpiexec -n 8 python paralelo/sir_mpi.py --estado-inicial data/estado_inicial_1000.npy \
        --susceptibilidad data/susceptibilidad_1000.npy --salida resultados/mpi8
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from comun import io as cio  # noqa: E402
from comun.modelo import (N_VECTOR, TIPO_ESTADO, VECINDAD_MOORE, Parametros,  # noqa: E402
                          actualizar_region, agregar_argumentos_modelo, avanzar_vector,
                          claves_celdas, parametros_desde_args, prob_no_contagio,
                          reparto_1d, vector_inicial)

HALO = 1
DIMS_CART = 2
TIPO_MPI_ESTADO = MPI.SIGNED_CHAR          # int8
RAIZ_MPI = 0
COLUMNAS_TIEMPOS = ("procesos", "repeticion", "t_total", "t_computo",
                    "t_comunicacion", "t_reduccion")


# ------------------------------------------------------------- topología
@dataclass
class Bloque:
    """Bloque de la grilla que posee este proceso y sus vecinos."""
    cart: MPI.Cartcomm
    dims: list[int]
    coords: list[int]
    f0: int
    f1: int
    c0: int
    c1: int
    vecinos: dict[tuple[int, int], int]

    @property
    def alto(self) -> int:
        return self.f1 - self.f0

    @property
    def ancho(self) -> int:
        return self.c1 - self.c0


def crear_bloque(comm: MPI.Comm, n: int) -> Bloque:
    """Malla cartesiana no periódica (frontera fija) y reparto con residuo."""
    dims = MPI.Compute_dims(comm.Get_size(), DIMS_CART)
    cart = comm.Create_cart(dims, periods=[False] * DIMS_CART, reorder=False)
    coords = cart.Get_coords(cart.Get_rank())
    f0, f1 = reparto_1d(n, dims[0], coords[0])
    c0, c1 = reparto_1d(n, dims[1], coords[1])
    vecinos: dict[tuple[int, int], int] = {}
    for df, dc in VECINDAD_MOORE:
        cf, cc = coords[0] + df, coords[1] + dc
        dentro = 0 <= cf < dims[0] and 0 <= cc < dims[1]
        vecinos[(df, dc)] = cart.Get_cart_rank([cf, cc]) if dentro else MPI.PROC_NULL
    return Bloque(cart, dims, coords, f0, f1, c0, c1, vecinos)


# ------------------------------------------------- tipos derivados del halo
def _rango_envio(d: int, largo: int) -> tuple[int, int]:
    """(inicio, tamaño) en un eje del buffer con halo para lo que se ENVÍA."""
    return {-1: (HALO, 1), 0: (HALO, largo), 1: (largo, 1)}[d]


def _rango_recepcion(d: int, largo: int) -> tuple[int, int]:
    """(inicio, tamaño) en un eje del buffer con halo para lo que se RECIBE."""
    return {-1: (0, 1), 0: (HALO, largo), 1: (largo + HALO, 1)}[d]


@dataclass
class TiposHalo:
    envio: dict[tuple[int, int], MPI.Datatype]
    recepcion: dict[tuple[int, int], MPI.Datatype]

    def liberar(self) -> None:
        for t in (*self.envio.values(), *self.recepcion.values()):
            t.Free()


def crear_tipos_halo(alto: int, ancho: int) -> TiposHalo:
    """Un subarray por dirección: filas, columnas (no contiguas) y esquinas."""
    forma = [alto + 2 * HALO, ancho + 2 * HALO]

    def subarray(rf: tuple[int, int], rc: tuple[int, int]) -> MPI.Datatype:
        t = TIPO_MPI_ESTADO.Create_subarray(forma, [rf[1], rc[1]], [rf[0], rc[0]],
                                            order=MPI.ORDER_C)
        t.Commit()
        return t

    envio, recepcion = {}, {}
    for df, dc in VECINDAD_MOORE:
        envio[(df, dc)] = subarray(_rango_envio(df, alto), _rango_envio(dc, ancho))
        recepcion[(df, dc)] = subarray(_rango_recepcion(df, alto), _rango_recepcion(dc, ancho))
    return TiposHalo(envio, recepcion)


def etiqueta(d: tuple[int, int]) -> int:
    """Etiqueta MPI = posición de la dirección en la vecindad."""
    return VECINDAD_MOORE.index(d)


def iniciar_intercambio(buf: np.ndarray, b: Bloque, tipos: TiposHalo) -> list[MPI.Request]:
    """Postea los 8 Irecv y los 8 Isend del halo (no bloqueantes).

    Lo que llega desde la dirección d lo envió el vecino hacia -d.
    """
    pedidos = []
    for d, rank in b.vecinos.items():
        opuesta = (-d[0], -d[1])
        pedidos.append(b.cart.Irecv([buf, 1, tipos.recepcion[d]], source=rank,
                                    tag=etiqueta(opuesta)))
    for d, rank in b.vecinos.items():
        pedidos.append(b.cart.Isend([buf, 1, tipos.envio[d]], dest=rank, tag=etiqueta(d)))
    return pedidos


def regiones_borde(alto: int, ancho: int) -> list[tuple[int, int, int, int]]:
    """Franjas del borde del bloque (las que necesitan el halo), sin solaparse."""
    regiones = [(0, 1, 0, ancho)]
    if alto > 1:
        regiones.append((alto - 1, alto, 0, ancho))
    regiones.append((1, alto - 1, 0, 1))
    if ancho > 1:
        regiones.append((1, alto - 1, ancho - 1, ancho))
    return regiones


# --------------------------------------------------------------- simulación
@dataclass
class Tiempos:
    total: float = 0.0
    computo: float = 0.0
    comunicacion: float = 0.0
    reduccion: float = 0.0
    entrada_salida: float = 0.0


@dataclass
class ResultadoMPI:
    serie: np.ndarray
    tiempos: Tiempos
    estado_final: np.ndarray | None = None
    dias_frames: list[int] = field(default_factory=list)
    frames: list[np.ndarray] = field(default_factory=list)


def juntar_grilla(bloque_local: np.ndarray, b: Bloque, n: int) -> np.ndarray | None:
    """Reúne los bloques en la raíz (solo para frames y estado final)."""
    partes = b.cart.gather((b.f0, b.f1, b.c0, b.c1, bloque_local), root=RAIZ_MPI)
    if b.cart.Get_rank() != RAIZ_MPI:
        return None
    grilla = np.empty((n, n), dtype=TIPO_ESTADO)
    for f0, f1, c0, c1, datos in partes:
        grilla[f0:f1, c0:c1] = datos
    return grilla


def simular(p: Parametros, estado0: np.ndarray, sus: np.ndarray, b: Bloque,
            frame_cada: int = 0, juntar_final: bool = True) -> ResultadoMPI:
    """estado0 y sus pueden ser la grilla completa o un memmap: se recorta el bloque."""
    alto, ancho = b.alto, b.ancho
    actual = np.zeros((alto + 2 * HALO, ancho + 2 * HALO), dtype=TIPO_ESTADO)
    siguiente = np.zeros_like(actual)
    actual[HALO:-HALO, HALO:-HALO] = estado0[b.f0:b.f1, b.c0:b.c1]
    q = prob_no_contagio(p.beta, np.asarray(sus[b.f0:b.f1, b.c0:b.c1]))
    claves = claves_celdas(np.arange(b.f0, b.f1), np.arange(b.c0, b.c1), p.n)
    tipos = crear_tipos_halo(alto, ancho)
    interior = (1, alto - 1, 1, ancho - 1)
    bordes = regiones_borde(alto, ancho)

    local = vector_inicial(actual[HALO:-HALO, HALO:-HALO])
    serie = np.zeros((p.dias + 1, N_VECTOR), dtype=np.int64)
    b.cart.Allreduce(local, serie[0], op=MPI.SUM)
    t = Tiempos()
    res = ResultadoMPI(serie=serie, tiempos=t)

    def guardar_frame(dia: int) -> None:
        inicio = MPI.Wtime()
        grilla = juntar_grilla(actual[HALO:-HALO, HALO:-HALO].copy(), b, p.n)
        if grilla is not None:
            res.dias_frames.append(dia)
            res.frames.append(grilla)
        t.entrada_salida += MPI.Wtime() - inicio

    if frame_cada:
        guardar_frame(0)

    b.cart.Barrier()
    t_inicio = MPI.Wtime()
    for dia in range(1, p.dias + 1):
        # 1) Comunicación no bloqueante del halo del día anterior.
        t0 = MPI.Wtime()
        pedidos = iniciar_intercambio(actual, b, tipos)
        t1 = MPI.Wtime()
        # 2) Interior: no depende del halo -> se solapa con la comunicación.
        conteos = actualizar_region(actual, siguiente, q, claves, p, dia, *interior)
        t2 = MPI.Wtime()
        MPI.Request.Waitall(pedidos)
        t3 = MPI.Wtime()
        # 3) Bordes: ya con el halo completo.
        for region in bordes:
            conteos += actualizar_region(actual, siguiente, q, claves, p, dia, *region)
        local = avanzar_vector(local, conteos)
        t4 = MPI.Wtime()
        # 4) Una sola reducción con todo el vector del día.
        b.cart.Allreduce(local, serie[dia], op=MPI.SUM)
        t5 = MPI.Wtime()
        t.comunicacion += (t1 - t0) + (t3 - t2)
        t.computo += (t2 - t1) + (t4 - t3)
        t.reduccion += t5 - t4
        actual, siguiente = siguiente, actual       # doble buffer
        if frame_cada and dia % frame_cada == 0:
            guardar_frame(dia)
    t.total = MPI.Wtime() - t_inicio - t.entrada_salida
    tipos.liberar()

    if juntar_final:
        res.estado_final = juntar_grilla(actual[HALO:-HALO, HALO:-HALO].copy(), b, p.n)
    return res


def tiempos_maximos(t: Tiempos, comm: MPI.Comm) -> Tiempos:
    """El tiempo de una fase es el del proceso más lento."""
    v = np.array([t.total, t.computo, t.comunicacion, t.reduccion, t.entrada_salida])
    maximo = np.empty_like(v)
    comm.Allreduce(v, maximo, op=MPI.MAX)
    return Tiempos(*maximo.tolist())


def anotar_tiempos(ruta: Path, procesos: int, repeticion: int, t: Tiempos) -> None:
    nuevo = not ruta.exists()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(COLUMNAS_TIEMPOS)
        w.writerow([procesos, repeticion, f"{t.total:.6f}", f"{t.computo:.6f}",
                    f"{t.comunicacion:.6f}", f"{t.reduccion:.6f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    agregar_argumentos_modelo(parser)
    parser.add_argument("--salida", type=Path, default=Path("resultados/mpi"))
    parser.add_argument("--frame-cada", type=int, default=0)
    parser.add_argument("--tiempos", type=Path, help="CSV donde anotar los tiempos")
    parser.add_argument("--repeticion", type=int, default=1)
    parser.add_argument("--solo-tiempos", action="store_true",
                        help="no escribir grilla final ni CSV (para el scaling)")
    args = parser.parse_args()
    p = parametros_desde_args(args)

    comm = MPI.COMM_WORLD
    b = crear_bloque(comm, p.n)
    estado0, sus = cio.cargar_datos(p, args.estado_inicial, args.susceptibilidad, mmap=True)
    res = simular(p, estado0, sus, b, args.frame_cada, juntar_final=not args.solo_tiempos)
    t = tiempos_maximos(res.tiempos, b.cart)
    procesos = comm.Get_size()

    if b.cart.Get_rank() != RAIZ_MPI:
        return
    if args.tiempos:
        anotar_tiempos(args.tiempos, procesos, args.repeticion, t)
    resumen: dict = {"procesos": procesos, "dims": b.dims, "t_total": t.total,
                     "t_computo": t.computo, "t_comunicacion": t.comunicacion,
                     "t_reduccion": t.reduccion}
    if not args.solo_tiempos:
        args.salida.mkdir(parents=True, exist_ok=True)
        np.save(args.salida / "estado_final.npy", res.estado_final)
        resumen.update(cio.escribir_estadisticas(
            args.salida / "estadisticas_diarias.csv", res.serie, p))
        if args.frame_cada:
            cio.guardar_frames(args.salida / "frames.npz", res.dias_frames, res.frames,
                               cortes_filas=np.array(_cortes(p.n, b.dims[0])),
                               cortes_columnas=np.array(_cortes(p.n, b.dims[1])))
        with open(args.salida / "resumen.json", "w", encoding="utf-8") as f:
            json.dump({"parametros": p.como_dict(), **resumen}, f, indent=2)
    print(json.dumps(resumen, indent=2))


def _cortes(n: int, partes: int) -> list[int]:
    from comun.modelo import cortes
    return cortes(n, partes)


if __name__ == "__main__":
    main()

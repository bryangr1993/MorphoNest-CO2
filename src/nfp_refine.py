# nfp_refine.py — Refino vectorial exacto (NFP-lite + búsqueda local)
# - Sin kerf (offset=0), CO2 no metales; exactitud con pyclipper
# - Estrategia: dada una solución inicial (ráster), mover cada pieza hacia abajo/izquierda
#   con pasos decrecientes, manteniendo (i) dentro del retazo y (ii) sin solapes.
# - Resultado: posiciones "compactadas" exactas, listas para línea común/ruta.

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import time, math
import numpy as np
import pyclipper as pc

Point = Tuple[float, float]
Polygon = List[Point]

SCALE = 1000.0  # mm -> enteros (0.001 mm)

@dataclass
class Placement:
    idx: int
    rot: float  # grados
    x_mm: float
    y_mm: float
    area: float

# ---------- Utilidades geométricas (mm <-> clipper) ----------

def to_clip(poly: Polygon) -> List[Tuple[int,int]]:
    return [(int(round(x*SCALE)), int(round(y*SCALE))) for (x,y) in poly]

def from_clip(path: List[Tuple[int,int]]) -> Polygon:
    return [(x/SCALE, y/SCALE) for (x,y) in path]

def clip_area(paths: List[List[Tuple[int,int]]]) -> float:
    # área total absoluta (mm^2) de un conjunto de paths
    a = 0.0
    for pth in paths:
        a += abs(pc.Area(pth)) / (SCALE*SCALE)
    return a

def poly_area_mm2(poly: Polygon) -> float:
    x = np.array([p[0] for p in poly], dtype=float)
    y = np.array([p[1] for p in poly], dtype=float)
    return 0.5*abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def ensure_ccw(poly: Polygon) -> Polygon:
    # pyclipper usa orientación; CCW para exteriores
    return poly if signed_area(poly) > 0 else list(reversed(poly))

def signed_area(poly: Polygon) -> float:
    if len(poly) < 3: return 0.0
    a = 0.0
    for i in range(len(poly)):
        x1,y1 = poly[i]; x2,y2 = poly[(i+1)%len(poly)]
        a += x1*y2 - x2*y1
    return 0.5*a

def rotate_poly(poly: Polygon, angle_deg: float) -> Polygon:
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    return [(ca*x - sa*y, sa*x + ca*y) for (x,y) in poly]

def translate_poly(poly: Polygon, dx: float, dy: float) -> Polygon:
    return [(x+dx, y+dy) for (x,y) in poly]

# ---------- Chequeos exactos con pyclipper ----------

def inside_remnant(piece: Polygon, remnant: Polygon, eps: float=1e-6) -> bool:
    # intersección == pieza (área igual dentro de tolerancia)
    C = pc.Pyclipper()
    C.AddPath(to_clip(piece), pc.PT_SUBJECT, True)
    C.AddPath(to_clip(remnant), pc.PT_CLIP, True)
    inter = C.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    a_piece = poly_area_mm2(piece)
    a_inter = clip_area(inter)
    return (a_piece - a_inter) <= max(eps, 1e-6*a_piece)

def overlaps_any(piece: Polygon, others: List[Polygon], eps: float=1e-6) -> bool:
    if not others: return False
    # Unión de otros
    U = pc.Pyclipper()
    U.AddPaths([to_clip(o) for o in others], pc.PT_SUBJECT, True)
    union = U.Execute(pc.CT_UNION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    if not union: return False
    # Intersección pieza vs unión
    C = pc.Pyclipper()
    C.AddPath(to_clip(piece), pc.PT_SUBJECT, True)
    C.AddPaths(union, pc.PT_CLIP, True)
    inter = C.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    return clip_area(inter) > eps

def feasible(piece: Polygon, remnant: Polygon, others: List[Polygon]) -> bool:
    return inside_remnant(piece, remnant) and not overlaps_any(piece, others)

# ---------- Refino local (down/left/diag con pasos decrecientes) ----------

def compact_solution(remnant: Polygon,
                     parts: List[Polygon],
                     placements: List[Placement],
                     step_init_mm: float,
                     step_min_mm: float = 0.25) -> List[Placement]:
    """
    Compacta in-place los placements: mueve cada pieza (según orden bottom-left)
    con búsqueda local de pasos decrecientes hasta quedar en contacto.
    No cambia la rotación (se añade en Paso 6).
    """
    # Orden bottom-left para "gravedad"
    order = sorted(range(len(placements)),
                   key=lambda k: (placements[k].y_mm, placements[k].x_mm))
    placed_polys: List[Polygon] = []  # polígonos ya fijados (ordenados)

    out: List[Placement] = [Placement(p.idx, p.rot, p.x_mm, p.y_mm, p.area) for p in placements]

    for k in order:
        p = out[k]
        base = rotate_poly(parts[p.idx], p.rot)
        cur_poly = translate_poly(base, p.x_mm, p.y_mm)

        # obstáculos: los ya colocados
        obstacles = placed_polys.copy()
        # descenso de pasos
        step = max(step_init_mm, step_min_mm)
        improved = True
        while step >= step_min_mm and improved:
            improved = False
            # probamos direcciones: abajo, izquierda, diagonal abajo-izq
            for dx, dy in [(0.0, -step), (-step, 0.0), (-step, -step)]:
                cand = translate_poly(cur_poly, dx, dy)
                if feasible(cand, remnant, obstacles):
                    cur_poly = cand
                    p.x_mm += dx; p.y_mm += dy
                    improved = True
                    break
            if not improved:
                step *= 0.5  # afinar
        # fijar
        placed_polys.append(cur_poly)
        out[k] = p

    return out

# ---------- Orquestador de refino sobre una solución inicial ----------

def refine_from_raster(remnant: Polygon,
                       parts: List[Polygon],
                       placements_raster: List,
                       grid_mm: float,
                       step_init_mm: Optional[float]=None) -> Tuple[List[Placement], Dict]:
    """
    Acepta placements en formato:
      - objetos con atributos: .idx, .rot, .x, .y, .area  (como raster_fit.Placement)  [x,y en celdas]
      - o dicts con llaves:    "idx","rot","x","y","area"  (o "x_mm","y_mm" en mm)
    Convierte a mm y ejecuta compactación exacta.
    """
    if step_init_mm is None:
        step_init_mm = max(2.0, 2*grid_mm)

    placements0: List[Placement] = []
    for pr in placements_raster:
        # acceso seguro a dict/objeto
        def get_attr(obj, name, default=None):
            if isinstance(obj, dict):
                return obj.get(name, default)
            return getattr(obj, name, default)

        idx = int(get_attr(pr, "idx"))
        rot = float(get_attr(pr, "rot", 0.0))

        # convertir coordenadas a mm
        x_mm = get_attr(pr, "x_mm", None)
        y_mm = get_attr(pr, "y_mm", None)
        if x_mm is None or y_mm is None:
            # vienen en celdas (x,y)
            x_cells = float(get_attr(pr, "x", 0.0))
            y_cells = float(get_attr(pr, "y", 0.0))
            x_mm = x_cells * grid_mm
            y_mm = y_cells * grid_mm

        area = get_attr(pr, "area", None)
        if area is None:
            # calcula área si no viene (por si el origen no la trae)
            area = poly_area_mm2(parts[idx])

        placements0.append(Placement(
            idx=idx, rot=rot, x_mm=float(x_mm), y_mm=float(y_mm), area=float(area)
        ))

    t0 = time.perf_counter()
    refined = compact_solution(remnant, parts, placements0, step_init_mm=step_init_mm)
    t1 = time.perf_counter()

    return refined, {"time_s": t1-t0, "step_init_mm": step_init_mm}

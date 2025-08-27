# eval.py — métricas robustas de violaciones con tolerancia (mm)
from typing import List, Tuple
import pyclipper

Point = Tuple[float, float]
Polygon = List[Point]

def _scale_path(poly: Polygon, S: int):
    return [(int(round(x*S)), int(round(y*S))) for (x,y) in poly]

def _area(poly: Polygon) -> float:
    A = 0.0
    n = len(poly)
    for i in range(n):
        x1,y1 = poly[i]
        x2,y2 = poly[(i+1)%n]
        A += x1*y2 - x2*y1
    return abs(A) * 0.5

def measure_violations_tol(remnant: Polygon,
                           polys: List[Polygon],
                           tol_mm: float = 0.10) -> Tuple[float, float]:
    """
    Devuelve (outside_mm2, overlap_mm2) con tolerancia:
      - Expande el retazo en +tol_mm ⇒ tangencias cuentan como 'dentro'.
      - Mide solape entre piezas con intersección exacta par-a-par.
    """
    if not polys:
        return 0.0, 0.0

    S = 1000  # 1 unidad clipper = 0.001 mm

    # expandir retazo
    co = pyclipper.PyclipperOffset()
    co.AddPath(_scale_path(remnant, S), pyclipper.JT_MITER, pyclipper.ET_CLOSEDPOLYGON)
    rem_exp = co.Execute(int(round(tol_mm*S)))  # lista de paths

    # fuera: área de pieza no cubierta por retazo expandido
    outside = 0.0
    for P in polys:
        areaP = _area(P)
        pc = pyclipper.Pyclipper()
        pc.AddPath(_scale_path(P, S), pyclipper.PT_SUBJECT, True)
        pc.AddPaths(rem_exp, pyclipper.PT_CLIP, True)
        inter_paths = pc.Execute(pyclipper.CT_INTERSECTION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
        area_inter = 0.0
        for path in inter_paths:
            Q = [(x/S, y/S) for (x,y) in path]
            area_inter += _area(Q)
        outside += max(0.0, areaP - area_inter)

    # solape: intersección par-a-par entre piezas
    overlap = 0.0
    for i in range(len(polys)):
        Pi = _scale_path(polys[i], S)
        for j in range(i+1, len(polys)):
            Pj = _scale_path(polys[j], S)
            pc = pyclipper.Pyclipper()
            pc.AddPath(Pi, pyclipper.PT_SUBJECT, True)
            pc.AddPath(Pj, pyclipper.PT_CLIP, True)
            inter = pc.Execute(pyclipper.CT_INTERSECTION, pyclipper.PFT_NONZERO, pyclipper.PFT_NONZERO)
            for path in inter:
                Q = [(x/S, y/S) for (x,y) in path]
                overlap += _area(Q)

    # limpia residuos numéricos diminutos
    if outside < 1e-2: outside = 0.0
    if overlap < 1e-2: overlap = 0.0
    return outside, overlap

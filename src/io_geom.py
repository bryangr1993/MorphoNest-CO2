# io_geom.py — SVG → polígonos (versión simple, sin curvas)
# - Lee <polygon>, <polyline> (cierra), <rect>
# - Busca <g id="remnant"> y <g id="parts">; si no hay 'remnant', usa el polígono más grande como retazo
from __future__ import annotations
from typing import List, Tuple
import xml.etree.ElementTree as ET
import math

Point = Tuple[float, float]
Polygon = List[Point]

def _local(tag: str) -> str:
    """Quita namespace {…} si existe"""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag

def _parse_len(s: str | None) -> float:
    if not s:
        return 0.0
    s = s.strip()
    for suf in ("mm", "px", "cm"):
        if s.endswith(suf):
            s = s[:-len(suf)]
            break
    try:
        v = float(s)
    except:
        v = 0.0
    # Nota: tratamos px≈mm para simplificar en esta fase
    return v

def _parse_points(s: str) -> Polygon:
    # formato típico: "x1,y1 x2,y2 ..."
    pts = []
    for pair in s.strip().split():
        if "," in pair:
            x, y = pair.split(",", 1)
            pts.append((float(x), float(y)))
    return pts

def _rect_to_poly(x: float, y: float, w: float, h: float) -> Polygon:
    return [(x, y), (x+w, y), (x+w, y+h), (x, y+h)]

def _close(poly: Polygon) -> Polygon:
    if not poly:
        return poly
    if poly[0] != poly[-1]:
        return poly + [poly[0]]
    return poly

def _signed_area(poly: Polygon) -> float:
    if len(poly) < 3: return 0.0
    area = 0.0
    for i in range(len(poly)-1):
        x1,y1 = poly[i]
        x2,y2 = poly[i+1]
        area += x1*y2 - y1*x2
    return 0.5*area

def _ensure_ccw(poly: Polygon) -> Polygon:
    # CCW para exteriores
    if _signed_area(poly) < 0:
        return list(reversed(poly))
    return poly

def _dedupe_and_colinear(poly: Polygon, eps: float = 1e-3) -> Polygon:
    # elimina duplicados consecutivos y colineales suaves
    if len(poly) <= 3: return _close(poly)
    out = [poly[0]]
    for p in poly[1:]:
        if math.hypot(p[0]-out[-1][0], p[1]-out[-1][1]) > eps:
            out.append(p)
    # colinealidad
    def colinear(a, b, c) -> bool:
        # |(b-a)x(c-b)| ~ 0
        ax,ay=a; bx,by=b; cx,cy=c
        cross = (bx-ax)*(cy-by) - (by-ay)*(cx-bx)
        return abs(cross) < eps
    # conservar cierre temporalmente
    closed = out[0] == out[-1]
    if closed: out = out[:-1]
    res = []
    n = len(out)
    for i in range(n):
        prev = out[(i-1) % n]
        curr = out[i]
        nxt  = out[(i+1) % n]
        if not colinear(prev, curr, nxt):
            res.append(curr)
    res = _close(res)
    return res

def _shape_to_poly(el: ET.Element) -> Polygon | None:
    tag = _local(el.tag)
    if tag == "polygon":
        pts = _parse_points(el.get("points", ""))
        return _ensure_ccw(_dedupe_and_colinear(_close(pts)))
    if tag == "polyline":
        pts = _parse_points(el.get("points", ""))
        return _ensure_ccw(_dedupe_and_colinear(_close(pts)))
    if tag == "rect":
        x = _parse_len(el.get("x"))
        y = _parse_len(el.get("y"))
        w = _parse_len(el.get("width"))
        h = _parse_len(el.get("height"))
        pts = _rect_to_poly(x,y,w,h)
        return _ensure_ccw(_dedupe_and_colinear(_close(pts)))
    return None

def _collect_polys(parent: ET.Element) -> List[Polygon]:
    polys: List[Polygon] = []
    for el in parent.iter():
        poly = _shape_to_poly(el)
        if poly:
            polys.append(poly)
    return polys

def load_svg(path: str) -> tuple[Polygon, List[Polygon]]:
    tree = ET.parse(path)
    root = tree.getroot()

    # buscar grupos remnant/parts
    rem_grp = None
    parts_grp = None
    for el in root.iter():
        if _local(el.tag) == "g":
            gid = el.get("id", "")
            if gid == "remnant":
                rem_grp = el
            elif gid == "parts":
                parts_grp = el

    if rem_grp is not None:
        rem_polys = _collect_polys(rem_grp)
    else:
        rem_polys = []

    if parts_grp is not None:
        part_polys = _collect_polys(parts_grp)
    else:
        part_polys = []

    # fallback: si no hay remnant explícito, toma el polígono de mayor área como retazo
    if rem_grp is None:
        all_polys = _collect_polys(root)
        if not all_polys:
            raise ValueError("No se encontraron polígonos en el SVG.")
        areas = [abs(_signed_area(p)) for p in all_polys]
        idx = max(range(len(all_polys)), key=lambda i: areas[i])
        rem = all_polys[idx]
        parts = [p for j,p in enumerate(all_polys) if j != idx]
    else:
        if not rem_polys:
            raise ValueError('En <g id="remnant"> no se encontró ningún polígono.')
        # si hay más de uno, usa el de mayor área
        areas = [abs(_signed_area(p)) for p in rem_polys]
        rem = rem_polys[max(range(len(rem_polys)), key=lambda i: areas[i])]
        parts = part_polys

    return rem, parts

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Uso: python src/io_geom.py data/real/demo.svg")
    else:
        r, ps = load_svg(sys.argv[1])
        print(f"Remnant puntos: {len(r)}  | Partes: {len(ps)}")
        if ps:
            print(f"Primera pieza puntos: {len(ps[0])}")

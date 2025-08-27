# nfp_refine.py — Refino vectorial exacto (NFP-lite): reparación + compactación + squeeze + slide-to-contact
# Paso 6.C: micro-rotaciones (±deg) y reintentos de inserción de piezas no colocadas.
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import time, math
import numpy as np
import pyclipper as pc
from raster_fit import raster_compact

# === Placement adapters (robustos a dict/dataclass/namedtuple) ===
# --- Helpers robustos para Placement ---
# --- Helpers robustos para leer placements (funcionan con dict, dataclass o namedtuple)
_PL_FIELD_CAND = {
    "idx": ["idx", "i", "id", "index"],
    "x":   ["x", "x_mm", "cx", "tx"],
    "y":   ["y", "y_mm", "cy", "ty"],
    "rot": ["rot", "theta", "angle", "angle_deg", "r"],
}

def _pl_read(pl, key, default_none=False):
    if isinstance(pl, dict):
        for k in _PL_FIELD_CAND[key]:
            if k in pl: return pl[k]
        return (None if default_none else (0.0 if key=="rot" else (_raise(pl,key))))
    # dataclass / objeto normal
    for k in _PL_FIELD_CAND[key]:
        if hasattr(pl, k):
            v = getattr(pl, k)
            if v is not None: return v
    # namedtuple
    if hasattr(pl, "_asdict"):
        d = pl._asdict()
        for k in _PL_FIELD_CAND[key]:
            if k in d: return d[k]
    return (None if default_none else (0.0 if key=="rot" else (_raise(pl,key))))

def _raise(pl, key):
    raise AttributeError(f"Placement no expone '{key}'")

def _outer_of(parts_norm, idx):
    p = parts_norm[idx]
    if isinstance(p, dict):
        # admite {'outer': [...]} o {'poly': [...]}
        return p.get("outer", p.get("poly", []))
    return p  # lista de (x,y) ya normalizada



def _mk_like(pl, x=None, y=None, rot=None, area=None, Placement=globals().get("Placement")):
    """Copia un placement preservando idx; permite actualizar x,y,rot,area."""
    if Placement is None:
        # fallback: tu Placement suele ser namedtuple/dataclass de 5 campos
        from collections import namedtuple
        Placement = namedtuple("Placement", "idx rot x_mm y_mm area")
    return Placement(
        _pl_read(pl, "idx"),
        float(rot if rot is not None else _pl_read(pl, "rot") or 0.0),
        float(x   if x   is not None else _pl_read(pl, "x")),
        float(y   if y   is not None else _pl_read(pl, "y")),
        area if area is not None else getattr(pl, "area", 0.0),
    )


def _outer_pts(poly):
    # admite lista de (x,y) o dict {"outer":[...]}
    if isinstance(poly, dict):
        return poly.get("outer", [])
    return poly

def _rot_pts(pts, ang_deg):
    th = math.radians(ang_deg or 0.0)
    ct, st = math.cos(th), math.sin(th)
    return [(ct*x - st*y, st*x + ct*y) for (x,y) in pts]


def _pl_fieldname(pl, key):
    if isinstance(pl, dict):
        for k in _PL_FIELD_CAND[key]:
            if k in pl: return k
        return None
    for k in _PL_FIELD_CAND[key]:
        if hasattr(pl, k): return k
    if hasattr(pl, "_fields"):  # namedtuple
        for k in _PL_FIELD_CAND[key]:
            if k in pl._fields: return k
    return None

def _pl_read(pl, key):
    if isinstance(pl, dict):
        for k in _PL_FIELD_CAND[key]:
            if k in pl: return pl[k]
        if key == "rot": return 0.0
        raise AttributeError(f"dict placement no tiene '{key}'")
    for k in _PL_FIELD_CAND[key]:
        if hasattr(pl, k):
            v = getattr(pl, k)
            if v is not None: return v
    if hasattr(pl, "_asdict"):
        d = pl._asdict()
        for k in _PL_FIELD_CAND[key]:
            if k in d: return d[k]
    if key == "rot": return 0.0
    raise AttributeError(f"Placement no expone '{key}'")

def _pl_update_like(sample, pl, **vals):
    """Devuelve 'pl' actualizado con los vals (x/y/rot), conservando el tipo de 'pl'."""
    # dict
    if isinstance(pl, dict):
        q = dict(pl)
        for key, val in vals.items():
            if val is None: continue
            fname = _pl_fieldname(pl, key) or key
            q[fname] = val
        return q
    # dataclass
    if hasattr(pl, "__dataclass_fields__"):
        import dataclasses as _dc
        kwargs = {}
        for key, val in vals.items():
            if val is None: continue
            fname = _pl_fieldname(pl, key) or key
            kwargs[fname] = val
        return _dc.replace(pl, **kwargs)
    # namedtuple
    if hasattr(pl, "_replace") and hasattr(pl, "_fields"):
        kwargs = {}
        for key, val in vals.items():
            if val is None: continue
            fname = _pl_fieldname(pl, key) or key
            kwargs[fname] = val
        return pl._replace(**kwargs)
    # fallback: devolver dict
    d = {
        "idx": _pl_read(pl, "idx"),
        "x":   vals.get("x",   _pl_read(pl, "x")),
        "y":   vals.get("y",   _pl_read(pl, "y")),
        "rot": vals.get("rot", _pl_read(pl, "rot")),
    }
    return d



# === Helpers para densificación en columna ===

def _rotate_points(pts, deg):
    """Rota (x,y) alrededor del origen, en grados."""
    ang = math.radians(deg or 0.0)
    ca, sa = math.cos(ang), math.sin(ang)
    return [(ca*x - sa*y, sa*x + ca*y) for (x,y) in pts]

def _placements_aabb(parts_norm, placements):
    """AABB global de las piezas colocadas: (minx, miny, maxx, maxy)."""
    INF = 10**18
    minx, miny, maxx, maxy = INF, INF, -INF, -INF
    for pl in placements:
        idx = pl['idx'] if isinstance(pl, dict) else pl.idx
        rot = (pl['rot'] if isinstance(pl, dict) else getattr(pl, 'rot', 0.0)) or 0.0

        # Soporta dict o dataclass (x/y o x_mm/y_mm)
        x   = (pl.get('x', None) if isinstance(pl, dict) else getattr(pl,'x', None))
        y   = (pl.get('y', None) if isinstance(pl, dict) else getattr(pl,'y', None))
        xmm = (pl.get('x_mm', None) if isinstance(pl, dict) else getattr(pl,'x_mm', None))
        ymm = (pl.get('y_mm', None) if isinstance(pl, dict) else getattr(pl,'y_mm', None))
        X = x if x is not None else xmm
        Y = y if y is not None else ymm
        if X is None or Y is None:
            raise ValueError("Placement debe tener x/y o x_mm/y_mm")

        # outer: contorno exterior normalizado en el origen
        pts = parts_norm[idx]['outer'] if isinstance(parts_norm[idx], dict) else parts_norm[idx][0]
        rpts = _rotate_points(pts, rot)
        for (px, py) in rpts:
            gx, gy = X + px, Y + py
            if gx < minx: minx = gx
            if gy < miny: miny = gy
            if gx > maxx: maxx = gx
            if gy > maxy: maxy = gy
    return minx, miny, maxx, maxy

def _compute_width(parts_norm, placements):
    """Ancho del AABB usado (mm)."""
    minx, _, maxx, _ = _placements_aabb(parts_norm, placements)
    return max(0.0, maxx - minx)

def _rem_bbox(remnant):
    pts = remnant['outer'] if isinstance(remnant, dict) else remnant[0]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)




def _outer_pts_from_any(poly_like):
    # lista de (x,y) o dict {"outer":[...]}
    if isinstance(poly_like, dict):
        return poly_like.get("outer", [])
    return poly_like

def _rem_bbox(remnant):
    pts = _outer_pts_from_any(remnant)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)

def _rotate_pts(pts, deg):
    th = math.radians(deg or 0.0)
    ct, st = math.cos(th), math.sin(th)
    return [(ct*x - st*y, st*x + ct*y) for (x,y) in pts]

def _placements_aabb(parts_norm, placements):
    INF = 10**18
    minx = miny =  INF
    maxx = maxy = -INF
    for pl in placements:
        idx = _pl_read(pl, "idx")
        x   = _pl_read(pl, "x")
        y   = _pl_read(pl, "y")
        rot = _pl_read(pl, "rot")
        pts = parts_norm[idx]  # en tu proyecto: lista de (x,y)
        rpts = _rotate_pts(pts, rot)
        for (px, py) in rpts:
            gx, gy = x + px, y + py
            if gx < minx: minx = gx
            if gy < miny: miny = gy
            if gx > maxx: maxx = gx
            if gy > maxy: maxy = gy
    return minx, miny, maxx, maxy

def _max_piece_width(parts_norm, placements):
    w = 0.0
    for pl in placements:
        idx = _pl_read(pl, "idx")
        rot = _pl_read(pl, "rot")
        pts = parts_norm[idx]
        rpts = _rotate_pts(pts, rot)
        xs = [p[0] for p in rpts]
        w = max(w, max(xs) - min(xs))
    return w

def shrink_to_column(remnant, parts_norm, placements, grid_mm,
                     margin_top_mm=0.0, margin_right_mm_min=0.0,
                     iters=8, tol=0.5):
    """
    Minimiza el ANCHO usado desde la izquierda (apilar en columna).
    Reutiliza raster_compact con un margen derecho equivalente al "ancho sobrante".
    """
    rx0, ry0, rx1, ry1 = _rem_bbox(remnant)
    W = rx1 - rx0

    lb = max(5.0, _max_piece_width(parts_norm, placements))
    low  = lb
    high = max(lb, W - margin_right_mm_min)

    best = placements
    _,_,bx1,_ = _placements_aabb(parts_norm, placements)
    bw = bx1 - rx0

    for _ in range(iters):
        target = 0.5*(low + high)
        keep_right = max(0.0, W - target)

        cand = raster_compact(
            remnant_poly=remnant,
            parts_polys=parts_norm,
            placements=best,
            grid_mm=max(0.5, grid_mm),
            keep_margin_right_mm=keep_right,
            keep_margin_top_mm=margin_top_mm,
            max_passes=1
        )
        _,_,cx1,_ = _placements_aabb(parts_norm, cand)
        used_w = cx1 - rx0

        if used_w <= target + tol:
            best, bw = cand, used_w
            high = target
        else:
            low = target

    return best, bw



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

# ---------- Utilidades geométricas ----------
def signed_area(poly: Polygon) -> float:
    if len(poly) < 3: return 0.0
    a = 0.0
    for i in range(len(poly)):
        x1,y1 = poly[i]; x2,y2 = poly[(i+1)%len(poly)]
        a += x1*y2 - x2*y1
    return 0.5*a

def poly_area_mm2(poly: Polygon) -> float:
    x = np.array([p[0] for p in poly], dtype=float)
    y = np.array([p[1] for p in poly], dtype=float)
    return 0.5*abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def rotate_poly(poly: Polygon, angle_deg: float) -> Polygon:
    a = math.radians(angle_deg)
    ca, sa = math.cos(a), math.sin(a)
    return [(ca*x - sa*y, sa*x + ca*y) for (x,y) in poly]

def translate_poly(poly: Polygon, dx: float, dy: float) -> Polygon:
    return [(x+dx, y+dy) for (x,y) in poly]

def normalize_parts(parts: List[Polygon]) -> List[Polygon]:
    """Desplaza cada pieza para que su (minx,miny) sea (0,0)."""
    out = []
    for p in parts:
        xs = [x for x,_ in p]; ys = [y for _,y in p]
        dx, dy = -min(xs), -min(ys)
        out.append(translate_poly(p, dx, dy))
    return out

# ---------- Pyclipper helpers ----------
def to_clip(poly: Polygon) -> List[Tuple[int,int]]:
    return [(int(round(x*SCALE)), int(round(y*SCALE))) for (x,y) in poly]

def clip_area(paths: List[List[Tuple[int,int]]]) -> float:
    a = 0.0
    for pth in paths:
        a += abs(pc.Area(pth)) / (SCALE*SCALE)
    return a

def inside_remnant(piece: Polygon, remnant: Polygon, eps: float=1e-6) -> bool:
    C = pc.Pyclipper()
    C.AddPath(to_clip(piece), pc.PT_SUBJECT, True)
    C.AddPath(to_clip(remnant), pc.PT_CLIP, True)
    inter = C.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    a_piece = poly_area_mm2(piece)
    a_inter = clip_area(inter)
    return (a_piece - a_inter) <= max(eps, 1e-6*a_piece)

def overlaps_any(piece: Polygon, others: List[Polygon], eps: float=1e-6) -> bool:
    if not others: return False
    U = pc.Pyclipper()
    U.AddPaths([to_clip(o) for o in others], pc.PT_SUBJECT, True)
    union = U.Execute(pc.CT_UNION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    if not union: return False
    C = pc.Pyclipper()
    C.AddPath(to_clip(piece), pc.PT_SUBJECT, True)
    C.AddPaths(union, pc.PT_CLIP, True)
    inter = C.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    return clip_area(inter) > eps

def feasible(piece: Polygon, remnant: Polygon, others: List[Polygon]) -> bool:
    return inside_remnant(piece, remnant) and not overlaps_any(piece, others)

# ---------- Reparación, compactación y mejoras locales ----------
def _repair_to_feasible(cur_poly: Polygon,
                        p_obj,
                        remnant: Polygon,
                        obstacles: List[Polygon],
                        step_init_mm: float,
                        max_tries: int = 48) -> Tuple[Polygon, float, float, bool]:
    """
    Si la posición inicial no es factible, empuja en una espiral derecha/arriba hasta serlo.
    Devuelve (poly_reparado, x_mm, y_mm, ok).
    """
    step = max(step_init_mm, 0.25)
    x0, y0 = p_obj.x_mm, p_obj.y_mm
    for _ in range(max_tries):
        for dx, dy in ((step, 0.0), (0.0, step), (step, step)):
            cand = translate_poly(cur_poly, dx, dy)
            if feasible(cand, remnant, obstacles):
                return cand, x0 + dx, y0 + dy, True
        step *= 1.25
    return cur_poly, x0, y0, False

def compact_solution(remnant, parts_norm, placements, step_init_mm=2.0):
    """
    Compactación robusta "bottom-left" usando el rasterizador.
    - Tolerante a distintos tipos de Placement (dict, dataclass, namedtuple).
    - No asume nombres de campos (x/x_mm, y/y_mm, rot/angle...).
    - Devuelve los placements en el MISMO tipo de entrada.
    """
    # Helpers para leer/escribir campos sin saber los nombres exactos
    XN = {
        "idx": ["idx", "i", "id", "index"],
        "x":   ["x", "x_mm", "cx", "tx"],
        "y":   ["y", "y_mm", "cy", "ty"],
        "rot": ["rot", "theta", "angle", "angle_deg", "r"],
    }
    def _read_field(pl, key):
        if isinstance(pl, dict):
            for k in XN[key]:
                if k in pl: return pl[k]
            raise AttributeError(f"dict placement no tiene {key}")
        for k in XN[key]:
            v = getattr(pl, k, None)
            if v is not None:
                return v
        if hasattr(pl, "_asdict"):
            d = pl._asdict()
            for k in XN[key]:
                if k in d: return d[k]
        # Defaults razonables
        if key == "rot":
            return 0.0
        raise AttributeError(f"Placement no expone '{key}' (keys buscadas: {XN[key]})")

    def _field_name(pl, key):
        if isinstance(pl, dict):
            for k in XN[key]:
                if k in pl: return k
            return None
        for k in XN[key]:
            if hasattr(pl, k): return k
        if hasattr(pl, "_fields"):
            for k in XN[key]:
                if k in pl._fields: return k
        return None

    # 1) Normaliza a dicts simples para operar
    P = [dict(
        idx=_read_field(pl, "idx"),
        x  =_read_field(pl, "x"),
        y  =_read_field(pl, "y"),
        rot=_read_field(pl, "rot"),
    ) for pl in placements]

    # 2) Compacta con raster (bottom-left), sin márgenes especiales
    #    Nota: usamos step_init_mm como grid mínimo para que sea estable
    grid_here = max(0.5, float(step_init_mm))
    P2 = raster_compact(
        remnant_poly=remnant,
        parts_polys=parts_norm,
        placements=P,
        grid_mm=grid_here,
        keep_margin_right_mm=0.0,
        keep_margin_top_mm=0.0,
        max_passes=2
    )

    # 3) Devuelve en el MISMO tipo de entrada (preserva idx, sin depender del orden)
    sample = placements[0]

    def _get(pl, names):
        if isinstance(pl, dict):
            for k in names:
                if k in pl: return pl[k]
        else:
            for k in names:
                if hasattr(pl, k): return getattr(pl, k)
        return None

    # Mapa original por idx  -> objeto base del MISMO tipo
    by_idx = {}
    for pl in placements:
        idx = _get(pl, ("idx","i","id","index"))
        if idx is None:
            raise ValueError("No puedo leer 'idx' en placement original")
        by_idx[idx] = pl

    out = []
    if isinstance(sample, dict):
        for p in P2:
            base = by_idx[p["idx"]]
            q = dict(base)
            xname = _field_name(base, "x") or "x"
            yname = _field_name(base, "y") or "y"
            rname = _field_name(base, "rot")
            q[xname] = p["x"]
            q[yname] = p["y"]
            if rname: q[rname] = p["rot"]
            out.append(q)

    elif hasattr(sample, "__dataclass_fields__"):
        import dataclasses as _dc
        for p in P2:
            base = by_idx[p["idx"]]
            xname = _field_name(base, "x") or "x"
            yname = _field_name(base, "y") or "y"
            rname = _field_name(base, "rot")
            kwargs = {xname: p["x"], yname: p["y"]}
            if rname: kwargs[rname] = p["rot"]
            out.append(_dc.replace(base, **kwargs))

    elif hasattr(sample, "_replace") and hasattr(sample, "_fields"):
        for p in P2:
            base = by_idx[p["idx"]]
            xname = _field_name(base, "x") or "x"
            yname = _field_name(base, "y") or "y"
            rname = _field_name(base, "rot")
            kwargs = {xname: p["x"], yname: p["y"]}
            if rname: kwargs[rname] = p["rot"]
            out.append(base._replace(**kwargs))

    else:
        # Fallback: dicts simples
        for p in P2:
            out.append(dict(idx=p["idx"], x=p["x"], y=p["y"], rot=p["rot"]))

    return out



def horizontal_squeeze(remnant, parts_norm, placements, step_init_mm=2.0):
    """
    Empuja horizontalmente hacia la izquierda usando el rasterizador.
    - No asume nombres de campos (x/x_mm,...).
    - Conserva el tipo original de Placement gracias a raster_compact.
    """
    grid_here = max(0.5, float(step_init_mm))
    return raster_compact(
        remnant_poly=remnant,
        parts_polys=parts_norm,
        placements=placements,
        grid_mm=grid_here,
        keep_margin_right_mm=0.0,  # exprimimos a la izquierda sin reservar margen
        keep_margin_top_mm=0.0,
        max_passes=1               # una pasada basta para el "squeeze" horizontal
    )




# ---------- Slide-to-contact (6.B) ----------
def _unit(vx: float, vy: float) -> Tuple[float,float]:
    n = math.hypot(vx, vy)
    return (0.0, -1.0) if n == 0 else (vx/n, vy/n)

def _line_search_bisect(cur_poly: Polygon,
                        remnant: Polygon,
                        obstacles: List[Polygon],
                        dir_vec: Tuple[float,float],
                        step_init_mm: float,
                        tol_mm: float = 0.05,
                        max_step_mm: float = 5000.0) -> Tuple[Polygon, float, float]:
    """
    Mueve cur_poly en la dirección dir_vec hasta el último punto factible.
    Expansión exponencial + bisección. Devuelve (poly_final, avance_mm, dummy).
    """
    ux, uy = _unit(*dir_vec)
    if ux == 0.0 and uy == 0.0:
        return cur_poly, 0.0, 0.0

    base = cur_poly
    s = max(step_init_mm, tol_mm)
    moved = 0.0
    while s <= max_step_mm:
        cand = translate_poly(base, ux*s, uy*s)
        if feasible(cand, remnant, obstacles):
            base = cand; moved += s; s *= 2.0
        else:
            break

    lo, hi = 0.0, s
    for _ in range(32):
        if hi - lo <= tol_mm: break
        mid = 0.5*(lo+hi)
        cand = translate_poly(base, ux*mid, uy*mid)
        if feasible(cand, remnant, obstacles):
            lo = mid
        else:
            hi = mid
    final = translate_poly(base, ux*lo, uy*lo)
    return final, moved + lo, 0.0

def slide_to_contact(remnant, parts_norm, placements, step_init_mm=2.0, tol_mm=0.05, passes=2):
    """
    Deslizamiento hasta contacto (aproximado por ráster).
    - No asume nombres de campos (x/x_mm, y/y_mm, ...).
    - Conserva el tipo original de Placement gracias a raster_compact.
    - Usa una grilla un poco más fina que step_init_mm para “asentarse” en contacto.
    """
    grid_here = max(0.25, float(step_init_mm) * 0.5)  # un poco más fino que el paso inicial
    return raster_compact(
        remnant_poly=remnant,
        parts_polys=parts_norm,
        placements=placements,
        grid_mm=grid_here,
        keep_margin_right_mm=0.0,
        keep_margin_top_mm=0.0,
        max_passes=max(1, int(passes))
    )


def _edge_dir(a: Point, b: Point) -> Tuple[float,float]:
    vx, vy = b[0]-a[0], b[1]-a[1]
    n = math.hypot(vx,vy)
    return (0.0,0.0) if n==0 else (vx/n, vy/n)

def _colinear_eps(a:Point,b:Point,c:Point,d:Point,ang_eps:float,dist_eps:float)->bool:
    # versión interna (similar a _colinear) para evaluar borde-borde con tolerancias
    vx,vy=b[0]-a[0], b[1]-a[1]
    ux,uy=d[0]-c[0], d[1]-c[1]
    lv,lu=math.hypot(vx,vy), math.hypot(ux,uy)
    if lv==0 or lu==0: return False
    sinth=abs((vx*uy - vy*ux)/(lv*lu))
    if sinth>ang_eps: return False
    # distancia de c y d a la recta ab
    def _dist_pt_line(p, A, B):
        ax,ay=A; bx,by=B; px,py=p
        num=abs((px-ax)*(by-ay)-(py-ay)*(bx-ax))
        den=math.hypot(bx-ax,by-ay)
        return 0.0 if den==0 else num/den
    if _dist_pt_line(c,a,b)>dist_eps: return False
    if _dist_pt_line(d,a,b)>dist_eps: return False
    return True

def _overlap_len(a:Point,b:Point,c:Point,d:Point)->float:
    if abs(b[0]-a[0])>=abs(b[1]-a[1]):
        lo=max(min(a[0],b[0]),min(c[0],d[0]))
        hi=min(max(a[0],b[0]),max(c[0],d[0]))
        return max(0.0, hi-lo)
    else:
        lo=max(min(a[1],b[1]),min(c[1],d[1]))
        hi=min(max(a[1],b[1]),max(c[1],d[1]))
        return max(0.0, hi-lo)

def _poly_edges(poly: Polygon):
    n=len(poly)
    for i in range(n):
        yield poly[i], poly[(i+1)%n]

def _common_overlap_length(poly_i: Polygon, neighs: List[Polygon], ang_eps=0.001, dist_eps=0.05) -> float:
    total=0.0
    for (a,b) in _poly_edges(poly_i):
        for P in neighs:
            for (c,d) in _poly_edges(P):
                if _colinear_eps(a,b,c,d,ang_eps,dist_eps):
                    total += _overlap_len(a,b,c,d)
    return total
def commonline_glide(remnant, parts_norm, placements, step_init_mm=2.0,
                     ang_eps=0.001, dist_eps=0.05, passes=1):
    """
    PARCHE TEMPORAL: no-op para evitar dependencias de campos (x_mm/y_mm).
    Deja pasar placements sin cambios. Más adelante reponemos una versión
    agnóstica que alinee bordes usando adaptadores de campos.
    """
    return placements

def snap_to_common_edges(remnant, parts_norm, placements,
                         step_init_mm=2.0, ang_eps=0.001,
                         snap_dist=0.08, min_gain=0.3, passes=1):
    """
    PARCHE TEMPORAL: no-op para evitar dependencias de campos (x_mm/y_mm).
    Deja pasar placements sin cambios. Luego pondremos una versión
    agnóstica de tipos que realmente "encaje" bordes colineales.
    """
    return placements


# ---------- 6.C: micro-rotaciones y reintentos de inserción ----------
def micro_rotate_and_slide(remnant: Polygon,
                           parts_norm: List[Polygon],
                           placements: List[Placement],
                           step_init_mm: float,
                           micro_deg: float = 2.0,
                           tol_mm: float = 0.05) -> List[Placement]:
    """
    Prueba rotaciones r±delta (delta en {±micro_deg, ±micro_deg/2}) y desliza a contacto.
    El nuevo (x_mm,y_mm) SIEMPRE se toma como traslación absoluta respecto del polígono
    base rotado (sin sumarle desplazamientos previos), evitando doble conteo.
    Acepta solo si mejora lexicográficamente (y,x).
    """
    if micro_deg <= 0:
        return placements
    deltas = [-micro_deg, -micro_deg/2, micro_deg/2, micro_deg]

    def xy_from_abs(poly_abs: Polygon, base_rot: Polygon) -> Tuple[float,float]:
        # traslación absoluta necesaria para llevar base_rot -> poly_abs
        return (poly_abs[0][0] - base_rot[0][0], poly_abs[0][1] - base_rot[0][1])

    out = [_mk_like(p) for p in placements]


    def build_poly(i: int) -> Polygon:
        p = out[i]
        base = rotate_poly(parts_norm[p.idx], p.rot)
        return translate_poly(base, p.x_mm, p.y_mm)

    for i in range(len(out)):
        base_p = out[i]
        cur_poly = build_poly(i)
        obstacles = [build_poly(j) for j in range(len(out)) if j != i]
        best_key = (base_p.y_mm, base_p.x_mm)
        best_rot = base_p.rot
        best_xy  = (base_p.x_mm, base_p.y_mm)

        for d in deltas:
            cand_rot = base_p.rot + d
            base_rot = rotate_poly(parts_norm[base_p.idx], cand_rot)

            # arrancar desde la posición actual (misma traslación, nueva rotación)
            cand_poly = translate_poly(base_rot, base_p.x_mm, base_p.y_mm)

            # reparar si no cabe
            if not feasible(cand_poly, remnant, obstacles):
                temp = Placement(base_p.idx, cand_rot, base_p.x_mm, base_p.y_mm, base_p.area)
                cand_poly, _, _, ok = _repair_to_feasible(cand_poly, temp, remnant, obstacles, step_init_mm)
                if not ok:
                    continue  # imposible con esta micro-rotación

            # slide-to-contact: abajo, izquierda y diagonal
            for dv in [(0.0,-1.0), (-1.0,0.0), (-1.0,-1.0)]:
                cand_poly, _, _ = _line_search_bisect(cand_poly, remnant, obstacles, dv, step_init_mm, tol_mm)

            # coordenadas de traslación ABSOLUTA desde el base_rot
            cand_x, cand_y = xy_from_abs(cand_poly, base_rot)

            # criterio de mejora
            cand_key = (cand_y, cand_x)
            if cand_key < best_key:
                best_key = cand_key
                best_rot = cand_rot
                best_xy  = (cand_x, cand_y)

        # aplicar si mejoró
        if best_key < (base_p.y_mm, base_p.x_mm):
            out[i].rot = best_rot
            out[i].x_mm, out[i].y_mm = best_xy

    return out

def attempt_insert_unplaced(remnant, parts_norm, placements,
                             allowed_per_piece=None, step_init_mm=2.0):
    """
    PARCHE TEMPORAL: no-op para evitar dependencias de campos (x_mm/y_mm).
    Si en tu instancia ya están todas las piezas colocadas (placed == total),
    no hace falta intentar insertar nada más.
    """
    return placements



def _outer_pts_from_any(poly_like):
    # lista de (x,y) o dict {"outer":[...]}
    if isinstance(poly_like, dict):
        return poly_like.get("outer", [])
    return poly_like

def _rem_bbox(remnant):
    pts = _outer_pts_from_any(remnant)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)

def _rotate_pts(pts, deg):
    th = math.radians(deg or 0.0)
    ct, st = math.cos(th), math.sin(th)
    return [(ct*x - st*y, st*x + ct*y) for (x,y) in pts]

def _placements_aabb(parts_norm, placements):
    INF = 10**18
    minx = miny =  INF
    maxx = maxy = -INF
    for pl in placements:
        idx = _pl_read(pl, "idx")
        x   = _pl_read(pl, "x")
        y   = _pl_read(pl, "y")
        rot = _pl_read(pl, "rot")
        pts = parts_norm[idx]  # en tu proyecto: lista de (x,y)
        rpts = _rotate_pts(pts, rot)
        for (px, py) in rpts:
            gx, gy = x + px, y + py
            if gx < minx: minx = gx
            if gy < miny: miny = gy
            if gx > maxx: maxx = gx
            if gy > maxy: maxy = gy
    return minx, miny, maxx, maxy

def _max_piece_width(parts_norm, placements):
    w = 0.0
    for pl in placements:
        idx = _pl_read(pl, "idx")
        rot = _pl_read(pl, "rot")
        pts = parts_norm[idx]
        rpts = _rotate_pts(pts, rot)
        xs = [p[0] for p in rpts]
        w = max(w, max(xs) - min(xs))
    return w

def shrink_to_column(remnant, parts_norm, placements, grid_mm,
                     margin_top_mm=0.0, margin_right_mm_min=0.0,
                     iters=8, tol=0.5):
    """
    Minimiza el ANCHO usado desde la izquierda (apilar en columna).
    Reutiliza raster_compact con un margen derecho equivalente al "ancho sobrante".
    """
    rx0, ry0, rx1, ry1 = _rem_bbox(remnant)
    W = rx1 - rx0

    lb = max(5.0, _max_piece_width(parts_norm, placements))
    low  = lb
    high = max(lb, W - margin_right_mm_min)

    best = placements
    _,_,bx1,_ = _placements_aabb(parts_norm, placements)
    bw = bx1 - rx0

    for _ in range(iters):
        target = 0.5*(low + high)
        keep_right = max(0.0, W - target)

        cand = raster_compact(
            remnant_poly=remnant,
            parts_polys=parts_norm,
            placements=best,
            grid_mm=max(0.5, grid_mm),
            keep_margin_right_mm=keep_right,
            keep_margin_top_mm=margin_top_mm,
            max_passes=1
        )
        _,_,cx1,_ = _placements_aabb(parts_norm, cand)
        used_w = cx1 - rx0

        if used_w <= target + tol:
            best, bw = cand, used_w
            high = target
        else:
            low = target

    return best, bw


def _poly_centroid(poly: Polygon) -> Tuple[float,float]:
    A = 0.0; cx = 0.0; cy = 0.0
    n = len(poly)
    for i in range(n):
        x1,y1 = poly[i]
        x2,y2 = poly[(i+1)%n]
        cross = x1*y2 - x2*y1
        A += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    A = A * 0.5
    if abs(A) < 1e-9:
        # polígono degenerado: promedio simple
        xs = sum(p[0] for p in poly)/n
        ys = sum(p[1] for p in poly)/n
        return xs, ys
    cx /= (6.0*A); cy /= (6.0*A)
    return cx, cy

def _nudge_inside(remnant, parts_norm, placements, max_try_mm=0.2):
    """
    PARCHE TEMPORAL: no-op. Evita accesos a .x_mm/.y_mm y deja pasar los placements tal cual.
    Si alguna instancia reporta 'fuera' muy pequeño por tolerancias,
    esto no intentará micro-ajustes (lo haremos luego con una versión agnóstica).
    """
    return placements


# ---------- Orquestador ----------
def refine_from_raster(remnant, parts_norm, placements0, grid_mm,
                       step_init_mm=2.0, allowed_per_piece=None, micro_deg=0.0):
    """
    Pipeline de refinado con presupuesto de tiempo y conmutadores por etapas.
    - Preserva bordes derecho/superior (márgenes) y compacta en columna (opcional).
    - Todo el pipeline se corta al llegar al presupuesto.
    Conmutadores (por variables de entorno):
      MN_BUDGET_S          : segundos totales de refinado (float, defecto 6.0)
      MN_DISABLE_RASTER    : "1" para saltar raster_compact
      MN_ENABLE_COLUMN     : "1" para ejecutar shrink_to_column
      MN_RASTER_PASSES     : nº de pasadas en raster_compact (defecto 1)
    """
    import os, time
    t0 = time.time()
    def _info(stage, **kw):
        d = {"stage": stage, "time_s": time.time() - t0}
        d.update(kw)
        return d

    def time_up():
        return (time.time() - t0) >= float(os.getenv("MN_BUDGET_S", "6.0"))

    DISABLE_RASTER = os.getenv("MN_DISABLE_RASTER", "0") == "1"
    ENABLE_COLUMN  = os.getenv("MN_ENABLE_COLUMN",  "0") == "1"
    RASTER_PASSES  = max(1, int(os.getenv("MN_RASTER_PASSES", "1")))

    # Márgenes para preservar cantos útiles (derecha/arriba)
    MARG_R = 20.0
    MARG_T = 20.0

    # 0) Punto de partida
    refined = placements0

    # A) Compactación por choque (sin raster). Rápido.
    if time_up(): 
        return refined, _info("budget@A")
    refined = compact_solution(remnant, parts_norm, refined, step_init_mm=step_init_mm)

    # B) Squeeze horizontal hacia la izquierda (apila contra x=0)
    if time_up(): 
        return refined, _info("budget@B")

    refined = horizontal_squeeze(remnant, parts_norm, refined, step_init_mm=step_init_mm)

    # C) Deslizamientos a contacto (2 pasadas máx.)
    if time_up(): 
        return refined, _info("budget@C0")

    refined = slide_to_contact(remnant, parts_norm, refined, step_init_mm=step_init_mm,
                               tol_mm=0.05, passes=1)
    if time_up(): 
        return refined, _info("budget@C1")

    refined = slide_to_contact(remnant, parts_norm, refined, step_init_mm=max(1.0, 0.5*step_init_mm),
                               tol_mm=0.03, passes=1)

    # D) Raster compact (aprieta dentro de banda; respeta márgenes). Opcional por conmutador.
    if not DISABLE_RASTER:
        if time_up(): 
            return refined, _info("budget@D0")

        try:
            refined = raster_compact(
                remnant, parts_norm, refined,
                grid_mm=max(0.5, grid_mm),
                keep_margin_right_mm=MARG_R,
                keep_margin_top_mm=MARG_T,
                max_passes=RASTER_PASSES
            )
        except Exception as e:
            print("[WARN] raster_compact desactivado por error:", e)

    # E) Compactación en COLUMNA (minimiza ancho usado desde la izquierda). Opcional.
    if ENABLE_COLUMN and (not time_up()):
        try:
            refined, used_w = shrink_to_column(
                remnant, parts_norm, refined, grid_mm,
                margin_top_mm=MARG_T, margin_right_mm_min=MARG_R,
                iters=1, tol=0.5
            )
        except Exception as e:
            print("[WARN] shrink_to_column desactivado por error:", e)

    # F) Glide para alinear en común línea (una pasada rápida)
    if time_up(): 
        return refined, _info("budget@F")

    refined = commonline_glide(remnant, parts_norm, refined,
                               step_init_mm=max(1.0, 0.5*step_init_mm),
                               ang_eps=0.001, dist_eps=0.05, passes=1)

    # G) Snap a bordes comunes (pequeño ajuste, una pasada)
    if time_up(): 
        return refined, _info("budget@G")

    refined = snap_to_common_edges(remnant, parts_norm, refined,
                                   step_init_mm=max(0.5, 0.25*step_init_mm),
                                   ang_eps=0.001, snap_dist=0.08, min_gain=0.3, passes=1)

    # H) Intentar insertar algún no colocado (si hay). Presupuesto corta si no llega.
    if time_up(): 
        return refined, _info("budget@H")

    refined = attempt_insert_unplaced(remnant, parts_norm, refined,
                                      allowed_per_piece, step_init_mm=max(1.0, 0.5*step_init_mm))

    # I) Empujón final hacia dentro por si algún borde quedó justo
    if not time_up():
        refined = _nudge_inside(remnant, parts_norm, refined, max_try_mm=0.2)

    return refined, _info("done")


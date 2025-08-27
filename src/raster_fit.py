# raster_fit.py — BLF ráster con rotaciones por pieza (allowed_deg)
# Devuelve Top-K soluciones entre semillas; cada solución contiene Placement con idx, x,y (celdas), rot (grados), area (mm^2)

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import time, math, random
import numpy as np
from matplotlib.path import Path as MplPath

@dataclass
class Placement:
    idx: int       # índice de pieza
    rot: float     # grados usados
    x: int         # columna (celdas)
    y: int         # fila (celdas)
    area: float    # área mm^2

# -------------------- utilidades geom/raster --------------------

def poly_area_mm2(poly: np.ndarray) -> float:
    x = poly[:,0]; y = poly[:,1]
    return 0.5*abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def rotate_points(poly: np.ndarray, angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    ca, sa = np.cos(a), np.sin(a)
    R = np.array([[ca, -sa],[sa, ca]], dtype=float)
    return poly @ R.T

def normalize_parts(parts: List[np.ndarray]) -> List[np.ndarray]:
    out=[]
    for P in parts:
        dx = -float(P[:,0].min())
        dy = -float(P[:,1].min())
        out.append(P + np.array([dx,dy]))
    return out

def shift_remnant_to_origin(rem: np.ndarray) -> np.ndarray:
    dx = -float(rem[:,0].min())
    dy = -float(rem[:,1].min())
    return rem + np.array([dx,dy])

def rasterize_polygon(poly_mm: np.ndarray, grid_mm: float, canvas_wh: Tuple[int,int]=None) -> Tuple[np.ndarray, Tuple[int,int]]:
    """
    Devuelve máscara booleana de un polígono en mm en una rejilla de grid_mm.
    Si canvas_wh es None, usa el bbox del polígono. Si no, pinta en un canvas global.
    """
    # bbox en celdas
    minx, miny = poly_mm[:,0].min(), poly_mm[:,1].min()
    maxx, maxy = poly_mm[:,0].max(), poly_mm[:,1].max()
    if canvas_wh is None:
        W = int(math.ceil(max(1.0, (maxx - minx) / grid_mm))) + 1
        H = int(math.ceil(max(1.0, (maxy - miny) / grid_mm))) + 1
        ox, oy = minx, miny
    else:
        W, H = canvas_wh
        ox, oy = 0.0, 0.0

    # coordenadas de centros de píxel
    xs = (np.arange(W) + 0.5) * grid_mm + ox
    ys = (np.arange(H) + 0.5) * grid_mm + oy
    XX, YY = np.meshgrid(xs, ys)
    pts = np.column_stack([XX.ravel(), YY.ravel()])

    path = MplPath(poly_mm)
    inside = path.contains_points(pts)
    mask = inside.reshape(H, W)
    return mask, (W,H)

def make_canvas_from_remnant(rem_mm: np.ndarray, grid_mm: float) -> Tuple[np.ndarray, Tuple[int,int]]:
    # Canvas global del tamaño del bbox del retazo
    R = rem_mm
    W = int(math.ceil((R[:,0].max() - R[:,0].min()) / grid_mm)) + 2
    H = int(math.ceil((R[:,1].max() - R[:,1].min()) / grid_mm)) + 2
    mask_rem, _ = rasterize_polygon(R, grid_mm, canvas_wh=(W,H))
    return mask_rem, (W,H)

# -------------------- BLF por semilla --------------------

def place_piece_blf(rem_mask: np.ndarray, occ: np.ndarray, piece_mask: np.ndarray) -> Tuple[Optional[int], Optional[int]]:
    """
    Escaneo bottom-left: retorna (x,y) donde piece_mask cabe sobre (rem_mask & ~occ), o (None,None) si no hay.
    """
    H, W = rem_mask.shape
    h, w = piece_mask.shape
    if h>H or w>W: return (None,None)
    free = np.logical_and(rem_mask, np.logical_not(occ))
    # Escaneo y->x
    for y in range(0, H - h + 1):
        row_block = free[y:y+h, :]
        for x in range(0, W - w + 1):
            if np.all(row_block[:, x:x+w] | np.logical_not(piece_mask)) and np.all(np.logical_not(occ[y:y+h, x:x+w] & piece_mask)):
                # equivalente a (piece subset de free) y no pisa occ
                return (x, y)
    return (None, None)

def run_blf_seed(rem_mm: np.ndarray,
                 parts_mm: List[np.ndarray],
                 grid_mm: float,
                 rng: random.Random,
                 K: int,
                 allowed_per_piece: Optional[List[List[float]]] = None,
                 rot_set_global: Optional[List[float]] = None,
                 order_mode: str = "random") -> Dict:
    """
    Ejecuta una corrida (semilla fija). Usa rotaciones por pieza si se pasan; si no, usa rot_set_global.
    Retorna dict con util_pct, time_s, seed, placement (lista Placement), etc.
    """
    t0 = time.perf_counter()

    # Normalizaciones
    rem = shift_remnant_to_origin(rem_mm.copy())
    parts = normalize_parts(parts_mm)

    # Canvas del retazo
    rem_mask, (W,H) = make_canvas_from_remnant(rem, grid_mm)
    occ = np.zeros_like(rem_mask, dtype=bool)

    # Precompute máscaras por pieza y por ángulo permitido
    if allowed_per_piece is None:
        allowed_per_piece = [rot_set_global if rot_set_global is not None else [0.0] for _ in parts]

    piece_dict = []  # lista de dicts con {rot: mask}
    for i, P in enumerate(parts):
        entry = {}
        for ang in allowed_per_piece[i]:
            R = rotate_points(P, ang)
            mask, _ = rasterize_polygon(R, grid_mm)  # bbox-local
            entry[float(ang)] = (R, mask)  # guardo polígono rotado y su máscara
        piece_dict.append(entry)

    # Orden de piezas
    idxs = list(range(len(parts)))
    if order_mode == "random":
        rng.shuffle(idxs)
    elif order_mode == "area_desc":
        areas = [poly_area_mm2(p) for p in parts]
        idxs.sort(key=lambda i: -areas[i])

    placements: List[Placement] = []
    placed_area = 0.0
    rem_area = poly_area_mm2(rem)

    for i in idxs:
        ok = False
        best_xy = None; best_ang = None; best_mask = None
        # probamos rotaciones permitidas para esa pieza
        for ang, (polyR, msk) in piece_dict[i].items():
            # try bottom-left
            x, y = place_piece_blf(rem_mask, occ, msk)
            if x is not None:
                best_xy = (x,y); best_ang = ang; best_mask = msk
                ok = True
                break
        if not ok:
            continue
        x,y = best_xy
        h,w = best_mask.shape
        occ[y:y+h, x:x+w] |= best_mask
        A = poly_area_mm2(piece_dict[i][best_ang][0])
        placements.append(Placement(idx=i, rot=float(best_ang), x=x, y=y, area=A))
        placed_area += A

    util = 100.0 * (placed_area / max(rem_area, 1e-9))
    t1 = time.perf_counter()
    return {
        "util_pct": util,
        "time_s": t1 - t0,
        "placement": placements,
    }

# -------------------- Orquestador multi-semilla --------------------

def run_blf_seeds(rem_mm: np.ndarray,
                  parts_mm: List[np.ndarray],
                  grid_mm: float,
                  rot_set: List[float],
                  seeds: int = 12,
                  K: int = 5,
                  order_mode: str = "random",
                  allowed_per_piece: Optional[List[List[float]]] = None):
    """
    Si allowed_per_piece se pasa, tiene prioridad sobre rot_set global.
    Devuelve (topK, ctx) con topK = mejores K por utilización.
    """
    results = []
    for s in range(seeds):
        rng = random.Random(s)
        R = run_blf_seed(rem_mm, parts_mm, grid_mm, rng, K, allowed_per_piece=allowed_per_piece, rot_set_global=rot_set, order_mode=order_mode)
        R["seed"] = s
        results.append(R)

    results.sort(key=lambda d: (-d["util_pct"], d["time_s"]))
    topK = results[:max(1, min(K, len(results)))]
    ctx = {"grid_mm": grid_mm, "seeds": seeds, "order_mode": order_mode}
    return topK, ctx



def _poly_to_mask(poly, x_grid, y_grid):
    """Rellena polígono (lista de (x,y)) en una máscara booleana según rejilla x_grid/y_grid."""
    import matplotlib.path as mpath
    X, Y = np.meshgrid(x_grid, y_grid)
    pts = np.vstack([X.ravel(), Y.ravel()]).T
    path = mpath.Path(poly)
    inside = path.contains_points(pts).reshape(X.shape)
    return inside.astype(np.bool_)

import numpy as np

def _poly_to_mask(poly_world, x_grid, y_grid):
    """Rellena polígono en coordenadas MUNDIALES sobre la rejilla dada."""
    import matplotlib.path as mpath
    X, Y = np.meshgrid(x_grid, y_grid)
    pts = np.vstack([X.ravel(), Y.ravel()]).T
    path = mpath.Path(poly_world)
    inside = path.contains_points(pts).reshape(X.shape)
    return inside.astype(np.bool_)

def raster_compact(remnant_poly, parts_polys, placements, grid_mm=0.5,
                   keep_margin_right_mm=20.0, keep_margin_top_mm=20.0,
                   max_passes=3):
    """
    Compacta por ráster en coordenadas MUNDIALES:
    empuja piezas hacia -x y -y evitando solapes/salidas.
    Protege canto derecho y superior (márgenes para reutilizar material).
    """

    # --- utilidades para leer/escribir fields en placements (dict/dataclass/namedtuple) ---
    XN = {
        "idx": ["idx", "i", "id", "index"],
        "x":   ["x", "cx", "tx", "x_mm"],
        "y":   ["y", "cy", "ty", "y_mm"],
        "rot": ["rot", "theta", "angle", "angle_deg", "r"],
    }
    def _read_field(pl, key):
        if isinstance(pl, dict):
            for k in XN[key]:
                if k in pl: return pl[k]
            raise AttributeError(f"dict placement no tiene {key}")
        for k in XN[key]:
            v = getattr(pl, k, None)
            if v is not None: return v
        if hasattr(pl, "_asdict"):
            d = pl._asdict()
            for k in XN[key]:
                if k in d: return d[k]
        raise AttributeError(f"Placement no expone '{key}'")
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

    # --- rejilla mundial sobre el retazo ---
    xs = [p[0] for p in remnant_poly]; ys = [p[1] for p in remnant_poly]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    nx = max(2, int(np.ceil((xmax - xmin) / grid_mm)) + 1)
    ny = max(2, int(np.ceil((ymax - ymin) / grid_mm)) + 1)
    x_grid = np.linspace(xmin, xmax, nx)
    y_grid = np.linspace(ymin, ymax, ny)

    rem_mask = _poly_to_mask(remnant_poly, x_grid, y_grid)

    # márgenes protegidos (derecha/superior)
    keep_rx = int(np.ceil(keep_margin_right_mm / grid_mm))
    keep_ry = int(np.ceil(keep_margin_top_mm   / grid_mm))
    forbid = np.zeros_like(rem_mask, bool)
    if keep_rx > 0:
        forbid[:, -keep_rx:] = True          # columnas a la derecha
    if keep_ry > 0:
        forbid[-keep_ry:, :] = True          # filas de arriba (y máximo)

    # transforma pieza -> máscara mundial con (x,y,rot) actuales
    def mask_of_piece(idx, x, y, rot):
        poly = parts_polys[idx]
        if (abs(rot) % 360) == 0:
            poly_r = poly
        else:
            th = np.deg2rad(rot); ct, st = np.cos(th), np.sin(th)
            poly_r = [(ct*px - st*py, st*px + ct*py) for (px,py) in poly]
        poly_w = [(px + x, py + y) for (px,py) in poly_r]
        return _poly_to_mask(poly_w, x_grid, y_grid)

    # estado editable (diccionarios simples)
    P = [dict(idx=_read_field(pl,"idx"), x=_read_field(pl,"x"),
              y=_read_field(pl,"y"), rot=_read_field(pl,"rot"))
         for pl in placements]

    # precomputa máscaras actuales
    masks = [mask_of_piece(p["idx"], p["x"], p["y"], p["rot"]) for p in P]

    def can_place(i, newx, newy):
        m = mask_of_piece(P[i]["idx"], newx, newy, P[i]["rot"])
        if m is None: return False
        # salida del retazo o márgenes
        if np.any(m & ~rem_mask): return False
        if np.any(m &  forbid):   return False
        # colisión con otros
        for j in range(len(P)):
            if j == i: continue
            if np.any(m & masks[j]): return False
        return True, m

    # pases: primero LEFT, luego DOWN, repetido
    for _ in range(max_passes):
        moved = False
        # LEFT: ordenar por x para asentar de izq a der
        order = sorted(range(len(P)), key=lambda i: P[i]["x"])
        for i in order:
            while True:
                candx = P[i]["x"] - grid_mm
                ok = can_place(i, candx, P[i]["y"])
                if ok is True or (isinstance(ok, tuple) and ok[0] is True):
                    P[i]["x"] = candx
                    masks[i] = ok[1]
                    moved = True
                else:
                    break
        # DOWN: ordenar por y
        order = sorted(range(len(P)), key=lambda i: P[i]["y"])
        for i in order:
            while True:
                candy = P[i]["y"] - grid_mm
                ok = can_place(i, P[i]["x"], candy)
                if ok is True or (isinstance(ok, tuple) and ok[0] is True):
                    P[i]["y"] = candy
                    masks[i] = ok[1]
                    moved = True
                else:
                    break
        if not moved:
            break

    # devuelve con el MISMO tipo de entrada
    sample = placements[0]
    out = []
    if isinstance(sample, dict):
        for i,p in enumerate(P):
            q = dict(placements[i])
            q[_field_name(sample,"x") or "x"] = p["x"]
            q[_field_name(sample,"y") or "y"] = p["y"]
            out.append(q)
    elif hasattr(sample, "__dataclass_fields__"):
        import dataclasses as _dc
        xname = _field_name(sample, "x") or "x"
        yname = _field_name(sample, "y") or "y"
        for i,p in enumerate(P):
            out.append(_dc.replace(placements[i], **{xname:p["x"], yname:p["y"]}))
    elif hasattr(sample, "_replace") and hasattr(sample, "_fields"):
        xname = _field_name(sample, "x") or "x"
        yname = _field_name(sample, "y") or "y"
        for i,p in enumerate(P):
            out.append(placements[i]._replace(**{xname:p["x"], yname:p["y"]}))
    else:
        for i,p in enumerate(P):
            out.append(dict(idx=p["idx"], x=p["x"], y=p["y"], rot=p["rot"]))
    return out

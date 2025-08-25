"""
raster_fit.py — criba ráster (BLF + seeds + Top-K).
- Rasteriza retazo y piezas en una grilla de grid_mm.
- Coloca con Bottom-Left Fill (BLF) barrido y=0.., x=0.., probando rotaciones discretas.
- Devuelve Top-K por utilización (%) y registra tiempo por seed.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict
import time
import numpy as np
from matplotlib.path import Path as MplPath

@dataclass
class Placement:
    idx: int
    rot: float
    x: int
    y: int
    area: float

def poly_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]; y = poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

def rasterize_polygon(poly_mm: np.ndarray, grid_mm: float, Wmm: float, Hmm: float) -> np.ndarray:
    """Devuelve máscara booleana True=dentro. Origen (0,0) mm en esquina inf-izq."""
    W = max(1, int(np.ceil(Wmm / grid_mm)))
    H = max(1, int(np.ceil(Hmm / grid_mm)))
    xs = (np.arange(W) + 0.5) * grid_mm
    ys = (np.arange(H) + 0.5) * grid_mm
    xv, yv = np.meshgrid(xs, ys, indexing="xy")
    pts = np.c_[xv.ravel(), yv.ravel()]
    p = MplPath(poly_mm)
    inside = p.contains_points(pts, radius=-1e-9)  # incluye borde
    return inside.reshape(H, W)

def rotate_poly(poly: np.ndarray, angle_deg: float) -> np.ndarray:
    ang = np.deg2rad(angle_deg)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return (poly @ R.T)

def shift_to_origin(poly: np.ndarray) -> np.ndarray:
    return poly - poly.min(axis=0, keepdims=True)

def blf_place(rem_mask: np.ndarray, occ: np.ndarray, part_mask: np.ndarray) -> Tuple[int, int] | None:
    """Busca la primera posición (bottom-left) donde part_mask cabe en (rem_mask & ~occ)."""
    H, W = rem_mask.shape
    ph, pw = part_mask.shape
    free = rem_mask & (~occ)
    for y in range(0, H - ph + 1):          # de abajo hacia arriba
        for x in range(0, W - pw + 1):      # de izquierda a derecha
            sub = free[y:y + ph, x:x + pw]
            if sub.shape == part_mask.shape and np.all(part_mask <= sub):
                return (x, y)
    return None

def run_blf_seeds(
    remnant_poly: np.ndarray,
    parts_polys: List[np.ndarray],
    grid_mm: float,
    rot_set: List[float],
    seeds: int = 30,
    K: int = 5,
    order_mode: str = "random"  # "random" | "noisy_area" | "area_desc"
) -> Tuple[List[Dict], Dict]:
    # 1) Normalizar retazo al origen (soporta SVGs desplazados)
    rem0 = shift_to_origin(remnant_poly)
    Wmm = rem0[:, 0].max() - rem0[:, 0].min()
    Hmm = rem0[:, 1].max() - rem0[:, 1].min()
    Rmask = rasterize_polygon(rem0, grid_mm, Wmm, Hmm)
    H, W = Rmask.shape

    # 2) Precompute áreas y máscaras por rotación con bbox ajustada
    parts_areas: List[float] = []
    parts_masks: List[List[np.ndarray]] = []
    for poly in parts_polys:
        a = poly_area(poly)
        parts_areas.append(a)
        rots = []
        base = shift_to_origin(poly)  # normaliza a origen
        for ang in rot_set:
            rp = rotate_poly(base, ang)
            rp = shift_to_origin(rp)
            wmm = max(grid_mm, rp[:, 0].max() - rp[:, 0].min())
            hmm = max(grid_mm, rp[:, 1].max() - rp[:, 1].min())
            rots.append(rasterize_polygon(rp, grid_mm, wmm, hmm))
        parts_masks.append(rots)

    candidates = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        order = list(range(len(parts_polys)))

        # === Diversificación entre seeds ===
        if order_mode == "area_desc":
            order.sort(key=lambda i: (-parts_areas[i], rng.random()))
        elif order_mode == "noisy_area":
            def noisy_key(i):
                noise = 1.0 + 0.20 * rng.standard_normal()
                return -parts_areas[i] * noise
            order.sort(key=lambda i: (noisy_key(i), rng.random()))
        else:  # "random"
            rng.shuffle(order)

        occ = np.zeros_like(Rmask, dtype=bool)
        placement: List[Placement] = []
        placed_area = 0.0

        t0 = time.perf_counter()
        for i in order:
            placed = False
            # barajar orden de rotaciones por pieza en cada seed
            rot_indices = list(range(len(rot_set)))
            rng.shuffle(rot_indices)
            for ri in rot_indices:
                ang = rot_set[ri]
                pmask = parts_masks[i][ri]
                pos = blf_place(Rmask, occ, pmask)
                if pos is not None:
                    x, y = pos
                    ph, pw = pmask.shape
                    occ[y:y + ph, x:x + pw] |= pmask
                    placement.append(Placement(idx=i, rot=ang, x=x, y=y, area=parts_areas[i]))
                    placed_area += parts_areas[i]
                    placed = True
                    break
            if not placed:
                continue

        # 3) Utilización con área poligonal exacta (independiente de grid_mm)
        rem_area_mm2 = poly_area(rem0)
        util = 100.0 * (placed_area / rem_area_mm2) if rem_area_mm2 > 0 else 0.0

        t1 = time.perf_counter()
        candidates.append({
            "seed": s,
            "util_pct": util,
            "time_s": t1 - t0,
            "placement": placement
        })

    candidates.sort(key=lambda c: (-c["util_pct"], c["time_s"]))
    ctx = {"H": H, "W": W, "grid_mm": grid_mm, "rem_mask": Rmask}
    return candidates[:K], ctx

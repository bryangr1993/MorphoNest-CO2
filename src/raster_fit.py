# raster_fit.py
from typing import List, Tuple, Dict, Any
import numpy as np, math, random
from matplotlib.path import Path as _MPPath

# helpers de placement (import seguro + fallback)
try:
    from refine_demo import _pl_read, _pl_make_like
except Exception:
    def _pl_read(p):
        if isinstance(p, dict):
            idx = p.get('idx', p.get('id', p.get('i', 0)))
            rot = float(p.get('rot', p.get('rotation_deg', 0.0)) or 0.0)
            x = float(p.get('x_mm', p.get('x', 0.0)))
            y = float(p.get('y_mm', p.get('y', 0.0)))
            return int(idx), rot, x, y
        idx = int(getattr(p, 'idx', getattr(p, 'id', getattr(p, 'i', 0))))
        rot = float(getattr(p, 'rot', getattr(p, 'rotation_deg', 0.0)) or 0.0)
        x = float(getattr(p, 'x_mm', getattr(p, 'x', 0.0)))
        y = float(getattr(p, 'y_mm', getattr(p, 'y', 0.0)))
        return idx, rot, x, y
    def _pl_make_like(sample, x_mm, y_mm):
        if isinstance(sample, dict):
            q = dict(sample)
            if 'x_mm' in q and 'y_mm' in q:
                q['x_mm'], q['y_mm'] = float(x_mm), float(y_mm)
            elif 'x' in q and 'y' in q:
                q['x'], q['y'] = float(x_mm), float(y_mm)
            else:
                q['x_mm'], q['y_mm'] = float(x_mm), float(y_mm)
            return q
        import copy as _copy
        q = _copy.copy(sample)
        if hasattr(q, '__dict__'):
            if hasattr(q, 'x_mm') and hasattr(q, 'y_mm'):
                q.x_mm, q.y_mm = float(x_mm), float(y_mm)
            elif hasattr(q, 'x') and hasattr(q, 'y'):
                q.x, q.y = float(x_mm), float(y_mm)
            else:
                setattr(q, 'x_mm', float(x_mm)); setattr(q, 'y_mm', float(y_mm))
            return q
        return {'like': type(sample).__name__, 'x_mm': float(x_mm), 'y_mm': float(y_mm)}

class SeedPl:
    __slots__ = ("idx","rot","x","y","area")
    def __init__(self, idx, rot, x, y, area):
        self.idx = int(idx); self.rot = float(rot)
        self.x = float(x); self.y = float(y); self.area = float(area)

def _aabb_wh(poly: np.ndarray) -> Tuple[float,float]:
    xs, ys = poly[:,0], poly[:,1]
    return float(xs.max()-xs.min()), float(ys.max()-ys.min())

def _poly_area(poly: np.ndarray) -> float:
    x, y = poly[:,0], poly[:,1]
    return 0.5*abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

def _pick_rot(allowed: List[float], prefer_90: bool) -> float:
    if not allowed: return 0.0
    S = {float(a)%360.0 for a in allowed}
    if 0.0 in S and 90.0 in S:
        return 90.0 if prefer_90 else 0.0
    if 0.0 in S: return 0.0
    if 90.0 in S: return 90.0
    return sorted(S)[0]

def _score_bbox(placements: List[SeedPl], parts_wh: List[Tuple[float,float]], grid_mm: float) -> float:
    if not placements: return 0.0
    xs, ys, xs2, ys2 = [], [], [], []
    for pl in placements:
        w, h = parts_wh[pl.idx]
        w, h = (h, w) if abs((pl.rot % 180.0) - 90.0) < 1e-9 else (w, h)
        xs.append(pl.x); ys.append(pl.y)
        xs2.append(pl.x + w/grid_mm); ys2.append(pl.y + h/grid_mm)
    W = (max(xs2)-min(xs)); H = (max(ys2)-min(ys))
    return float(W*H*(grid_mm**2))

def run_blf_seeds(rem_np: np.ndarray,
                  parts_np: List[np.ndarray],
                  grid_mm: float,
                  rot_set_global: List[int],
                  seeds: int = 12,
                  K: int = 5,
                  order_mode: str = "random",
                  allowed_per_piece: List[List[float]] = None) -> Tuple[List[Dict[str,Any]], Dict[str,Any]]:
    rem_w = float(rem_np[:,0].max() - rem_np[:,0].min())
    rem_h = float(rem_np[:,1].max() - rem_np[:,1].min())
    parts_area = [ _poly_area(P) for P in parts_np ]
    parts_wh   = [ _aabb_wh(P) for P in parts_np ]
    cont_area  = max(1e-9, rem_w*rem_h)
    n = len(parts_np)
    idxs = list(range(n))

    def order_for_seed(s):
        if order_mode == "area_desc":
            return sorted(idxs, key=lambda i: parts_area[i], reverse=True)
        random.seed(s); out = idxs[:]; random.shuffle(out); return out

    def pack(seed_id: int):
        order = order_for_seed(seed_id)
        gx = gy = 0.0; row_h = 0.0; used_area = 0.0
        pl: List[SeedPl] = []
        x0 = float(rem_np[:,0].min()); y0 = float(rem_np[:,1].min())
        max_cells_w = max(1.0, (rem_w / grid_mm))
        for i in order:
            w, h = parts_wh[i]
            allow = allowed_per_piece[i] if allowed_per_piece is not None and i < len(allowed_per_piece) else rot_set_global
            rot = _pick_rot(allow, prefer_90=False)
            if abs((rot % 180.0) - 90.0) < 1e-9: w, h = h, w
            gw = max(1.0, round(w / grid_mm)); gh = max(1.0, round(h / grid_mm))
            if gx + gw > max_cells_w and gx > 0:
                gx = 0.0; gy += row_h; row_h = 0.0
            pl.append(SeedPl(i, rot, x0/grid_mm + gx, y0/grid_mm + gy, parts_area[i]))
            used_area += parts_area[i]; gx += gw; row_h = max(row_h, gh)
        util = 100.0 * used_area / cont_area
        score = _score_bbox(pl, parts_wh, grid_mm)
        return {"placement": pl, "util_pct": util, "seed": seed_id, "score": score}

    cands = [pack(s) for s in range(max(1, seeds))]
    cands.sort(key=lambda d: (d["score"], -d["util_pct"]))
    topK = cands[:max(1, K)]
    for d in topK:
        for p in d["placement"]:
            p.x = float(p.x); p.y = float(p.y)
    return topK, {}

# --------- compactación ráster (left+down, con márgenes) ----------
def raster_compact(remnant, parts_norm, placements,
                   grid_mm: float,
                   keep_margin_right_mm: float = 0.0,
                   keep_margin_top_mm: float = 0.0,
                   max_passes: int = 2):
    xs = [p[0] for p in remnant]; ys = [p[1] for p in remnant]
    x0, x1 = float(min(xs)), float(max(xs)); y0, y1 = float(min(ys)), float(max(ys))
    W = int(math.ceil((x1 - x0) / grid_mm)); H = int(math.ceil((y1 - y0) / grid_mm))
    keepR = int(round(max(0.0, keep_margin_right_mm) / grid_mm))
    keepT = int(round(max(0.0, keep_margin_top_mm) / grid_mm))
    W_eff = max(1, W - keepR); H_eff = max(1, H - keepT)
    occ = np.zeros((H_eff, W_eff), dtype=bool)

    def rot_poly(P, deg):
        if not deg: return [(float(x), float(y)) for (x,y) in P]
        th = math.radians(deg); ct, st = math.cos(th), math.sin(th)
        return [(ct*x - st*y, st*x + ct*y) for (x,y) in P]

    def bbox(P):
        xs=[p[0] for p in P]; ys=[p[1] for p in P]
        return min(xs), min(ys), max(xs), max(ys)

    # oversampling k×k por celda
    def mask_from_poly(P, k=3):
        xmin,ymin,xmax,ymax = bbox(P)
        w = max(1, int(math.ceil((xmax - xmin)/grid_mm)))
        h = max(1, int(math.ceil((ymax - ymin)/grid_mm)))
        ux = (np.arange(w*k)+(0.5))/k*grid_mm + xmin
        uy = (np.arange(h*k)+(0.5))/k*grid_mm + ymin
        XX,YY = np.meshgrid(ux, uy)
        pts = np.c_[XX.ravel(), YY.ravel()]
        inside = _MPPath(P).contains_points(pts).reshape((h*k, w*k))
        m = inside.reshape(h, k, w, k).any(axis=(1,3))
        return m, xmin, ymin, w, h

    pre = []
    for pl in placements:
        idx, rot, x_mm, y_mm = _pl_read(pl)
        Prot = rot_poly(parts_norm[idx], rot)
        m, xmin, ymin, mw, mh = mask_from_poly(Prot)
        pre.append((idx, rot, x_mm, y_mm, m, xmin, ymin, mw, mh))
    N = len(pre)

    def clamp(i,j,mh,mw):
        return max(0, min(i, H_eff-mh)), max(0, min(j, W_eff-mw))

    def ij_from_xy(x_mm, y_mm, xmin, ymin):
        gx = (x_mm + xmin - x0) / grid_mm
        gy = (y_mm + ymin - y0) / grid_mm
        return int(math.floor(gy)), int(math.floor(gx))

    def collide(m, i, j):
        if i<0 or j<0 or i+m.shape[0]>H_eff or j+m.shape[1]>W_eff: return True
        sub = occ[i:i+m.shape[0], j:j+m.shape[1]]
        return np.any(sub & m)

    def paint(m, i, j, val=True):
        di = min(m.shape[0], H_eff - i)
        dj = min(m.shape[1], W_eff - j)
        if di <= 0 or dj <= 0: return
        m2 = m[:di, :dj]
        sub = occ[i:i+di, j:j+dj]
        if val:
            occ[i:i+di, j:j+dj] = (sub | m2)
        else:
            sub[m2] = False
            occ[i:i+di, j:j+dj] = sub

    IJ = [[0,0] for _ in range(N)]
    placed = [False]*N

    # inicializa ocupación (con búsqueda de hueco). si no cabe, no se pinta.
    for k in range(N):
        idx,rot,x,y,m,xmin,ymin,mw,mh = pre[k]
        i0,j0 = clamp(*ij_from_xy(x,y,xmin,ymin), mh, mw)
        if mw > W_eff or mh > H_eff:
            IJ[k] = [i0, j0]; placed[k] = False
            continue
        ii, jj = i0, j0
        if collide(m, ii, jj):
            found = False
            for ii in range(0, H_eff - mh + 1):
                for jj in range(0, W_eff - mw + 1):
                    if not collide(m, ii, jj):
                        found = True; break
                if found: break
            if not found:
                IJ[k] = [i0, j0]; placed[k] = False
                continue
        paint(m, ii, jj, True)
        IJ[k] = [ii, jj]; placed[k] = True

    order = [k for k in range(N) if placed[k]]

    for _ in range(max(1, int(max_passes))):
        for k in sorted(order, key=lambda t: IJ[t][1]):  # izquierda
            idx,rot,_,_,m,xmin,ymin,mw,mh = pre[k]; i,j = IJ[k]
            paint(m, i, j, False)
            while j>0 and not collide(m, i, j-1): j -= 1
            paint(m, i, j, True); IJ[k] = [i, j]
        for k in sorted(order, key=lambda t: IJ[t][0]):  # abajo
            idx,rot,_,_,m,xmin,ymin,mw,mh = pre[k]; i,j = IJ[k]
            paint(m, i, j, False)
            while i>0 and not collide(m, i-1, j): i -= 1
            paint(m, i, j, True); IJ[k] = [i, j]

    out = []
    for k in range(N):
        idx, rot, x_old, y_old, m, xmin, ymin, mw, mh = pre[k]
        if placed[k]:
            x_min_world = x0 + IJ[k][1]*grid_mm
            y_min_world = y0 + IJ[k][0]*grid_mm
            x_mm = x_min_world - xmin
            y_mm = y_min_world - ymin
        else:
            x_mm, y_mm = x_old, y_old
        sample = placements[k]
        out.append(_pl_make_like(sample, x_mm, y_mm))
    return out

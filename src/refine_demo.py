# refine_demo.py — MorphoNest-CO2
# Ejecuta el pipeline de refinamiento:
#  - Carga instancia .mn2.json
#  - Genera placement semilla (shelf/simple) con raster_fit.run_blf_seeds
#  - Llama a nfp_refine.refine_from_raster (firma flexible)
#  - Dibuja overlay y reporta métricas
#
# Requisitos opcionales: pyclipper (para medir fuera/solape con tolerancia)
# Si no está instalado, se omite esa verificación sin romper la corrida.

import os, sys, math, json, time, copy, dataclasses, csv
from typing import Tuple, Any, List, Dict, Optional

import numpy as np
import matplotlib.pyplot as plt
from debug_tools import DebugTracer

# --------------------- Imports del proyecto (solo locales) ---------------------
# Asegura que 'src' esté en sys.path si ejecutas este archivo desde la raíz del repo.
if __name__ == "__main__":
    here = os.path.dirname(__file__)
    if here not in sys.path:
        sys.path.append(here)

from datasets import load_instance
from raster_fit import run_blf_seeds
from nfp_refine import refine_from_raster, normalize_parts

# --------------------- Flags de entorno (opcional) -----------------------------
# Apilado en columna y márgenes se leen EN nfp_refine (MN_ENABLE_COLUMN, etc.)
# Aquí solo exponemos micro_deg por si deseas forzarlo.
ENV_MICRO_DEG = float(os.getenv("MN_MICRO_DEG", "2.0"))

# --------------------- Escala para clipper (si disponible) ---------------------
SCALE = 1000.0  # 1 mm -> 1000 unidades enteras

# --------------------- Helpers de placement (única fuente) ---------------------
def _pl_read(p) -> Tuple[int, float, float, float]:
    """Devuelve (idx, rot_deg, x_mm, y_mm) sin asumir tipo/campos."""
    if isinstance(p, dict):
        idx = p.get('idx', p.get('id', p.get('i', p.get('index', 0))))
        rot = p.get('rot', p.get('rotation_deg', p.get('theta', p.get('angle_deg', 0.0)))) or 0.0
        x = p.get('x_mm', p.get('x', p.get('cx', p.get('tx', 0.0))))
        y = p.get('y_mm', p.get('y', p.get('cy', p.get('ty', 0.0))))
        return int(idx), float(rot), float(x), float(y)

    if dataclasses.is_dataclass(p):
        return _pl_read(dataclasses.asdict(p))

    if hasattr(p, '_asdict'):  # namedtuple
        return _pl_read(p._asdict())

    # objeto con atributos
    def _attr(*names, default=None):
        for n in names:
            if hasattr(p, n):
                return getattr(p, n)
        return default

    idx = _attr('idx','id','i','index', default=0)
    rot = float(_attr('rot','rotation_deg','theta','angle_deg','r', default=0.0))
    x = float(_attr('x_mm','x','cx','tx', default=0.0))
    y = float(_attr('y_mm','y','cy','ty', default=0.0))
    return int(idx), rot, x, y


def _pl_make_like(sample: Any, x_mm: float, y_mm: float):
    """Clona el placement manteniendo su “tipo” y actualiza coordenadas."""
    if isinstance(sample, dict):
        q = dict(sample)
        if 'x_mm' in q and 'y_mm' in q:
            q['x_mm'], q['y_mm'] = float(x_mm), float(y_mm)
        elif 'x' in q and 'y' in q:
            q['x'], q['y'] = float(x_mm), float(y_mm)
        else:
            q['x_mm'], q['y_mm'] = float(x_mm), float(y_mm)
        return q

    if dataclasses.is_dataclass(sample):
        fields = {f.name for f in dataclasses.fields(sample)}
        kwargs = {f: getattr(sample, f) for f in fields}
        if 'x_mm' in fields and 'y_mm' in fields:
            kwargs['x_mm'], kwargs['y_mm'] = float(x_mm), float(y_mm)
            return type(sample)(**kwargs)
        if 'x' in fields and 'y' in fields:
            kwargs['x'], kwargs['y'] = float(x_mm), float(y_mm)
            return type(sample)(**kwargs)
        kwargs['x_mm'], kwargs['y_mm'] = float(x_mm), float(y_mm)
        return kwargs  # fallback dict-like

    if hasattr(sample, '_asdict') and hasattr(sample, '_replace'):
        d = sample._asdict()
        if 'x_mm' in d and 'y_mm' in d:
            d['x_mm'], d['y_mm'] = float(x_mm), float(y_mm)
        elif 'x' in d and 'y' in d:
            d['x'], d['y'] = float(x_mm), float(y_mm)
        else:
            d['x_mm'], d['y_mm'] = float(x_mm), float(y_mm)
        return sample._replace(**d)

    q = copy.copy(sample)
    if hasattr(q, '__dict__'):
        if hasattr(q, 'x_mm') and hasattr(q, 'y_mm'):
            q.x_mm, q.y_mm = float(x_mm), float(y_mm)
        elif hasattr(q, 'x') and hasattr(q, 'y'):
            q.x, q.y = float(x_mm), float(y_mm)
        else:
            setattr(q, 'x_mm', float(x_mm)); setattr(q, 'y_mm', float(y_mm))
        return q

    return {'like': type(sample).__name__, 'x_mm': float(x_mm), 'y_mm': float(y_mm)}


# --------------------- Utilidades geométricas ---------------------
def _outer(poly):
    # admite lista [(x,y),...] o dict {"outer":[...]}
    if isinstance(poly, dict):
        return poly.get("outer", [])
    return poly

def _poly_area(P):
    a = 0.0
    for i in range(len(P)):
        x1, y1 = P[i]
        x2, y2 = P[(i + 1) % len(P)]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5

def _aabb_of_polys(polys: List[List[Tuple[float,float]]]) -> Tuple[float,float,float,float]:
    xs, ys = [], []
    for P in polys:
        xs.extend([p[0] for p in P])
        ys.extend([p[1] for p in P])
    if not xs:
        return (0.0, 0.0, 0.0, 0.0)
    return (min(xs), min(ys), max(xs), max(ys))

def _cutting_length(polys: List[List[Tuple[float,float]]]) -> float:
    L = 0.0
    for poly in polys:
        for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
            L += math.hypot(x2 - x1, y2 - y1)
    return L

def _auto_grid_mm(area_mm2: float, target_cells: float = 3_000_000) -> float:
    # Aproxima un grid para robustez geométrica; redondea a múltiplos de 0.5 mm
    g = math.sqrt(max(area_mm2, 1.0) / target_cells)
    return max(0.5, round(g * 2) / 2)



def _aabb_wh(P):
    xs=[x for x,_ in P]; ys=[y for _,y in P]
    x0,x1=min(xs),max(xs); y0,y1=min(ys),max(ys)
    return (x1-x0, y1-y0)

def plan_band_and_stripes(remnant, parts_norm, grid_mm=1.0, allowed_per_piece=None):
    # contenedor
    xs=[x for x,_ in remnant]; ys=[y for _,y in remnant]
    X0,X1=min(xs),max(xs); Y0,Y1=min(ys),max(ys)
    Wc, H = (X1-X0), (Y1-Y0)

    def best_aabb_wh(i):
        # respeta rotaciones permitidas (dagli: 0/180)
        rots = allowed_per_piece[i] if (allowed_per_piece and i < len(allowed_per_piece) and allowed_per_piece[i]) else (0.0,180.0)
        best=None
        for r in rots:
            P = parts_norm[i]
            # rotación entera 0/180: el AABB no cambia vs 90° inexistente
            xs=[x for x,_ in P]; ys=[y for _,y in P]
            w,h=(max(xs)-min(xs), max(ys)-min(ys))
            sc=(w,h)
            if (best is None) or (sc<best[0]): best=(sc,w,h)
        return best[1], best[2]

    widths=[]; heights=[]; w_max=0.0; area_parts=0.0
    for i,P in enumerate(parts_norm):
        w,h = best_aabb_wh(i)
        widths.append(w); heights.append(h)
        if w>w_max: w_max=w
        # área geométrica
        s=0.0
        for k in range(len(P)):
            x1,y1=P[k]; x2,y2=P[(k+1)%len(P)]
            s += x1*y2 - x2*y1
        area_parts += abs(s)*0.5

    # densidad esperada (puedes ajustar)
    rho   = float(os.getenv("MN_RHO_EST","0.78"))
    slack = float(os.getenv("MN_BAND_SLACK","1.06"))
    stripe_min_w = float(os.getenv("MN_STRIPE_MIN_W_MM","0"))
    stripe_min_w = max(stripe_min_w, w_max + grid_mm)  # franja nunca < pieza más ancha

    # ancho por área
    Wb_area = (area_parts / max(H,1e-9)) / max(rho,1e-6) * slack
    Wb      = min(Wc, max(stripe_min_w, Wb_area))

    # nº franjas S: si el ancho de banda ya es ~una franja grande, usa S=1
    force_S = os.getenv("MN_FORCE_STRIPES")
    if force_S is not None and force_S.strip():
        S = max(1, int(force_S))
    else:
        # sw tentativo: al menos stripe_min_w
        S = max(1, int(Wb // stripe_min_w))
        if S < 1: S = 1
        # verifica capacidad por altura con best-fit
        def feasible(S_):
            sw = Wb / float(S_)
            if max(widths) > sw + 1e-9: 
                return False
            fill=[0.0]*S_
            for h in sorted(heights, reverse=True):
                j=min(range(S_), key=lambda k: fill[k])
                fill[j]+=h
            return max(fill) <= H + 1e-9
        # intenta bajar S para quedar factible y no sobredividir
        while S > 1 and feasible(S-1):
            S -= 1

        # límite de intentos para evitar loops
        max_tries = int(os.getenv("MN_S_TRIES_MAX", "32"))
        tries = 0
        while not feasible(S):
            S += 1
            tries += 1
            # si la celda se hace más angosta que la pieza más ancha, no seguir
            sw = Wb / float(S)
            if sw < w_max + grid_mm - 1e-9:
                S = max(1, S - 1)
                break
            if tries >= max_tries:
                break

    # clamp final por contenedor / mínimo
    S = max(1, min(S, int(max(1, Wb // stripe_min_w)) if stripe_min_w > 0 else 8))
    return Wb, S


def _make_band_left(rem, parts_norm, slack=1.10, grid_mm=1.0, allowed_per_piece=None):
    Wb, S = plan_band_and_stripes(rem, parts_norm, grid_mm=grid_mm, allowed_per_piece=allowed_per_piece)
    # override manual opcional
    w_abs = float(os.getenv("MN_BAND_TARGET_W_MM","0"))
    if w_abs > 0:
        Wb = min(Wb, w_abs)

    xs=[x for x,_ in rem]; ys=[y for _,y in rem]
    H = max(ys)-min(ys)
    band = [(0,0),(Wb,0),(Wb,H),(0,H)]

    # fija MN_STRIPES (para stripe_pack_in_band)
    os.environ["MN_STRIPES"]=str(S)
    return band



def _build_absolute_polys(parts_norm: List[List[Tuple[float,float]]],
                          placements: List[Any]) -> List[List[Tuple[float,float]]]:
    out = []
    for pl in placements:
        idx, rot_deg, x_mm, y_mm = _pl_read(pl)
        base = np.asarray(parts_norm[idx], dtype=float)
        if rot_deg:
            a = math.radians(rot_deg)
            R = np.array([[math.cos(a), -math.sin(a)],
                          [math.sin(a),  math.cos(a)]], dtype=float)
            base = (base @ R.T)
        P = (base + np.array([x_mm, y_mm], dtype=float)).tolist()
        out.append([ (float(x), float(y)) for (x,y) in P ])
    return out


# --------------------- Medición de “fuera/solape” (tolerante) ------------------
def _measure_outside_overlap(remnant: List[Tuple[float,float]],
                             polys: List[List[Tuple[float,float]]],
                             tol_mm: float = 0.10) -> Tuple[Optional[float], Optional[float]]:
    """
    Si pyclipper está disponible: calcula área fuera y solape (mm^2) con tolerancia.
    Si no, retorna (None, None) y se omite la verificación.
    """
    try:
        import pyclipper as pc
    except Exception:
        return None, None

    def to_clip(poly):
        return [(int(round(x*SCALE)), int(round(y*SCALE))) for (x,y) in poly]

    # Offset negativo ligero para admitir tangencias
    rem_clip = to_clip(remnant)
    if tol_mm > 0:
        co = pc.PyclipperOffset()
        co.AddPath(rem_clip, pc.JT_MITER, pc.ET_CLOSEDPOLYGON)
        reduced = co.Execute(-int(round(tol_mm * SCALE)))
        if reduced:
            rem_clip = reduced[0]

    # Área total de piezas
    total_area = sum(_poly_area(P) for P in polys)

    # Intersección con contenedor
    C = pc.Pyclipper()
    C.AddPaths([to_clip(P) for P in polys], pc.PT_SUBJECT, True)
    C.AddPath(rem_clip, pc.PT_CLIP, True)
    inter = C.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    inside_area = sum(abs(pc.Area(p)) for p in inter) / (SCALE*SCALE)

    outside = max(0.0, total_area - inside_area)

    # Solape entre piezas
    overlap = 0.0
    for i in range(len(polys)):
        for j in range(i+1, len(polys)):
            C2 = pc.Pyclipper()
            C2.AddPath(to_clip(polys[i]), pc.PT_SUBJECT, True)
            C2.AddPath(to_clip(polys[j]), pc.PT_CLIP, True)
            ij = C2.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
            overlap += sum(abs(pc.Area(p)) for p in ij) / (SCALE*SCALE)

    return outside, overlap


def _draw_bands(ax, band_poly, stripe_info, color="#1f77b4"):
    if not band_poly: 
        return
    # contorno de la banda
    bx = [p[0] for p in band_poly] + [band_poly[0][0]]
    by = [p[1] for p in band_poly] + [band_poly[0][1]]
    ax.plot(bx, by, linewidth=3, alpha=0.35, color=color)

    # franjas (si hay stripe_info)
    if stripe_info:
        x0 = float(stripe_info.get("x0", 0.0))
        sw = float(stripe_info.get("sw", 0.0))
        S  = int(stripe_info.get("S", 0))
        ys = [p[1] for p in band_poly]
        y_min, y_max = min(ys), max(ys)
        for i in range(1, S):
            x = x0 + i*sw
            ax.plot([x, x], [y_min, y_max], linestyle="--", linewidth=1.0, alpha=0.35, color=color)


# --------------------- Visualización ---------------------
def _draw_overlay(remnant: List[Tuple[float,float]],
                  polys_before: List[List[Tuple[float,float]]],
                  polys_after:  List[List[Tuple[float,float]]],
                  outpath: str,
                  band_poly=None,
                  stripe_info=None):
    os.makedirs(os.path.dirname(outpath), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor("#f5f7fb")

    R = np.asarray(remnant, dtype=float)
    ax.plot(np.r_[R[:,0],R[0,0]],
            np.r_[R[:,1],R[0,1]],
            color="#2155bf", lw=2.0, label="remnant")

    for poly in polys_before:
        P = np.asarray(poly, dtype=float)
        ax.plot(np.r_[P[:,0],P[0,0]], np.r_[P[:,1],P[0,1]],
                lw=0.8, color="tab:gray", alpha=0.7)

    for poly in polys_after:
        P = np.asarray(poly, dtype=float)
        ax.plot(np.r_[P[:,0],P[0,0]], np.r_[P[:,1],P[0,1]],
                lw=2.2, color="tab:orange", alpha=0.9)

    # --- Dibuja banda y franjas ---
    _draw_bands(ax, band_poly, stripe_info)

    ax.margins(0.02)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


# --------------------- Lectura de llaves opcionales de .mn2.json ---------------
def _maybe_read_meta(inst_path: str) -> Dict[str, Any]:
    """Lee grid_mm, micro_deg y rotaciones permitidas por pieza si están en el .mn2.json"""
    meta = {"grid_mm": None, "micro_deg": None, "allowed_per_piece": None}
    try:
        with open(inst_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        meta["grid_mm"] = data.get("grid_mm", None)
        meta["micro_deg"] = data.get("micro_deg", None)
        if "parts" in data:
            per_piece = []
            for p in data["parts"]:
                qty = int(p.get("count", p.get("qty", 1)))
                degs = p.get("allowed_deg", p.get("rotations", [0.0]))
                if isinstance(degs, (int,float)):
                    degs = [float(degs)]
                elif isinstance(degs, list):
                    degs = [float(d) for d in degs]
                else:
                    degs = [0.0]
                degs = sorted({float(d) % 360.0 for d in degs})
                for _ in range(max(1, qty)):
                    per_piece.append(degs or [0.0])
            meta["allowed_per_piece"] = per_piece if per_piece else None
    except Exception:
        pass
    return meta



def _width(poly):
    xs=[x for x,_ in poly]
    return max(xs)-min(xs)

def _height(poly):
    ys=[y for _,y in poly]
    return max(ys)-min(ys)

# En refine_demo.py, reemplaza _make_band_left_with_width por esta versión:

def _make_band_left_with_width(remnant, width_mm):
    """Intersección del remanente con una banda vertical [x_min, x_min+width_mm]."""
    try:
        import pyclipper as pc
    except Exception:
        # Fallback: rectángulo (sirve en contenedores rectangulares)
        H = _height(remnant)
        w = max(0.0, min(width_mm, _width(remnant)))
        return [(0,0),(w,0),(w,H),(0,H)]

    xs=[x for x,_ in remnant]; ys=[y for _,y in remnant]
    X0,X1 = min(xs), max(xs); Y0,Y1 = min(ys), max(ys)
    w = max(0.0, min(width_mm, X1-X0))

    # slab como rectángulo cerrado
    band_rect = [(X0, Y0),(X0+w, Y0),(X0+w, Y1),(X0, Y1)]
    S = int(float(os.getenv("MN_CLIP_SCALE", "10000")))
    R = [(int(round(x*S)), int(round(y*S))) for (x,y) in remnant]
    B = [(int(round(x*S)), int(round(y*S))) for (x,y) in band_rect]

    c = pc.Pyclipper()
    c.AddPath(R, pc.PT_SUBJECT, True)
    c.AddPath(B, pc.PT_CLIP, True)
    inter = c.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    if not inter:
        # no hay intersección: vuelve a una banda mínima “segura”
        H = _height(remnant)
        return [(0,0),(w,0),(w,H),(0,H)]
    # toma el primer polígono resultante (o el de mayor área)
    def area(p): return abs(pc.Area(p))
    P = max(inter, key=area)
    return [(p[0]/S, p[1]/S) for p in P]


# --------------------- MAIN ---------------------
def main(inst_path: str,
         seeds: int = 12,
         K: int = 5,
         order_mode: str = "random",
         root: str = "."):
    t0 = time.time()

    # 1) Carga dataset
    rem_raw, parts_raw = load_instance(inst_path)
    remnant = _outer(rem_raw)
    rem_np  = np.array(remnant, dtype=float)

    # 2) Normaliza piezas (expande 'count' si viene en parts_raw)
    parts_norm = normalize_parts(parts_raw)

    # 3) Parámetros (grid/micro)
    meta = _maybe_read_meta(inst_path)
    area_mm2 = _poly_area(remnant)
    grid_mm  = float(meta["grid_mm"]) if meta["grid_mm"] is not None else _auto_grid_mm(area_mm2)
    micro_deg = float(meta["micro_deg"]) if meta["micro_deg"] is not None else ENV_MICRO_DEG

    # 4) Rotaciones permitidas por pieza (si vienen); si no, usa set global simple
    allowed_per_piece = meta["allowed_per_piece"]
    # Semillero robusto por defecto; si hay restricciones por pieza, las pasa allowed_per_piece
    rot_set_global = [0, 180]


    # 5) Banda efectiva a la izquierda (obliga a formar filas)
    os.environ.setdefault("MN_STRIPE_MIN_W_MM", "14")  # que ninguna franja sea más angosta que la pieza más ancha típica
    os.environ.setdefault("MN_RHO_EST", "0.78")
    remnant_band = _make_band_left(remnant, parts_norm, slack=1.08, grid_mm=grid_mm, allowed_per_piece=allowed_per_piece)
    bx = max(x for x,_ in remnant_band) - min(x for x,_ in remnant_band)
    print(f"[band] planned_w={bx:.2f}  stripes={os.getenv('MN_STRIPES')}")

    rem_np_band  = np.array(remnant_band, dtype=float)
    bx = max(x for x,_ in remnant_band) - min(x for x,_ in remnant_band)
    print(f"[band] width_mm={bx:.2f}")

    # Semillero BLF sobre la BANDA (no sobre el contenedor completo)
    topK, ctx = run_blf_seeds(
        rem_np=rem_np_band,
        parts_np=[np.array(p, dtype=float) for p in parts_norm],
        grid_mm=grid_mm,
        rot_set_global=rot_set_global,
        seeds=seeds,
        K=K,
        order_mode=order_mode,
        allowed_per_piece=allowed_per_piece
    )
    best = topK[0]
    placements_before = [
        {"idx": p.idx, "rot": float(p.rot), "x_mm": float(p.x*grid_mm), "y_mm": float(p.y*grid_mm), "area": float(p.area)}
        for p in best["placement"]
    ]

    # 6) Refino — tolera distintas firmas de refine_from_raster
    # Banda inicial (planificada por área/capacidad como antes)
    remnant_band = _make_band_left(remnant, parts_norm, slack=1.08, grid_mm=grid_mm, allowed_per_piece=allowed_per_piece)
    band_w = _width(remnant_band)
    cont_w = _width(remnant)
    H      = _height(remnant)
    print(f"[band] planned_w={band_w:.2f}  stripes={os.getenv('MN_STRIPES')}")

    # Add debug tracer after getting remnant_band and placements_before
    dbg = DebugTracer(root=root, tag="dagli", enabled=(os.getenv("MN_DEBUG","0")=="1"))
    dbg.start(remnant_band)  # band como contenedor de trabajo

    # Auto–expand: intentos de ensanchar banda si falta colocar piezas
    max_expands = int(os.getenv("MN_BAND_MAX_EXPANDS","3"))
    refined = None; info=None
    n_target = len(placements_before)

    for t in range(max_expands+1):
        # Durante los intentos intermedios NO se dropean piezas
        os.environ["MN_SAN_ALLOW_DROP"] = "0" if t < max_expands else "1"

        # Add debug frame before refine_from_raster
        dbg.frame("seeded", _build_absolute_polys(parts_norm, placements_before), band=remnant_band)

        # Pass tracer to refine_from_raster
        refined, info = refine_from_raster(
            remnant=_make_band_left_with_width(remnant, band_w),
            parts=parts_norm,
            placements_init=placements_before,
            grid_mm=grid_mm,
            step_init_mm=max(2.0, 2*grid_mm),
            allowed_per_piece=allowed_per_piece,
            micro_deg=micro_deg,
            tracer=dbg,  # Add tracer parameter
        )

        n_placed = len(refined)
        missing  = n_target - n_placed
        print(f"[band] try {t}: width={band_w:.2f}  placed={n_placed}/{n_target}")

        if missing <= 0:
            break  # todo colocado
        # ensancha banda (15% cada intento) sin rebasar el contenedor
        if band_w >= cont_w - 1e-6:
            break
        band_w = min(cont_w, band_w * 1.15)

    # Add final debug frame after getting refined result
    dbg.frame("final", _build_absolute_polys(parts_norm, refined), band=remnant_band)

    # Limpieza: vuelve a permitir 'drop' por si se reúsan otros caminos
    os.environ["MN_SAN_ALLOW_DROP"] = "1"


    if refined is None:
        raise RuntimeError("refine_from_raster no devolvió placements válidos.")

    # 7) Polígonos absolutos y métricas
    polys_before = _build_absolute_polys(parts_norm, placements_before)
    polys_after  = _build_absolute_polys(parts_norm, refined)

    # === MÉTRICAS (antes de dibujar/print) ===
    def _util_metrics(rem, polys):
        cont_area = _poly_area(rem)
        x0,y0,x1,y1 = _aabb_of_polys(polys)
        aabb_area = max(0.0, (x1-x0)*(y1-y0))
        parts_area = sum(_poly_area(P) for P in polys)
        return {
            "util_container_%": 0.0 if cont_area <= 0 else 100.0*parts_area/cont_area,
            "util_aabb_%": 0.0 if aabb_area <= 0 else 100.0*parts_area/aabb_area,
            "aabb_area": aabb_area,
        }

    util_b = _util_metrics(remnant, polys_before)
    util_a = _util_metrics(remnant, polys_after)

    Lb = _cutting_length(polys_before)
    La = _cutting_length(polys_after)

    # Verificación con tolerancia (si pyclipper está disponible)
    outside_mm2, overlap_mm2 = _measure_outside_overlap(remnant, polys_after, tol_mm=0.10)

    # -- Debug: colorea intersecciones en rojo (si hay pyclipper)
    try:
        import pyclipper as pc
        SCALE = 1000.0
        def to_clip(P): return [(int(round(x*SCALE)), int(round(y*SCALE))) for (x,y) in P]
        reds = []
        for i in range(len(polys_after)):
            for j in range(i+1, len(polys_after)):
                c = pc.Pyclipper()
                c.AddPath(to_clip(polys_after[i]), pc.PT_SUBJECT, True)
                c.AddPath(to_clip(polys_after[j]), pc.PT_CLIP,    True)
                IJ = c.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
                for poly in IJ:
                    reds.append([(p[0]/SCALE, p[1]/SCALE) for p in poly])

        if reds:
           
            fig, ax = plt.gcf(), plt.gca()
            for P in reds:
                Pn = np.array(P, dtype=float)
                ax.fill(np.r_[Pn[:,0],Pn[0,0]], np.r_[Pn[:,1],Pn[0,1]],
                        color="crimson", alpha=0.35, zorder=5)
    except Exception:
        pass

    # 8) Figura overlay
    figs_dir = os.path.join(root, "figures"); os.makedirs(figs_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(inst_path))[0]
    overlay_path = os.path.join(figs_dir, f"{name}_overlay.png")
    
    if not isinstance(info, dict):
        info = {}
        
    band_poly   = info.get("band_poly", remnant_band)
    stripe_info = info.get("stripe_info", None)

    _draw_overlay(remnant, polys_before, polys_after, overlay_path, band_poly=band_poly, stripe_info=stripe_info)

    # 9) Resultados en consola
    print("=== UTILIZACIÓN (contenedor / AABB) ===")
    print(f"Antes : util_cont={util_b['util_container_%']:.2f}% | util_aabb={util_b['util_aabb_%']:.2f}% | aabb_area={util_b['aabb_area']:.2f}")
    print(f"Después: util_cont={util_a['util_container_%']:.2f}% | util_aabb={util_a['util_aabb_%']:.2f}% | aabb_area={util_a['aabb_area']:.2f}")
    print("\n=== LONGITUD DE CORTE ===")
    delta = (Lb-La) if Lb>0 else 0.0
    pct   = ((Lb-La)/Lb*100.0) if Lb>0 else 0.0
    print(f"Antes: {Lb:.2f} mm | Después: {La:.2f} mm | Δ={delta:+.2f} mm ({pct:.2f}%)")

    if outside_mm2 is None or overlap_mm2 is None:
        print("\n[AVISO] pyclipper no disponible: se omite verificación de 'fuera/solape'.")
    else:
        print("\n=== VERIFICACIÓN CONTENCIÓN ===")
        print(f"Fuera={outside_mm2:.3f} mm² | Solape={overlap_mm2:.3f} mm² (tol=0.10 mm)")

    if "commonline_segments" in info or "commonline_gain_mm" in info:
        print("\n=== COMMON-LINE (reporte del refinamiento) ===")
        print(f"Tramos: {int(info.get('commonline_segments', 0))} | Ahorro: {float(info.get('commonline_gain_mm', 0.0)):.2f} mm")

    print(f"\nFigura overlay: {overlay_path}")


    print("\n=== KPI DE ÁREA USADA (banda∩unión de piezas) ===")
    if 'area_used_mm2' in info and 'utilization_pct' in info:
        print(f"Área usada: {info['area_used_mm2']:.1f} mm² | Utilización banda: {info['utilization_pct']:.2f}%")
    print(f"Piezas colocadas: {len(refined)}/{len(placements_before)}")


    # 10) Log a CSV (opcional)
    results_csv = os.path.join(root, "results", "runs.csv")
    os.makedirs(os.path.dirname(results_csv), exist_ok=True)
    if not os.path.exists(results_csv):
        with open(results_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "inst","grid_mm","micro_deg","seeds","K","order_mode",
                "util_cont_before_%","util_aabb_before_%","util_cont_after_%","util_aabb_after_%",
                "L_before_mm","L_after_mm","L_delta_mm","L_delta_%","outside_mm2","overlap_mm2","time_s"
            ])
    with open(results_csv, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            os.path.basename(inst_path), f"{grid_mm:.4f}", f"{micro_deg:.2f}", seeds, K, order_mode,
            f"{util_b['util_container_%']:.2f}", f"{util_b['util_aabb_%']:.2f}",
            f"{util_a['util_container_%']:.2f}", f"{util_a['util_aabb_%']:.2f}",
            f"{Lb:.3f}", f"{La:.3f}", f"{delta:.3f}", f"{pct:.3f}",
            "" if outside_mm2 is None else f"{outside_mm2:.3f}",
            "" if overlap_mm2 is None else f"{overlap_mm2:.3f}",
            f"{time.time()-t0:.3f}"
        ])

DO_TIMING = os.getenv("MN_TIMING","0")=="1"
def _tick(msg, t0_holder=[None]):
    if not DO_TIMING: return
    import time
    now = time.time()
    if t0_holder[0] is None: t0_holder[0] = now
    print(f"[t] {msg}: {now - t0_holder[0]:.3f}s")
    t0_holder[0] = now

# --------------------- CLI ---------------------
if __name__ == "__main__":
    # Por defecto: data/esicup/dagli.mn2.json desde raíz del repo
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    inst = os.path.join(repo_root, "data", "esicup", "dagli.mn2.json")
    main(inst_path=inst, seeds=12, K=5, order_mode="random", root=repo_root)

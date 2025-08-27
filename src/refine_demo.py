# refine_demo.py — BLF (rotaciones por pieza) + refino completo (slide, micro, inserción) + verificación exacta
import os, csv, math, json
from datetime import datetime, timezone
import numpy as np
import matplotlib.pyplot as plt
import pyclipper as pc

from datasets import load_instance
from raster_fit import run_blf_seeds
from nfp_refine import refine_from_raster, normalize_parts
from common_line import build_absolute_polys
from eval import measure_violations_tol


SCALE = 1000.0

# === Placement adapters (robustos a dict/dataclass/namedtuple) ===
_PL_FIELD_CAND = {
    "idx": ["idx", "i", "id", "index"],
    "x":   ["x", "x_mm", "cx", "tx"],
    "y":   ["y", "y_mm", "cy", "ty"],
    "rot": ["rot", "theta", "angle", "angle_deg", "r"],
}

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

def _outer_pts(poly):
    # admite lista de (x,y) o dict {"outer":[...]}
    if isinstance(poly, dict):
        return poly.get("outer", [])
    return poly

def _rot_pts(pts, ang_deg):
    th = math.radians(ang_deg or 0.0)
    ct, st = math.cos(th), math.sin(th)
    return [(ct*x - st*y, st*x + ct*y) for (x,y) in pts]


# === utils para "banda efectiva" (compactar a la izquierda) ===
def _outer_pts(poly):
    # admite lista de (x,y) o dict {"outer":[...]}
    if isinstance(poly, dict):
        return poly.get("outer", [])
    return poly

def _aabb_wh(poly):
    pts = _outer_pts(poly)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return (max(xs)-min(xs), max(ys)-min(ys))

def _poly_area(pts):
    area = 0.0
    for i in range(len(pts)):
        x1,y1 = pts[i]
        x2,y2 = pts[(i+1)%len(pts)]
        area += x1*y2 - x2*y1
    return abs(area)*0.5

def _make_rect(w,h):
    return [(0.0,0.0),(w,0.0),(w,h),(0.0,h)]



def poly_area(poly):
    x = np.array([p[0] for p in poly], dtype=float)
    y = np.array([p[1] for p in poly], dtype=float)
    return 0.5*abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def auto_grid_mm(area_mm2: float, target_cells: float = 3_000_000) -> float:
    g = math.sqrt(max(area_mm2,1.0) / target_cells)
    return max(0.5, round(g*2)/2)

def draw_overlay(remnant, parts_norm, before, after, fig_path):
    import matplotlib.pyplot as plt
    import numpy as np

    # A) mapas por idx -> poly absoluto
    def _abs_poly_map(pls):
        d = {}
        for pl in pls:
            idx = int(_pl_read(pl, "idx"))
            x   = float(_pl_read(pl, "x"))
            y   = float(_pl_read(pl, "y"))
            rot = float(_pl_read(pl, "rot"))
            B   = np.asarray(_outer_of(parts_norm, idx), dtype=float)
            a   = np.deg2rad(rot)
            R   = np.array([[np.cos(a), -np.sin(a)],
                            [np.sin(a),  np.cos(a)]])
            P   = (B @ R.T) + np.array([x, y])
            d[idx] = P
        return d

    bmap = _abs_poly_map(before)
    amap = _abs_poly_map(after)

    # B) figura
    fig, ax = plt.subplots(figsize=(11, 2.3), dpi=160)
    ax.set_title("Overlay: antes (fino) vs después (grueso)")
    ax.set_xlabel("mm"); ax.set_ylabel("mm")
    ax.set_aspect('equal', adjustable='box')
    ax.set_facecolor("#eef4fa")

    # contenedor / remnant
    R = np.asarray(_outer_of(remnant, 0) if isinstance(remnant, list) and len(remnant)==1 and isinstance(remnant[0], list)
                   else _outer_of(remnant, 0) if isinstance(remnant, list) and isinstance(remnant[0], tuple)
                   else _outer_of(remnant, 0) if isinstance(remnant, dict) and "outer" in remnant
                   else np.asarray(remnant if isinstance(remnant, list) else remnant["outer"], dtype=float))
    ax.plot(np.r_[R[:,0],R[0,0]], np.r_[R[:,1],R[0,1]], color="#2155bf", lw=2.0)

    # C) dibuja por idx
    for idx in sorted(set(bmap.keys()) | set(amap.keys())):
        if idx in bmap:
            B = bmap[idx]
            ax.plot(np.r_[B[:,0],B[0,0]], np.r_[B[:,1],B[0,1]], lw=0.8, color="tab:gray", alpha=0.7)
        if idx in amap:
            A = amap[idx]
            ax.plot(np.r_[A[:,0],A[0,0]], np.r_[A[:,1],A[0,1]], lw=2.2, color="tab:orange", alpha=0.9)

    ax.margins(0.02)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)



def to_clip(poly):
    return [(int(round(x*SCALE)), int(round(y*SCALE))) for (x,y) in poly]

def placed_polys(remnant, parts_norm, placements):
    """Devuelve las piezas colocadas en coordenadas absolutas (lista de polígonos)."""
    import numpy as np, math
    out = []
    for pl in placements:
        idx = int(_pl_read(pl, "idx"))
        x   = float(_pl_read(pl, "x"))
        y   = float(_pl_read(pl, "y"))
        rot = float(_pl_read(pl, "rot"))
        B = np.asarray(_outer_of(parts_norm, idx), dtype=float)  # (N,2)
        a = math.radians(rot)
        R = np.array([[math.cos(a), -math.sin(a)],
                      [math.sin(a),  math.cos(a)]], dtype=float)
        P = (B @ R.T) + np.array([x, y], dtype=float)
        out.append([tuple(p) for p in P.tolist()])
    return out


def verify_solution(rem, placed):
    C = pc.Pyclipper()
    C.AddPaths([to_clip(poly) for poly in placed], pc.PT_SUBJECT, True)
    C.AddPath(to_clip(rem), pc.PT_CLIP, True)
    inter = C.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    a_inside = sum(abs(pc.Area(p))/ (SCALE*SCALE) for p in inter)
    a_total  = sum(poly_area(p) for p in placed)
    outside_area = max(0.0, a_total - a_inside)
    overlap_area = 0.0
    for i in range(len(placed)):
        for j in range(i+1,len(placed)):
            C = pc.Pyclipper()
            C.AddPath(to_clip(placed[i]), pc.PT_SUBJECT, True)
            C.AddPath(to_clip(placed[j]), pc.PT_CLIP, True)
            ij = C.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
            overlap_area += sum(abs(pc.Area(p))/(SCALE*SCALE) for p in ij)
    return outside_area, overlap_area

def main(inst_path: str, seeds=12, K=5, order_mode="random", root="."):
    rem, parts = load_instance(inst_path)
    rem_np = np.array(rem, dtype=float)
    parts_norm = normalize_parts(parts)
    parts_np = [np.array(p, dtype=float) for p in parts_norm]
    area_mm2 = poly_area(rem_np)
    grid_mm = auto_grid_mm(area_mm2)

    # Rotaciones por pieza desde MN2
    allowed_per_piece = None
    if inst_path.lower().endswith(".mn2.json"):
        try:
            with open(inst_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if "parts" in data:
                allowed_per_piece = []
                for p in data["parts"]:
                    degs = p.get("allowed_deg", [0.0])
                    qty = int(p.get("qty", 1))
                    degs = sorted({float(d)%360.0 for d in degs})
                    for _ in range(qty):
                        allowed_per_piece.append(degs or [0.0])
        except Exception:
            allowed_per_piece = None

    rot_set_global = [0, 90] if allowed_per_piece is None else [0]

    # 1) BLF (Top-K)
    topK, ctx = run_blf_seeds(rem_np, parts_np, grid_mm, rot_set_global, seeds=seeds, K=K,
                              order_mode=order_mode, allowed_per_piece=allowed_per_piece)
    best = topK[0]
    before = [{"idx": p.idx, "rot": p.rot, "x_mm": p.x*grid_mm, "y_mm": p.y*grid_mm, "area": p.area}
              for p in best["placement"]]


    # === BANDA EFECTIVA: empacar a la izquierda dentro de un sub-rectángulo angosto ===
    sheet_w, sheet_h = _aabb_wh(rem)  # tamaño del retazo original

    # parts_norm en tu código es: List[List[Tuple[x,y]]]
    def _poly_area_pts(pts):
        a = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            a += x1 * y2 - x2 * y1
        return abs(a) * 0.5

    # área total de TODAS las piezas normalizadas
    total_area = sum(_poly_area_pts(p) for p in parts_norm)

    # alto efectivo = alto del retazo (puedes reservar margen superior si quieres)
    eff_height = max(1e-6, sheet_h)

    # ancho objetivo por área con holgura (ajusta 1.10–1.25 según quieras más/menos compresión)
    inefficiency = 1.15
    target_w = min(
        sheet_w,
        max((total_area / eff_height) * inefficiency, 1.0)
    )

    # contenedor efectivo pegado a la izquierda, misma altura pero ancho reducido
    rem_eff = _make_rect(target_w, sheet_h)





    # 2) Refino completo (slide + micro + inserción)
    refined, info = refine_from_raster(
        rem_eff,                   # banda angosta a la izquierda
        parts_norm,
        best["placement"],
        grid_mm,
        step_init_mm=max(2.0, 2*grid_mm),
        allowed_per_piece=allowed_per_piece,
        micro_deg=2.0
    )

    # 3) Overlay y verificación
    name = os.path.splitext(os.path.basename(inst_path))[0]
    fig_path = os.path.join(root, "figures", f"refine_overlay_{name}.png")

    draw_overlay(rem, parts_norm, before, refined, fig_path)
    placed_after  = placed_polys(rem, parts_norm, refined)
    outA, ovA = verify_solution(rem, placed_after)

    # 4) Logging
    results_csv = os.path.join(root, "results", "runs.csv")
    os.makedirs(os.path.dirname(results_csv), exist_ok=True)
    header = ["timestamp","inst","seed","stage","time_s","grid_mm","rot_set","K","method","util_pct",
              "path_mm","pierces","cuts_mm","placed","attempted","cpu_s","outside_mm2","overlap_mm2"]
    if not os.path.exists(results_csv):
        with open(results_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)

    ts = datetime.now(timezone.utc).isoformat()
    attempted = len(parts_norm)
    util_pct = best["util_pct"]
    rot_str = "per-piece" if allowed_per_piece is not None else ";".join(map(str,rot_set_global))
    with open(results_csv, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([ts, os.path.basename(inst_path), best.get("seed",0), "refine+slide+micro+ins",
                                f"{info['time_s']:.6f}", grid_mm, rot_str, 1,
                                "BLF(per-piece)+refine_full", f"{util_pct:.2f}",
                                "", "", "", len(refined), attempted, "",
                                f"{outA:.3f}", f"{ovA:.3f}"])

    print(f"Instancia: {os.path.basename(inst_path)}")
    print(f"grid_mm: {grid_mm} | rot: {'per-piece' if allowed_per_piece is not None else rot_set_global}")

    # polígonos absolutos finales para evaluar con tolerancia (tangencias cuentan como dentro)
    final_polys = build_absolute_polys(parts_norm, refined)
    outside_mm2, overlap_mm2 = measure_violations_tol(rem, final_polys, tol_mm=0.10)

    print(f"Instancia: {os.path.basename(inst_path)}")
    print(f"grid_mm: {grid_mm} | rot: {'per-piece' if allowed_per_piece is not None else ';'.join(map(str,rot_set_global))}")
    print(f"Refine FULL OK. Tiempo: {info['time_s']:.3f}s | placed={len(refined)}/{len(parts_norm)} | "
        f"fuera={outside_mm2:.3f} | solape={overlap_mm2:.3f}")
    print(f"- Figura overlay: {fig_path}")
    print(f"- CSV: {results_csv}")


if __name__ == "__main__":
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    inst = os.path.join(root,"data","esicup","dagli.mn2.json")   # cambia aquí para otras instancias
    main(inst_path=inst, seeds=12, K=5, order_mode="random", root=root)

# route_demo.py — Orquestador de ruta de corte y KPIs de área
import os, math, csv, json
import numpy as np
import matplotlib.pyplot as plt

from datasets import load_instance
from raster_fit import run_blf_seeds
from nfp_refine import refine_from_raster, normalize_parts, rotate_poly, translate_poly
from common_line import build_absolute_polys
from cut_path import plan_and_metrics, area_kpis

def poly_area(P):
    P=np.asarray(P,float)
    return 0.5*abs(np.dot(P[:,0], np.roll(P[:,1], -1)) - np.dot(P[:,1], np.roll(P[:,0], -1)))

def auto_grid_mm(area_mm2: float, target_cells: float = 3_000_000) -> float:
    g = math.sqrt(max(area_mm2,1.0) / target_cells)
    return max(0.5, round(g*2)/2)

def draw_route(remnant, strokes_flags, order_flags, out_path, title):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10,5))

    # Contenedor
    rx, ry = zip(*(remnant + [remnant[0]]))
    ax.plot(rx, ry, linewidth=2.0)

    # SOLO corte (sólido). No dibujamos travels.
    for idx, rev in order_flags:
        P = strokes_flags[idx][::-1] if rev else strokes_flags[idx]
        xs = [p[0] for p in P]
        ys = [p[1] for p in P]
        ax.plot(xs, ys, linewidth=1.5)

    ax.set_title(title)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(min(rx), max(rx))
    ax.set_ylim(min(ry), max(ry))
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)



def main(inst_path: str, seeds=12, K=5, order_mode="random", root="."):
    # 1) datos
    rem, parts = load_instance(inst_path)
    rem_np = np.array(rem, dtype=float)
    parts_norm = normalize_parts(parts)
    parts_np = [np.array(p, dtype=float) for p in parts_norm]
    area_mm2 = poly_area(rem_np)
    grid_mm = auto_grid_mm(area_mm2)

    # 2) rotaciones por pieza desde MN2 (si aplica)
    allowed_per_piece=None
    if inst_path.lower().endswith(".mn2.json"):
        try:
            with open(inst_path,"r",encoding="utf-8") as f: data=json.load(f)
            if "parts" in data:
                allowed_per_piece=[]
                for p in data["parts"]:
                    degs=sorted({float(d)%360.0 for d in p.get("allowed_deg",[0.0])})
                    for _ in range(int(p.get("qty",1))): 
                        allowed_per_piece.append(degs or [0.0])
        except Exception:
            allowed_per_piece=None
    rot_set_global = [0,90] if allowed_per_piece is None else [0]

    # 3) BLF + refino completo (sin micro-rotación por defecto)
    topK,_ = run_blf_seeds(rem_np, parts_np, grid_mm, rot_set_global,
                           seeds=seeds, K=K, order_mode=order_mode, allowed_per_piece=allowed_per_piece)
    best = topK[0]
    refined, info = refine_from_raster(rem, parts_norm, best["placement"], grid_mm,
                                       step_init_mm=max(2.0,2*grid_mm),
                                       allowed_per_piece=allowed_per_piece,
                                       micro_deg=2.0)

    # 4) polígonos absolutos finales
    polys = build_absolute_polys(parts_norm, refined)

    # 5) KPIs de área
    k = area_kpis(rem, polys)

    # 6) plan de ruta y métricas
    m = plan_and_metrics(polys, eps_common=0.10)

    # 7) figuras (antes y después)
    name=os.path.splitext(os.path.basename(inst_path))[0]
    fig_dir=os.path.join(root,"figures"); os.makedirs(fig_dir, exist_ok=True)
    before_path = os.path.join(fig_dir, f"fig_cut_before_{name}.png")
    after_path  = os.path.join(fig_dir, f"fig_cut_after_{name}.png")

    draw_route(rem, m["strokes_before"], m["order_before"], before_path,
            f"Corte antes (pierces={m['pierces_before']}, cut={m['cut_len_before']:.1f})")

    draw_route(rem, m["strokes_after"],  m["order_after"],  after_path,
            f"Corte después (pierces={m['pierces_after']}, cut={m['cut_len_after']:.1f})")



    # 8) log a CSV
    results_csv=os.path.join(root,"results","runs.csv"); os.makedirs(os.path.dirname(results_csv), exist_ok=True)
    if not os.path.exists(results_csv):
        header=["timestamp","inst","seed","stage","time_s","grid_mm","rot_set","K","method","util_pct",
                "path_mm","pierces","cuts_mm","placed","attempted","cpu_s",
                "outside_mm2","overlap_mm2",
                "util_aabb_pct","aabb_w_mm","aabb_h_mm",
                "cut_before_mm","cut_after_mm","travel_before_mm","travel_after_mm",
                "pierces_before","pierces_after"]
        with open(results_csv,"w",newline="",encoding="utf-8") as f: csv.writer(f).writerow(header)

    from datetime import datetime, timezone
    ts=datetime.now(timezone.utc).isoformat()
    util_pct = best["util_pct"]
    rot_str = "per-piece" if allowed_per_piece is not None else ";".join(map(str,rot_set_global))
    with open(results_csv,"a",newline="",encoding="utf-8") as f:
        csv.writer(f).writerow([
            ts, os.path.basename(inst_path), best.get("seed",0), "route",
            f"{info['time_s']:.6f}", grid_mm, rot_str, 1, "commonline-only",
            f"{util_pct:.2f}",
            f"{m['cut_len_after']:.1f}",      # path_mm -> usamos la longitud de corte (lo que nos importa)
            m["pierces_after"],
            f"{m['cut_len_after']:.1f}",      # cuts_mm
            len(refined), len(parts_norm), "",
            "", "",                           # outside/overlap vacíos aquí
            f"{k['util_aabb_pct']:.2f}", f"{k['aabb_width_mm']:.1f}", f"{k['aabb_height_mm']:.1f}",
            f"{m['cut_len_before']:.1f}", f"{m['cut_len_after']:.1f}",
            "", "",                           # travel_before/after -> en blanco
            m["pierces_before"], m["pierces_after"]
        ])



    # 9) prints
    print(f"Instancia: {os.path.basename(inst_path)}  | grid={grid_mm} mm")
    print(f"Área piezas={k['parts_area_mm2']:.1f}  | AABB={k['aabb_area_mm2']:.1f} (W={k['aabb_width_mm']:.1f}, H={k['aabb_height_mm']:.1f})")
    print(f"Util contenedor={k['util_container_pct']:.3f}%  | Util AABB={k['util_aabb_pct']:.3f}%")
    print(f"Before: cut={m['cut_len_before']:.1f} mm, pierces={m['pierces_before']}")
    print(f"After :  cut={m['cut_len_after']:.1f} mm,  pierces={m['pierces_after']}")


    print(f"- Figuras: fig_route_before_{name}.png, fig_route_after_{name}.png")
    print(f"- CSV: {results_csv}")

if __name__=="__main__":
    root=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
    inst=os.path.join(root,"data","esicup","albano.mn2.json")   # cambia aquí o usa el modo "todas"
    main(inst_path=inst, root=root)

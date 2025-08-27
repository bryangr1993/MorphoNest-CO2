# common_line_demo.py — Ejecuta BLF+refino y mide fusión de línea común; genera figuras y log.
import os, json, csv, math
import numpy as np
from datasets import load_instance
from raster_fit import run_blf_seeds
from nfp_refine import refine_from_raster, normalize_parts
from common_line import build_absolute_polys, find_common_segments, fused_length, draw_commonlines_figure, draw_len_bar

def poly_area(poly):
    x = np.array([p[0] for p in poly], dtype=float)
    y = np.array([p[1] for p in poly], dtype=float)
    return 0.5*abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def auto_grid_mm(area_mm2: float, target_cells: float = 3_000_000) -> float:
    g = math.sqrt(max(area_mm2,1.0) / target_cells)
    return max(0.5, round(g*2)/2)

def main(inst_path:str, root:str="."):
    rem, parts = load_instance(inst_path)
    rem_np = np.array(rem, dtype=float)
    parts_norm = normalize_parts(parts)
    parts_np = [np.array(p, dtype=float) for p in parts_norm]
    area_mm2 = poly_area(rem_np)
    grid_mm = auto_grid_mm(area_mm2)

    # rotaciones por pieza (si vienen en .mn2.json)
    allowed_per_piece=None
    if inst_path.lower().endswith(".mn2.json"):
        try:
            with open(inst_path,"r",encoding="utf-8") as f: data=json.load(f)
            if "parts" in data:
                allowed_per_piece=[]
                for p in data["parts"]:
                    degs=sorted({float(d)%360.0 for d in p.get("allowed_deg",[0.0])})
                    for _ in range(int(p.get("qty",1))): allowed_per_piece.append(degs or [0.0])
        except Exception: allowed_per_piece=None
    rot_set_global = [0,90] if allowed_per_piece is None else [0]

    # BLF + Top-1
    topK,_ = run_blf_seeds(rem_np, parts_np, grid_mm, rot_set_global, seeds=12, K=5, order_mode="random", allowed_per_piece=allowed_per_piece)
    best = topK[0]

    # Refino FULL
    refined, info = refine_from_raster(rem, parts_norm, best["placement"], grid_mm,
                                    step_init_mm=max(2.0,2*grid_mm),
                                    allowed_per_piece=allowed_per_piece,
                                    micro_deg=0.0)

    # Polígonos absolutos finales
    polys = build_absolute_polys(parts_norm, refined)

    # Fusión de línea común
    overlap_total, seam_runs, segs_draw = find_common_segments(polys, eps_angle=0.001, eps_dist=0.03)
    L0, Lf = fused_length(polys, overlap_total)

    # Figuras
    fig_dir = os.path.join(root, "figures"); os.makedirs(fig_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(inst_path))[0]
    draw_commonlines_figure(rem, polys, segs_draw, os.path.join(fig_dir, f"fig_remnant_examples_{name}.png"))
    draw_len_bar(L0, Lf, os.path.join(fig_dir, f"fig_len_pierces_{name}.png"))


    # Log
    results_csv=os.path.join(root,"results","runs.csv"); os.makedirs(os.path.dirname(results_csv), exist_ok=True)
    if not os.path.exists(results_csv):
        header=["timestamp","inst","seed","stage","time_s","grid_mm","rot_set","K","method","util_pct","path_mm","pierces","cuts_mm","placed","attempted","cpu_s","outside_mm2","overlap_mm2"]
        with open(results_csv,"w",newline="",encoding="utf-8") as f: csv.writer(f).writerow(header)

    from datetime import datetime, timezone
    ts=datetime.now(timezone.utc).isoformat()
    with open(results_csv,"a",newline="",encoding="utf-8") as f:
        csv.writer(f).writerow([ts, os.path.basename(inst_path), best.get("seed",0), "common_line",
                                "", grid_mm,
                                "per-piece" if allowed_per_piece is not None else ";".join(map(str,rot_set_global)),
                                1, f"eps=0.03mm;seams={seam_runs}",
                                "", "", "",
                                f"{Lf:.3f}", len(refined), len(parts_norm), "", "", ""])

    name = os.path.splitext(os.path.basename(inst_path))[0]
    print(f"[Common-line] Longitud sin fusión: {L0:.2f} mm  | con fusión: {Lf:.2f} mm  | ahorro: {L0-Lf:.2f} mm")
    print(f"[Common-line] Tramos fusionables detectados: {seam_runs}")
    print(f"- Figuras: fig_remnant_examples_{name}.png (tramos en negrita), fig_len_pierces_{name}.png (barras)")
    print(f"- CSV: {results_csv}")




if __name__=="__main__":
    root=os.path.abspath(os.path.join(os.path.dirname(__file__),".."))
    inst=os.path.join(root,"data","esicup","dagli.mn2.json")  # cambia a albano.mn2.json para otra prueba
    main(inst, root)

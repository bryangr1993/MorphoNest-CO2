import os, csv, math
from datetime import datetime, timezone
import numpy as np
import matplotlib.pyplot as plt

from datasets import load_instance
from raster_fit import run_blf_seeds

def poly_area(poly):
    x = np.array([p[0] for p in poly], dtype=float)
    y = np.array([p[1] for p in poly], dtype=float)
    return 0.5*abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def auto_grid_mm(area_mm2: float, target_cells: float = 3_000_000) -> float:
    # grid ≈ sqrt(area/target_cells)
    g = math.sqrt(max(area_mm2,1.0) / target_cells)
    # redondea a 0.5 mm para estabilidad
    return max(0.5, round(g*2)/2)

def infer_rot_set_from_json(json_path: str, default=[0,90]):
    # intenta leer allowed_deg desde el .mn2.json; si falla, usa default
    try:
        import json
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if "parts" in data:
            angles = set()
            for p in data["parts"]:
                for a in p.get("allowed_deg", []):
                    angles.add(float(a)%360.0)
            if angles:
                # simplifica 180 como equivalente a 0 para el ráster
                simplified = sorted({0.0 if abs(a-180.0)<1e-6 else a for a in angles})
                return simplified
    except Exception:
        pass
    return default

def run_demo(inst_path: str, grid_mm="auto", seeds:int=12, K:int=5, order_mode:str="random", root="."):
    rem, parts = load_instance(inst_path)
    rem_np = np.array(rem, dtype=float)
    parts_np = [np.array(p, dtype=float) for p in parts]

    area_mm2 = poly_area(rem_np)
    rot_set = infer_rot_set_from_json(inst_path) if inst_path.lower().endswith(".mn2.json") else [0,90]
    if grid_mm == "auto":
        grid_mm = auto_grid_mm(area_mm2, target_cells=3_000_000)

    topK, ctx = run_blf_seeds(rem_np, parts_np, grid_mm, rot_set, seeds=seeds, K=K, order_mode=order_mode)

    results_csv = os.path.join(root, "results", "runs.csv")
    os.makedirs(os.path.dirname(results_csv), exist_ok=True)
    header = ["timestamp","inst","seed","stage","time_s","grid_mm","rot_set","K","method","util_pct","path_mm","pierces","cuts_mm","placed","attempted","cpu_s"]
    if not os.path.exists(results_csv):
        with open(results_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(header)

    ts = datetime.now(timezone.utc).isoformat()
    attempted = len(parts)
    for row in topK:
        placed = len(row["placement"])
        with open(results_csv, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([ts, os.path.basename(inst_path), row["seed"], "raster", f"{row['time_s']:.6f}", grid_mm,
                                    ";".join(map(str,rot_set)), K, f"BLF+seeds({order_mode})", f"{row['util_pct']:.2f}",
                                    "", "", "", placed, attempted, ""])

    # anytime con todas las semillas (K=seeds)
    allK, _ = run_blf_seeds(rem_np, parts_np, grid_mm, rot_set, seeds=seeds, K=seeds, order_mode=order_mode)
    allK.sort(key=lambda d: d["time_s"])
    times=[]; utils=[]; best=0.0; cum=0.0
    for r in allK:
        cum += r["time_s"]
        best = max(best, r["util_pct"])
        times.append(cum); utils.append(best)

    fig_path = os.path.join(root, "figures", "fig_anytime_util.png")
    os.makedirs(os.path.dirname(fig_path), exist_ok=True)
    plt.figure(figsize=(6,4), dpi=150)
    plt.plot(times, utils, marker="o")
    plt.xlabel("Tiempo acumulado (s)")
    plt.ylabel("Utilización (%)")
    plt.title(f"Anytime BLF — {os.path.basename(inst_path)} (grid={grid_mm} mm, rot={rot_set})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    best_row = max(allK, key=lambda r: r["util_pct"])
    print(f"Instancia: {os.path.basename(inst_path)}")
    print(f"grid_mm elegido: {grid_mm}  | rot_set: {rot_set}")
    print(f"Mejor utilización: {best_row['util_pct']:.2f}% (seed={best_row['seed']})")
    print(f"- CSV:   {results_csv}")
    print(f"- Figura:{fig_path}")

if __name__ == "__main__":
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    # Cambia aquí la instancia que quieras probar:
    run_demo(os.path.join(root,"data","esicup","albano.mn2.json"),
             grid_mm="auto", seeds=12, K=5, order_mode="random", root=root)

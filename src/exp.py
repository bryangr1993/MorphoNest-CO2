"""
exp.py — orquestador para Paso 3 (ráster mínimo)
- Carga demo.svg
- Corre BLF ráster con múltiples seeds y rot_set {0,90}
- Escribe results/runs.csv y figura figures/fig_anytime_util.png
"""
import os, csv, time
from datetime import datetime, timezone
import numpy as np
import matplotlib.pyplot as plt

from io_geom import load_svg
from raster_fit import run_blf_seeds

def run_demo(svg_path: str, grid_mm: float=0.5, rot_set=[0,90], seeds:int=30, K:int=5, root="."):
    rem, parts = load_svg(svg_path)
    rem = np.array(rem, dtype=float)
    parts = [np.array(p, dtype=float) for p in parts]

    topK, ctx = run_blf_seeds(rem, parts, grid_mm, rot_set, seeds=seeds, K=K)

    # logging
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
            csv.writer(f).writerow([ts, "demo.svg", row["seed"], "raster", f"{row['time_s']:.6f}", grid_mm,
                                    ";".join(map(str,rot_set)), K, "BLF+seeds", f"{row['util_pct']:.2f}",
                                    "", "", "", placed, attempted, ""])

    # anytime curve con todos los seeds (vuelve a pedir K=seeds)
    allK, _ = run_blf_seeds(rem, parts, grid_mm, rot_set, seeds=seeds, K=seeds)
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
    plt.title("Anytime: BLF ráster (semillas múltiples)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    # mensaje corto
    best_row = max(allK, key=lambda r: r["util_pct"])
    print(f"Mejor utilización: {best_row['util_pct']:.2f}% (seed={best_row['seed']})")
    print(f"- CSV:   {results_csv}")
    print(f"- Figura:{fig_path}")

if __name__ == "__main__":
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    run_demo(os.path.join(root,"data","real","demo.svg"), grid_mm=0.5, rot_set=[0,90], seeds=20, K=5, root=root)

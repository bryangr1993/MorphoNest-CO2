# debug_tools.py
import os, csv, time, math, copy
from typing import List, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt

try:
    import pyclipper as pc
except Exception:
    pc = None

CLIP_S = float(os.getenv("MN_CLIP_SCALE", "10000"))

def _poly_area(P):
    s = 0.0
    for i in range(len(P)):
        x1, y1 = P[i]; x2, y2 = P[(i+1) % len(P)]
        s += x1*y2 - x2*y1
    return abs(s) * 0.5

def measure_outside_overlap(remnant: List[Tuple[float,float]],
                            polys: List[List[Tuple[float,float]]]) -> Tuple[float,float]:
    if pc is None:
        return (0.0, 0.0)
    R  = [[int(round(x*CLIP_S)), int(round(y*CLIP_S))] for (x,y) in remnant]
    out = 0.0
    for P in polys:
        Pi = [[int(round(x*CLIP_S)), int(round(y*CLIP_S))] for (x,y) in P]
        c = pc.Pyclipper()
        c.AddPath(Pi, pc.PT_SUBJECT, True)
        c.AddPath(R,  pc.PT_CLIP,    True)
        diff = c.Execute(pc.CT_DIFFERENCE, pc.PFT_NONZERO, pc.PFT_NONZERO)
        if diff:
            out += sum(abs(pc.Area(d)) for d in diff)
    ov = 0.0
    for i in range(len(polys)):
        Pi = [[int(round(x*CLIP_S)), int(round(y*CLIP_S))] for (x,y) in polys[i]]
        for j in range(i+1, len(polys)):
            Pj = [[int(round(x*CLIP_S)), int(round(y*CLIP_S))] for (x,y) in polys[j]]
            c = pc.Pyclipper()
            c.AddPath(Pi, pc.PT_SUBJECT, True)
            c.AddPath(Pj, pc.PT_CLIP,    True)
            inter = c.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
            if inter:
                ov += sum(abs(pc.Area(d)) for d in inter)
    return (out/(CLIP_S*CLIP_S), ov/(CLIP_S*CLIP_S))

def _aabb(polys):
    xs, ys = [], []
    for P in polys:
        xs += [p[0] for p in P]; ys += [p[1] for p in P]
    return (min(xs), min(ys), max(xs), max(ys))

class DebugTracer:
    def __init__(self, root: str, tag: str, enabled: bool=True):
        self.enabled = enabled
        self.tag = tag
        self.root = root
        self.figdir = os.path.join(root, "figures", "debug", tag)
        self.logdir = os.path.join(root, "results")
        self.csv = os.path.join(self.logdir, f"debug_{tag}.csv")
        if enabled:
            os.makedirs(self.figdir, exist_ok=True)
            os.makedirs(self.logdir, exist_ok=True)
            if not os.path.exists(self.csv):
                with open(self.csv, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["ts","stage","event","piece","rot","dx","dy","outside_mm2","overlap_mm2","note"])
        self.frame_id = 0
        self.remnant = None
        self._ctx = ""   # contexto textual para los títulos (p.ej., "try 0")

    def start(self, remnant):
        self.remnant = remnant

    def log(self, stage, event, piece=-1, rot="", dx="", dy="", outside=0.0, overlap=0.0, note=""):
        if not self.enabled: return
        with open(self.csv, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([time.time(), stage, event, piece, rot, dx, dy, f"{outside:.3f}", f"{overlap:.3f}", note])

    def set_context(self, ctx):
        """Fija el contexto textual para los próximos frames (p.ej. 'try 0')."""
        self._ctx = str(ctx) if ctx is not None else ""

    def frame(self, stage, polys, band=None, labels=True):
        if not self.enabled: return
        out, ov = measure_outside_overlap(self.remnant if band is None else band, polys)
        self.log(stage, "frame", -1, "", "", "", out, ov, "")
        x0,y0,x1,y1 = _aabb([self.remnant])
        fig, ax = plt.subplots(figsize=(6,3.2), dpi=140)
        # contenedor
        R = np.array(self.remnant + [self.remnant[0]])
        ax.plot(R[:,0], R[:,1], linewidth=2.0)
        # banda
        if band is not None:
            B = np.array(band + [band[0]])
            ax.fill(B[:,0], B[:,1], alpha=0.15, color="tab:blue")
        # piezas
        for i,P in enumerate(polys):
            Pn = np.array(P + [P[0]], dtype=float)
            ax.plot(Pn[:,0], Pn[:,1], linewidth=2.0, color="tab:orange", alpha=0.95)
            if labels:
                cx = np.mean([p[0] for p in P]); cy = np.mean([p[1] for p in P])
                ax.text(cx, cy, str(i), fontsize=7, ha="center", va="center", color="tab:orange")
        # fuera y solape pintados
        if pc is not None:
            SCALE = CLIP_S
            Rclip = [[int(round(x*SCALE)), int(round(y*SCALE))] for (x,y) in (band if band is not None else self.remnant)]
            # fuera
            for P in polys:
                Pi = [[int(round(x*SCALE)), int(round(y*SCALE))] for (x,y) in P]
                c = pc.Pyclipper()
                c.AddPath(Pi, pc.PT_SUBJECT, True)
                c.AddPath(Rclip, pc.PT_CLIP, True)
                diff = c.Execute(pc.CT_DIFFERENCE, pc.PFT_NONZERO, pc.PFT_NONZERO)
                for d in diff:
                    d2 = [(p[0]/SCALE, p[1]/SCALE) for p in d]
                    D = np.array(d2 + [d2[0]])
                    ax.fill(D[:,0], D[:,1], color="skyblue", alpha=0.35, zorder=5)
            # solape
            for i in range(len(polys)):
                Pi = [[int(round(x*SCALE)), int(round(y*SCALE))] for (x,y) in polys[i]]
                for j in range(i+1,len(polys)):
                    Pj = [[int(round(x*SCALE)), int(round(y*SCALE))] for (x,y) in polys[j]]
                    c = pc.Pyclipper()
                    c.AddPath(Pi, pc.PT_SUBJECT, True)
                    c.AddPath(Pj, pc.PT_CLIP, True)
                    inter = c.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
                    for d in inter:
                        d2 = [(p[0]/SCALE, p[1]/SCALE) for p in d]
                        D = np.array(d2 + [d2[0]])
                        ax.fill(D[:,0], D[:,1], color="crimson", alpha=0.35, zorder=6)

        ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        # ax.set_title(f"{stage} | outside/overlap mm²")
        title = f"[{self._ctx}] {stage}" if getattr(self, "_ctx", "") else stage
        ax.set_title(f"{title} | outside/overlap mm²")
        fp = os.path.join(self.figdir, f"{self.frame_id:04d}_{stage}.png")
        fig.tight_layout()
        fig.savefig(fp); plt.close(fig)
        self.frame_id += 1

    def move(self, stage, k, before_poly, after_poly, ok, outside, overlap, note=""):
        if not self.enabled: return
        self.log(stage, "move", k, "", "", "", outside, overlap, f"ok={int(ok)}; {note}")

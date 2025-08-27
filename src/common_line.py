# common_line.py — Detección de línea común (aristas colineales coincidentes) y métricas de longitud.
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict
import math
import numpy as np
import matplotlib.pyplot as plt

Point = Tuple[float,float]
Polygon = List[Point]


# --- Placement adapters (robustos a dict/dataclass/namedtuple) ---
_PL_FIELD_CAND = {
    "idx": ["idx","i","id","index"],
    "x":   ["x","x_mm","cx","tx"],
    "y":   ["y","y_mm","cy","ty"],
    "rot": ["rot","theta","angle","angle_deg","r"],
}
def _pl_read(pl, key):
    if isinstance(pl, dict):
        for k in _PL_FIELD_CAND[key]:
            if k in pl: return pl[k]
        return 0.0 if key=="rot" else (_raise(pl,key))
    for k in _PL_FIELD_CAND[key]:
        if hasattr(pl,k):
            v = getattr(pl,k)
            if v is not None: return v
    if hasattr(pl,"_asdict"):
        d=pl._asdict()
        for k in _PL_FIELD_CAND[key]:
            if k in d: return d[k]
    return 0.0 if key=="rot" else (_raise(pl,key))
def _raise(pl,key): raise AttributeError(f"Placement no expone '{key}'")

# --------- utilidades geométricas ---------
def seg_len(a:Point,b:Point)->float:
    return math.hypot(b[0]-a[0], b[1]-a[1])

def poly_perimeter(poly:Polygon)->float:
    n=len(poly)
    return sum(seg_len(poly[i], poly[(i+1)%n]) for i in range(n))

def _dot(ax,ay,bx,by): return ax*bx+ay*by
def _cross(ax,ay,bx,by): return ax*by-ay*bx

def _point_line_distance(p:Point, a:Point, b:Point)->float:
    # distancia de p a la recta AB
    ax,ay=a; bx,by=b; px,py=p
    vx,vy=bx-ax, by-ay
    num=abs(_cross(px-ax,py-ay,vx,vy))
    den=math.hypot(vx,vy)
    return 0.0 if den==0 else num/den

def _colinear(a:Point,b:Point,c:Point,d:Point,ang_eps:float,dist_eps:float)->bool:
    # vectores
    vx,vy=b[0]-a[0], b[1]-a[1]
    ux,uy=d[0]-c[0], d[1]-c[1]
    lv=math.hypot(vx,vy); lu=math.hypot(ux,uy)
    if lv==0 or lu==0: return False
    # paralelismo: |sin(theta)| ~ |cross(v,u)|/(|v||u|)
    sinth=abs(_cross(vx,vy,ux,uy)/(lv*lu))
    if sinth>ang_eps: return False
    # c y d a la recta ab
    if _point_line_distance(c,a,b)>dist_eps: return False
    if _point_line_distance(d,a,b)>dist_eps: return False
    return True

def _overlap_length_1d(a1,a2,b1,b2)->float:
    lo=max(min(a1,a2), min(b1,b2))
    hi=min(max(a1,a2), max(b1,b2))
    return max(0.0, hi-lo)

def _segment_overlap_length(a:Point,b:Point,c:Point,d:Point)->float:
    # proyecta en el eje dominante del segmento AB
    if abs(b[0]-a[0])>=abs(b[1]-a[1]):   # usar X
        return _overlap_length_1d(a[0], b[0], c[0], d[0])
    else:
        return _overlap_length_1d(a[1], b[1], c[1], d[1])

# --------- API principal ---------

def build_absolute_polys(parts_norm, placements):
    import numpy as np, math
    out=[]
    for pl in placements:
        idx=int(_pl_read(pl,"idx"))
        x=float(_pl_read(pl,"x")); y=float(_pl_read(pl,"y"))
        rot=float(_pl_read(pl,"rot"))
        B=np.asarray(_outer_of(parts_norm, idx), dtype=float)
        a=math.radians(rot)
        R=np.array([[math.cos(a),-math.sin(a)],[math.sin(a),math.cos(a)]])
        P=(B@R.T)+np.array([x,y])
        out.append([tuple(p) for p in P.tolist()])
    return out

def find_common_segments(polys:List[Polygon], eps_angle:float=0.001, eps_dist:float=0.03)->Tuple[float,int,List[Tuple[Point,Point]]]:
    """
    Busca segmentos colineales coincidentes entre polígonos distintos.
    Devuelve (longitud_total_fusionable, num_runs, lista_de_tramos).
    eps_dist ~ 0.02–0.05 mm; eps_angle ~ ~0.001 rad (~0.057°).
    """
    total=0.0; runs=0; segs_draw=[]
    # construir lista de segmentos por polígono
    edges=[]
    for pid,poly in enumerate(polys):
        n=len(poly)
        for i in range(n):
            a=poly[i]; b=poly[(i+1)%n]
            edges.append((pid,a,b))
    # comparar pares de segmentos de polígonos distintos
    for i in range(len(edges)):
        pid1,a1,b1=edges[i]
        for j in range(i+1,len(edges)):
            pid2,a2,b2=edges[j]
            if pid1==pid2: continue
            # colinealidad
            if not _colinear(a1,b1,a2,b2,eps_angle,eps_dist): continue
            L=_segment_overlap_length(a1,b1,a2,b2)
            if L>eps_dist:
                total+=L
                runs+=1
                # guardar tramo aproximado para dibujar (proyección simple)
                if abs(b1[0]-a1[0])>=abs(b1[1]-a1[1]):
                    xs=[a1[0],b1[0],a2[0],b2[0]]
                    xlo,xhi=min(xs),max(xs)
                    y=a1[1]  # aprox
                    segs_draw.append(((xlo,y),(xhi,y)))
                else:
                    ys=[a1[1],b1[1],a2[1],b2[1]]
                    ylo,yhi=min(ys),max(ys)
                    x=a1[0]
                    segs_draw.append(((x,ylo),(x,yhi)))
    return total, runs, segs_draw

def fused_length(polys:List[Polygon], overlap_total:float)->float:
    """
    Longitud total a cortar:
    - sin fusión: suma de perímetros
    - con fusión: restar una vez el solape (porque dos bordes se convierten en uno solo)
    """
    L0=sum(poly_perimeter(p) for p in polys)
    Lf=L0 - overlap_total
    return L0, Lf

def draw_commonlines_figure(remnant:Polygon, polys:List[Polygon], segs_draw:List[Tuple[Point,Point]], out_png:str):
    plt.figure(figsize=(7,5), dpi=150)
    rx=[p[0] for p in remnant]; ry=[p[1] for p in remnant]
    plt.plot(rx+[rx[0]], ry+[ry[0]], linewidth=1.5)
    for poly in polys:
        X=[p[0] for p in poly]; Y=[p[1] for p in poly]
        plt.plot(X+[X[0]], Y+[Y[0]], linewidth=0.6)
    for (a,b) in segs_draw:
        plt.plot([a[0],b[0]],[a[1],b[1]], linewidth=2.5)
    plt.gca().set_aspect('equal','box')
    plt.title("Common-line segments (bold)")
    plt.tight_layout()
    plt.savefig(out_png); plt.close()

def draw_len_bar(L0:float, Lf:float, out_png:str):
    plt.figure(figsize=(6,4), dpi=150)
    xs=["Antes (sin fusión)","Después (fusión)"]
    ys=[L0, Lf]
    plt.bar(xs, ys)
    for i,y in enumerate(ys):
        plt.text(i, y, f"{y:.1f} mm", ha="center", va="bottom")
    plt.ylabel("Longitud total de corte (mm)")
    plt.title("Efecto de fusión de línea común")
    plt.tight_layout()
    plt.savefig(out_png); plt.close()

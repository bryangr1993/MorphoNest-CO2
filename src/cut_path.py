# cut_path.py — Construcción de trayectos de corte y ruta (nearest + dirección óptima) con líneas comunes
from __future__ import annotations
from typing import List, Tuple, Dict, Set
import math
import numpy as np

Point  = Tuple[float,float]
Polygon= List[Point]
Polyline = List[Point]

# =========================
# Utilidades geométricas
# =========================
def seg_len(a:Point,b:Point)->float:
    return math.hypot(b[0]-a[0], b[1]-a[1])

def polyline_len(P:Polyline)->float:
    return sum(seg_len(P[i], P[i+1]) for i in range(len(P)-1))

def bbox_of_polys(polys:List[Polygon]) -> Tuple[float,float,float,float]:
    xs=[]; ys=[]
    for p in polys:
        for (x,y) in p:
            xs.append(x); ys.append(y)
    return (min(xs), min(ys), max(xs), max(ys))

def area_poly(poly:Polygon)->float:
    if len(poly)<3: return 0.0
    x = np.array([p[0] for p in poly], dtype=float)
    y = np.array([p[1] for p in poly], dtype=float)
    return 0.5*abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def sum_area(polys:List[Polygon])->float:
    return sum(area_poly(p) for p in polys)

def signed_area(poly:Polygon)->float:
    if len(poly)<3: return 0.0
    a=0.0
    for i in range(len(poly)):
        x1,y1=poly[i]; x2,y2=poly[(i+1)%len(poly)]
        a+=x1*y2-x2*y1
    return 0.5*a

# =========================
# Segmentos y línea común
# =========================
def _snap(p:Point, eps:float)->Point:
    k = 1.0/eps
    return (round(p[0]*k)/k, round(p[1]*k)/k)

def _norm_key(a:Point,b:Point,eps:float)->Tuple[Point,Point]:
    a2=_snap(a,eps); b2=_snap(b,eps)
    # clave no orientada (menor primero)
    return (a2,b2) if (a2<b2) else (b2,a2)

def explode_edges(polys:List[Polygon]) -> List[Tuple[int,Point,Point]]:
    """Explota todos los bordes (con índice de polígono)."""
    edges=[]
    for pid,poly in enumerate(polys):
        n=len(poly)
        for i in range(n):
            a=poly[i]; b=poly[(i+1)%n]
            edges.append((pid,a,b))
    return edges

def unique_segments(polys:List[Polygon], eps:float=0.03) -> Tuple[List[Tuple[Point,Point]], Dict]:
    """
    Crea el conjunto de segmentos únicos (funde duplicados colineales/coincidentes dentro de eps).
    Devuelve (lista_de_segmentos, info_dict) donde info_dict['dup_counts'] cuenta ocurrencias.
    """
    edges=explode_edges(polys)
    seen: Dict[Tuple[Point,Point], int] = {}
    segs: List[Tuple[Point,Point]] = []
    for _,a,b in edges:
        k=_norm_key(a,b,eps)
        if k not in seen:
            seen[k]=1; segs.append((k[0],k[1]))
        else:
            seen[k]+=1
    return segs, {"dup_counts": seen}

# =========================
# Strokes: cosido de segmentos
# =========================
def stitch_segments_to_strokes(segs:List[Tuple[Point,Point]], eps:float=0.03) -> List[Polyline]:
    """
    Conecta segmentos extremos-a-extremo formando polilíneas (strokes).
    Une greedily: busca nodos de grado 1 para abiertos, y si no hay, cerrados.
    """
    # mapa de adyacencias
    adj: Dict[Point, List[Point]] = {}
    def add_edge(u:Point,v:Point):
        adj.setdefault(u,[]).append(v)
        adj.setdefault(v,[]).append(u)
    for a,b in segs:
        a=_snap(a,eps); b=_snap(b,eps)
        if a==b: continue
        add_edge(a,b)

    # multiconjunto de aristas para borrar a medida que cosemos
    remain: Dict[Tuple[Point,Point], int] = {}
    def add_rem(u,v):
        k=(u,v) if u<v else (v,u)
        remain[k]=remain.get(k,0)+1
    for a,b in segs:
        a=_snap(a,eps); b=_snap(b,eps)
        if a!=b:
            add_rem(a,b)

    def take_edge(u:Point,v:Point)->bool:
        k=(u,v) if u<v else (v,u)
        c=remain.get(k,0)
        if c<=0: return False
        if c==1: remain.pop(k)
        else: remain[k]=c-1
        return True

    strokes: List[Polyline] = []

    # nodos con grado impar/1 → puntos de inicio de abiertos
    starts=[n for n,nei in adj.items() if len(nei)==1]
    visited_nodes: Set[Point]=set()

    def walk(start:Point)->Polyline:
        # avance desde start intentando prolongar en ambos sentidos
        path=[start]
        # crecer hacia delante
        cur=start
        while True:
            nxt=None
            for w in adj.get(cur,[]):
                if take_edge(cur,w):
                    nxt=w; break
            if nxt is None: break
            path.append(nxt); cur=nxt
        # crecer hacia atrás desde el comienzo
        path.reverse()
        cur=path[0]
        while True:
            nxt=None
            for w in adj.get(cur,[]):
                if take_edge(cur,w):
                    nxt=w; break
            if nxt is None: break
            path.insert(0,nxt); cur=nxt
        return path

    # primero abiertos
    for s in starts:
        if s in visited_nodes: continue
        if all(((s,t) if s<t else (t,s)) not in remain for t in adj.get(s,[])):
            continue
        stroke=walk(s)
        strokes.append(stroke)
        visited_nodes.update(stroke)

    # luego ciclos cerrados (si quedan aristas)
    while remain:
        any_edge = next(iter(remain.keys()))
        s = any_edge[0]
        stroke = walk(s)
        strokes.append(stroke)

    # filtra strokes muy pequeños (numéricos)
    strokes=[st for st in strokes if len(st)>=2 and polyline_len(st)>1e-6]
    return strokes

# =========================
# Ruta: orden y dirección
# =========================
def route_strokes_nn(strokes:List[Polyline]) -> Tuple[List[Tuple[int,bool]], float, float]:
    """
    Nearest-neighbor con elección de dirección por stroke.
    Devuelve (orden: lista de (idx, reversed?), cut_len_mm, travel_mm)
    """
    if not strokes: return [], 0.0, 0.0
    N=len(strokes)
    # precompute extremos y longitudes
    ends=[(st[0], st[-1]) for st in strokes]
    slen=[polyline_len(st) for st in strokes]
    visited=[False]*N
    order: List[Tuple[int,bool]]=[]
    cut_total=0.0; travel_total=0.0

    # arranca en el stroke cuyo inicio esté más cerca del origen (0,0) o del mínimo x,y
    def key0(i):
        x0,y0=ends[i][0]; x1,y1=ends[i][1]
        m=min((x0+y0,x0,y0,0),(x1+y1,x1,y1,1))
        return m
    cur_idx=min(range(N), key=key0)
    cur_rev=False
    visited[cur_idx]=True
    order.append((cur_idx,cur_rev))
    cut_total += slen[cur_idx]
    cur_point = ends[cur_idx][1]  # terminamos en el extremo "forward"

    # greedy
    for _ in range(N-1):
        best=None
        for j in range(N):
            if visited[j]: continue
            a=ends[j][0]; b=ends[j][1]
            d0=seg_len(cur_point, a)
            d1=seg_len(cur_point, b)
            if best is None or d0<best[0]:
                best=(d0, j, False, a)
            if d1<best[0]:
                best=(d1, j, True, b)
        d, j, rev, new_end = best
        travel_total += d
        cut_total += slen[j]
        visited[j]=True
        order.append((j,rev))
        # nuevo punto actual: si rev, recorremos b->a y terminamos en a; si no, terminamos en b
        cur_point = ends[j][0] if rev else ends[j][1]

    return order, cut_total, travel_total


def _route_from_order(strokes: List[Polyline], order_idx: List[int], start=(0.0,0.0)):
    """Dado un orden de índices, decide automáticamente la orientación de cada stroke
    para minimizar travel incremental y devuelve (orden_con_flags, cut_len, travel)."""
    if not order_idx:
        return [], 0.0, 0.0
    ends=[(st[0], st[-1]) for st in strokes]
    slen=[polyline_len(st) for st in strokes]
    cut_total = sum(slen[i] for i in order_idx)

    # elige orientación del primero según cercanía al punto de arranque
    i0 = order_idx[0]
    d0 = seg_len(start, ends[i0][0])
    d1 = seg_len(start, ends[i0][1])
    rev0 = d1 < d0   # si el final está más cerca, arrancamos de ahí y recorremos al revés
    order_flags=[(i0, rev0)]
    cur_point = ends[i0][0] if rev0 else ends[i0][1]
    travel= min(d0,d1)

    for idx in order_idx[1:]:
        a,b = ends[idx]
        d_to_a = seg_len(cur_point, a)
        d_to_b = seg_len(cur_point, b)
        rev = d_to_a > d_to_b   # si llegar a 'b' es más corto, recorremos b->a (rev=True)
        travel += min(d_to_a, d_to_b)
        order_flags.append((idx, rev))
        cur_point = a if rev else b

    return order_flags, cut_total, travel

def two_opt_order(strokes: List[Polyline], init_order_flags: List[Tuple[int,bool]], max_iter: int = 200):
    """2-opt sobre el orden (no fija orientaciones dentro del lazo; se recalculan greedy)."""
    order_idx = [i for (i,_) in init_order_flags]
    best_flags, best_cut, best_travel = _route_from_order(strokes, order_idx)
    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        n = len(order_idx)
        for i in range(1, n-2):
            for j in range(i+1, n-0):
                new_idx = order_idx[:i] + order_idx[i:j][::-1] + order_idx[j:]
                _, _, tr = _route_from_order(strokes, new_idx)
                if tr + 1e-6 < best_travel:
                    order_idx = new_idx
                    best_flags, best_cut, best_travel = _route_from_order(strokes, order_idx)
                    improved = True
        # corta temprano si ya no mejora
    return best_flags, best_cut, best_travel




# =========================
# Pipeline de métricas
# =========================
def plan_and_metrics(polys:List[Polygon],
                     eps_common:float=0.03) -> Dict[str, float | int | List]:
    """
    Calcula strokes y ruta antes y después de fusión de línea común.
    Devuelve dict con métricas y órdenes.
    """
    # --- BEFORE: sin fusión (cuenta seam dos veces)
    all_edges=[]
    for P in polys:
        n=len(P)
        for i in range(n):
            a=P[i]; b=P[(i+1)%n]
            all_edges.append((a,b))
    strokes_before = stitch_segments_to_strokes(all_edges, eps=eps_common)
    order_b_nn, cut_len_b, travel_b = route_strokes_nn(strokes_before)
    order_b, cut_len_b, travel_b = two_opt_order(strokes_before, order_b_nn)
    pierces_b = len(strokes_before)

    # --- AFTER: con fusión (únicos)
    uniq, info = unique_segments(polys, eps=eps_common)
    strokes_after = stitch_segments_to_strokes(uniq, eps=eps_common)
    order_a_nn, cut_len_a, travel_a = route_strokes_nn(strokes_after)
    order_a, cut_len_a, travel_a = two_opt_order(strokes_after, order_a_nn)
    pierces_a = len(strokes_after)


    return {
        "strokes_before": strokes_before,
        "strokes_after": strokes_after,
        "order_before": order_b,
        "order_after": order_a,
        "cut_len_before": cut_len_b,
        "cut_len_after":  cut_len_a,
        "travel_before":  travel_b,
        "travel_after":   travel_a,
        "pierces_before": pierces_b,
        "pierces_after":  pierces_a,
    }

# =========================
# Área y utilización
# =========================
def area_kpis(remnant:Polygon, polys:List[Polygon]) -> Dict[str,float]:
    parts_area = sum_area(polys)
    rem_area   = area_poly(remnant)
    # AABB de lo colocado
    x0,y0,x1,y1 = bbox_of_polys(polys)
    w = max(0.0, x1-x0); h = max(0.0, y1-y0)
    aabb_area = w*h if w>0 and h>0 else 0.0

    util_container = 100.0 * parts_area / rem_area if rem_area>0 else 0.0
    util_aabb      = 100.0 * parts_area / aabb_area if aabb_area>0 else 0.0

    return {
        "parts_area_mm2": parts_area,
        "rem_area_mm2":   rem_area,
        "aabb_area_mm2":  aabb_area,
        "aabb_width_mm":  w,
        "aabb_height_mm": h,
        "util_container_pct": util_container,
        "util_aabb_pct":      util_aabb
    }

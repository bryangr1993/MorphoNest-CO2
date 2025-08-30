# nfp_refine.py (consolidado)
import os, time, math, copy
from typing import List, Tuple, Any
import pyclipper as pc

# --- util bool env ---
def _env_bool(name: str, default: bool=False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return str(v).strip().lower() not in ("0","false","no","off","")

CLIP_S = int(os.getenv("MN_CLIP_SCALE", "10000"))  # antes usábamos 100000
MOVE_EPS = 1e-6


# --- placements helpers (fallback) ---
try:
    from refine_demo import _pl_read, _pl_make_like
except Exception:
    def _pl_read(p):
        if isinstance(p, dict):
            i = int(p.get('idx', p.get('id', p.get('i', 0))))
            r = float(p.get('rot', p.get('rotation_deg', 0.0)) or 0.0)
            x = float(p.get('x_mm', p.get('x', 0.0)))
            y = float(p.get('y_mm', p.get('y', 0.0)))
            return i, r, x, y
        i = int(getattr(p, 'idx', getattr(p, 'id', getattr(p, 'i', 0))))
        r = float(getattr(p, 'rot', getattr(p, 'rotation_deg', 0.0)) or 0.0)
        x = float(getattr(p, 'x_mm', getattr(p, 'x', 0.0)))
        y = float(getattr(p, 'y_mm', getattr(p, 'y', 0.0)))
        return i, r, x, y
    def _pl_make_like(sample, x_mm, y_mm):
        if isinstance(sample, dict):
            q = dict(sample); q['x_mm']=float(x_mm); q['y_mm']=float(y_mm); return q
        q = copy.copy(sample)
        try:
            if hasattr(q,'x_mm'): q.x_mm=float(x_mm)
            elif hasattr(q,'x'):   q.x=float(x_mm)
            else: setattr(q,'x_mm',float(x_mm))
            if hasattr(q,'y_mm'): q.y_mm=float(y_mm)
            elif hasattr(q,'y'):   q.y=float(y_mm)
            else: setattr(q,'y_mm',float(y_mm))
        except Exception:
            q={'like':type(sample).__name__,'x_mm':float(x_mm),'y_mm':float(y_mm)}
        return q

# --- parts normalization ---
def _to_float(v):
    try: return float(v)
    except: return None

def _coerce_points(poly):
    if isinstance(poly, dict):
        for k in ("outer","pts","points","xy","coords","vertices","poly"): 
            if k in poly: poly=poly[k]; break
    if not isinstance(poly, list): return []
    if poly and isinstance(poly[0], dict):
        out=[]
        for pt in poly:
            xf=_to_float(pt.get('x', pt.get('X', pt.get('cx'))))
            yf=_to_float(pt.get('y', pt.get('Y', pt.get('cy'))))
            if xf is not None and yf is not None: out.append((xf,yf))
        return out
    if poly and isinstance(poly[0], (list,tuple)):
        out=[]; 
        for it in poly:
            if len(it)>=2:
                xf=_to_float(it[0]); yf=_to_float(it[1])
                if xf is not None and yf is not None: out.append((xf,yf))
        return out
    flat=[_to_float(t) for t in poly]; flat=[v for v in flat if v is not None]
    out=[]; 
    for i in range(0,len(flat)-1,2): out.append((flat[i], flat[i+1]))
    return out

def normalize_parts(parts_raw):
    out=[]
    if not parts_raw: return out
    def _minxy(P): 
        xs=[x for x,_ in P]; ys=[y for _,y in P]; return min(xs),min(ys)
    if isinstance(parts_raw[0], dict) and "poly" in parts_raw[0]:
        for pr in parts_raw:
            cnt=int(pr.get("count", pr.get("qty",1)))
            pts=_coerce_points(pr["poly"])
            if len(pts)>=3:
                mx,my=_minxy(pts); pts=[(x-mx,y-my) for (x,y) in pts]
                for _ in range(max(1,cnt)): out.append(pts)
    else:
        for poly in parts_raw:
            pts=_coerce_points(poly)
            if len(pts)>=3:
                mx,my=_minxy(pts); pts=[(x-mx,y-my) for (x,y) in pts]
                out.append(pts)
    return out

# --- small geom ---
def _rot_poly(P, deg):
    if not deg: return [(float(x),float(y)) for (x,y) in P]
    th=math.radians(deg); ct,st=math.cos(th),math.sin(th)
    return [(ct*x-st*y, st*x+ct*y) for (x,y) in P]
def _shift_poly(P, dx, dy): return [(x+dx,y+dy) for (x,y) in P]
def _bbox(P):
    xs=[x for x,_ in P]; ys=[y for _,y in P]
    return min(xs),min(ys),max(xs),max(ys)
def _aabb(P):
    xs=[x for x,_ in P]; ys=[y for _,y in P]
    return (min(xs), min(ys), max(xs), max(ys))
def _aabb_overlap(a,b, pad=0.0):
    return not (a[2] < b[0]-pad or b[2] < a[0]-pad or
                a[3] < b[1]-pad or b[3] < a[1]-pad)

# --- robust inside/overlap (clipper) ---

# === Guardrails: validación global y saneo estricto ===

def _all_valid(remnant, parts, placements, S=CLIP_S):
    """
    Devuelve (ok, outside_area_mm2, overlap_area_mm2, bad_idx_set)
    - 'bad' contiene índices de piezas fuera o en solape.
    """
    # contenedor a escala entera
    R = [[int(round(x*S)), int(round(y*S))] for (x,y) in remnant]

    # todas las piezas como polígonos absolutos
    polys = []
    for p in placements:
        i, r, x, y = _pl_read(p)
        polys.append(_shift_poly(_rot_poly(parts[i], r), x, y))

    # chequeo rápido AABB contra la banda/contenedor
    X0 = min(x for x,_ in remnant); X1 = max(x for x,_ in remnant)
    Y0 = min(y for _,y in remnant); Y1 = max(y for _,y in remnant)
    def _aabb(P):
        xs=[x for x,_ in P]; ys=[y for _,y in P]
        return (min(xs),min(ys),max(xs),max(ys))

    bad = set()
    boxes = [_aabb(P) for P in polys]
    for i,(x0,y0,x1,y1) in enumerate(boxes):
        if x0 < X0 - 1e-9 or x1 > X1 + 1e-9 or y0 < Y0 - 1e-9 or y1 > Y1 + 1e-9:
            bad.add(i)

    # área fuera (P - R)
    outA = 0.0
    for i,P in enumerate(polys):
        Pi = [[int(round(x*S)), int(round(y*S))] for (x,y) in P]
        c  = pc.Pyclipper()
        c.AddPath(Pi, pc.PT_SUBJECT, True)
        c.AddPath(R,  pc.PT_CLIP,    True)
        diff = c.Execute(pc.CT_DIFFERENCE, pc.PFT_NONZERO, pc.PFT_NONZERO)
        if diff:
            a = sum(abs(pc.Area(d)) for d in diff)
            if a > 0:
                outA += a
                bad.add(i)

    # solape por pares (AABB padding para no llamar a Clipper en pares imposibles)
    ovA = 0.0
    pad = 0.05  # mm
    def aabb_overlap(a,b):
        return not (a[2] < b[0]-pad or b[2] < a[0]-pad or a[3] < b[1]-pad or b[3] < a[1]-pad)

    for i in range(len(polys)):
        Pi = [[int(round(x*S)), int(round(y*S))] for (x,y) in polys[i]]
        for j in range(i+1, len(polys)):
            if not aabb_overlap(boxes[i], boxes[j]): 
                continue
            Pj = [[int(round(x*S)), int(round(y*S))] for (x,y) in polys[j]]
            c  = pc.Pyclipper()
            c.AddPath(Pi, pc.PT_SUBJECT, True)
            c.AddPath(Pj, pc.PT_CLIP,    True)
            inter = c.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
            if inter:
                a = sum(abs(pc.Area(d)) for d in inter)
                if a > 0:
                    ovA += a
                    bad.add(i); bad.add(j)

    ok = (outA == 0 and ovA == 0)
    # devuelve áreas en mm²
    return ok, outA/(S*S), ovA/(S*S), bad


def _final_sanitize_strict(remnant, parts, placements, anchor="TL",
                           grid_mm=1.0, max_tries=None, allow_drop=True):
    """
    Garantiza inside && !overlap. Si no puede arreglar, opcionalmente
    deja piezas fuera de la solución (unplaced) en orden estable.
    """
    if max_tries is None:
        max_tries = int(os.getenv("MN_SAN_MAX_TRIES", "8"))
    pl=[copy.deepcopy(p) for p in placements]
    # vector de retroceso según ancla
    g = {"TL":(-1.0,-1.0), "TR":(1.0,-1.0), "BL":(-1.0,1.0), "BR":(1.0,1.0)}
    gx, gy = g.get(anchor, (-1.0, -1.0))
    for _ in range(max_tries):
        ok, outA, ovA, bad = _all_valid(remnant, parts, pl)
        if ok: return pl, []
        if not bad: break
        # intenta retroceder piezas "malas" en pasos decrecientes
        step = max(grid_mm, 0.5)
        moved=False
        for k in sorted(bad):
            idx, rot, x, y = _pl_read(pl[k])
            Prot = _rot_poly(parts[idx], rot)
            # probar unos cuantos pequeños retrocesos
            found=False
            for t in range(1,6):
                dx = -gx * step * (1.0/t)
                dy = -gy * step * (1.0/t)
                cand = _shift_poly(Prot, x+dx, y+dy)
                # vecinos
                neigh=[]
                for j in range(len(pl)):
                    if j==k: continue
                    ii, rr, xx, yy = _pl_read(pl[j])
                    neigh.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
                inside, overlap = _inside_and_overlap(remnant, cand, neigh)
                if inside and not overlap:
                    pl[k] = _pl_make_like(pl[k], x+dx, y+dy)
                    found=True; moved=True; break
            if not found and allow_drop:
                # quita la pieza de la solución
                pl[k] = None
                moved=True
        pl = [p for p in pl if p is not None]
        if not moved: break
    # verificación final
    ok, outA, ovA, bad = _all_valid(remnant, parts, pl)
    if not ok and allow_drop:
        # última barrida: elimina las conflictivas restantes
        keep=[]
        for i,p in enumerate(pl):
            if i in bad: continue
            keep.append(p)
        pl=keep
        ok, outA, ovA, _ = _all_valid(remnant, parts, pl)
    return pl, []


def _inside_and_overlap(remnant, moveP, neighs, S=CLIP_S):
    # --- filtro rápido por AABB + cap de vecinos ---
    if neighs:
        bx0, by0, bx1, by1 = _bbox(moveP)
        pad = 0.5  # mm
        filt = []
        for Q in neighs:
            q0, q1, q2, q3 = _bbox(Q)
            if not (q0 > bx1 + pad or q2 < bx0 - pad or q1 > by1 + pad or q3 < by0 - pad):
                filt.append(Q)
        cap = int(os.getenv("MN_OVERLAP_MAX_NEIGH", "24"))
        neighs = filt[:cap]

    def _path(P):
        return [[int(round(x*S)), int(round(y*S))] for (x,y) in P]

    subj=_path(moveP); rem=_path(remnant)
    c=pc.Pyclipper(); c.AddPath(subj,pc.PT_SUBJECT,True); c.AddPath(rem,pc.PT_CLIP,True)
    inter=c.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    a_move=abs(pc.Area(subj))/(S*S); a_inter=sum(abs(pc.Area(p))/(S*S) for p in inter)
    if a_inter < a_move*0.998: return False, True
    if not neighs: return True, False
    c2=pc.Pyclipper(); c2.AddPath(subj,pc.PT_SUBJECT,True)
    c2.AddPaths([_path(Q) for Q in neighs], pc.PT_CLIP, True)
    inter2=c2.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    return True, len(inter2)>0

# --- operators ---
def compact_solution(remnant, parts, placements, grid_mm, micro_deg): return placements

def horizontal_squeeze(remnant, parts, placements, grid_mm, micro_deg):
    if not placements: return placements
    xs=[_pl_read(p)[2] for p in placements]; dx=-min(xs) if xs else 0.0
    if abs(dx)<1e-12: return placements
    return [_pl_make_like(p, _pl_read(p)[2]+dx, _pl_read(p)[3]) for p in placements]

def slide_to_contact(remnant, parts, placements, grid_mm, tol_mm=0.05, passes=2, **kw):
    from raster_fit import raster_compact
    return raster_compact(remnant, parts, placements,
                          grid_mm=grid_mm,
                          keep_margin_right_mm=float(os.getenv("MN_MARGIN_RIGHT_MM","0.0")),
                          keep_margin_top_mm=float(os.getenv("MN_MARGIN_TOP_MM","0.0")),
                          max_passes=max(1,int(passes)))

def _pick_rots(idx, allowed_per_piece, fallback=(0.0,180.0)):
    if allowed_per_piece and idx < len(allowed_per_piece) and allowed_per_piece[idx]:
        return sorted({float(r)%360.0 for r in allowed_per_piece[idx]})
    return list(fallback)
def _rot_candidates(idx, allowed_per_piece, global_rots=(0.0,180.0)):
    return _pick_rots(idx, allowed_per_piece, fallback=global_rots)
# --- rotación: helpers de micro y rejilla ---
def _micro_cfg():
    allow = os.getenv("MN_ALLOW_MICRO","0") == "1"
    d = float(os.getenv("MN_MICRO_DEG","2"))         # tamaño del micro giro
    steps = int(os.getenv("MN_MICRO_STEPS","1"))     # ±steps * d  (1 => {0,±d})
    snap = float(os.getenv("MN_ROT_SNAP_DEG","0"))   # 0 = sin snap angular
    return allow, d, steps, snap

def _snap_angle(a, snap_deg):
    if snap_deg <= 0: return a % 360.0
    k = round(a / snap_deg)
    return (k * snap_deg) % 360.0

def _augment_rots(base_rots):
    """A partir de un conjunto base, añade micro-giros alrededor de cada uno."""
    allow, d, steps, snap = _micro_cfg()
    if not allow or d <= 0 or steps <= 0: 
        return sorted({_snap_angle(r, snap) for r in base_rots})
    out=set()
    for r0 in base_rots:
        for k in range(-steps, steps+1):
            out.add(_snap_angle(r0 + k*d, snap))
    return sorted(out)

def _pack_rots_for_item(idx, allowed_per_piece, global_fallback=(0.0,90.0,180.0,270.0)):
    """
    Rotaciones candidatas a usar en EL PACK INICIAL (más conservador).
    - Si hay restricciones por pieza -> solo esas (sin micro salvo que coincidan con el snap).
    - Si no hay restricciones -> ortogonales; permite un sweep opcional.
    """
    # restricciones por pieza
    if allowed_per_piece and idx < len(allowed_per_piece) and allowed_per_piece[idx]:
        return sorted({float(r)%360.0 for r in allowed_per_piece[idx]})

    # sin restricciones: ortogonales por defecto
    rots = list(global_fallback)

    # sweep opcional para el pack (p. ej., cada 10°), desactivado por defecto
    sweep = float(os.getenv("MN_PACK_ROT_SWEEP_DEG","0"))
    if sweep > 0:
        g=set()
        a=0.0
        while a < 180.0 - 1e-9:  # simetría 180°
            g.add(a)
            a += sweep
        rots = sorted(g)
    return rots

def _search_rots_for_refine(idx, allowed_per_piece, current_rot=None, global_fallback=(0.0,90.0,180.0,270.0)):
    """
    Rotaciones candidatas durante EL REFINADO VECTORIAL (más agresivo).
    - Respeta restricciones por pieza cuando existen.
    - Si no hay, parte del fallback y añade micro en torno a cada base y al ángulo actual.
    """
    # base según restricciones o fallback
    if allowed_per_piece and idx < len(allowed_per_piece) and allowed_per_piece[idx]:
        base = sorted({float(r)%360.0 for r in allowed_per_piece[idx]})
    else:
        base = list(global_fallback)
    # añade el ángulo actual para explorar alrededor
    if current_rot is not None:
        base = list(set(base + [float(current_rot)%360.0]))
    # micro-giros (según env)
    return _augment_rots(base)


def rect_pack_in_band(remnant, parts, placements, grid_mm=1.0, allowed_per_piece=None):
    xs=[p[0] for p in remnant]; ys=[p[1] for p in remnant]
    x0,x1=min(xs),max(xs); y0,y1=min(ys),max(ys)
    def _aabb_wh(P):
        b=_bbox(P); return (b[2]-b[0], b[3]-b[1])
    items=[]
    for k,p in enumerate(placements):
        idx,rot,_,_= _pl_read(p)
        best=None
        for r in _pick_rots(idx, allowed_per_piece):
            Pr=_rot_poly(parts[idx], r); w,h=_aabb_wh(Pr); sc=(h,-w)
            if (best is None) or (sc<best[0]): best=(sc,r,w,h)
        items.append((k,idx,best[1],best[2],best[3]))
    row_y=y0; row_h=0.0; x=x0
    placed=[]; x_bounds={}; slack_x=0.5*grid_mm
    for (k,idx,rot,w,h) in sorted(items, key=lambda t:(-t[4],-t[3])):
        if x + w > x1 + 1e-12:
            row_y=min(row_y+row_h, y1-h); row_h=0.0; x=x0
        if x + w > x1 + 1e-12:
            row_y=min(row_y+h, y1-h); x=x0
        px=max(x0, min(x, x1-w)); py=max(y0, min(row_y, y1-h))
        row_h=max(row_h,h); x_next=px+w
        xmin_cell=max(x0, px - slack_x); xmax_cell=min(x1-w, x_next - w + slack_x)
        x_bounds[k]=(xmin_cell, max(xmin_cell, xmax_cell))
        base=placements[k]; q=_pl_make_like(base, px, py)
        if isinstance(q,dict): q['rot']=rot
        else:
            try: setattr(q,'rot',rot)
            except Exception: pass
        placed.append((k,q)); x=x_next
    placed.sort(key=lambda t:t[0])
    out=[q for _,q in placed]
    return out, x_bounds

def vector_compact_dl(remnant, parts, placements, step_mm=1.0, passes=2, tol=0.02,
                      allowed_per_piece=None, global_rots=(0.0,180.0), x_bounds=None, grid_mm=1.0, tracer=None):
    try:
        import pyclipper  # noqa: F401
    except Exception:
        return placements

    t1 = time.time()
    t_budget = float(os.getenv("MN_COMPACT_TIME_S","6"))
    gm = max(0.5, float(grid_mm))  # Add normalization at start
    xs=[p[0] for p in remnant]; ys=[p[1] for p in remnant]
    X0,X1=min(xs),max(xs); Y0,Y1=min(ys),max(ys)
    anchor = os.getenv("MN_ANCHOR", "TL").upper()  # 'TL','TR','BL','BR'
    def clamp_xy(x,y,Prot,k=None):
        b=_bbox(Prot); w=b[2]-b[0]; h=b[3]-b[1]
        x=min(max(x, X0-b[0]), X1-w-b[0])
        if x_bounds and (k in x_bounds):
            xmin,xmax=x_bounds[k]; x=min(max(x, xmin), xmax)
        y=min(max(y, Y0-b[1]), Y1-h-b[1])
        return x,y
    def neigh_polys(k, pls):
        out=[]
        for j in range(len(pls)):
            if j==k: continue
            ii, rr, xx, yy = _pl_read(pls[j])
            out.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
        return out
    def better(bx,by, tx,ty):
        if anchor in ("TL","TR"):  # preferimos y grande (arriba)
            if ty > by + 1e-9: return True
            if abs(ty-by) < 1e-9:
                return (tx < bx - 1e-9) if anchor=="TL" else (tx > bx + 1e-9)
            return False
        else:  # BL,BR: preferimos y pequeño (abajo)
            if ty < by - 1e-9: return True
            if abs(ty-by) < 1e-9:
                return (tx < bx - 1e-9) if anchor=="BL" else (tx > bx + 1e-9)
            return False
    pl=[copy.deepcopy(p) for p in placements]
    order=sorted(range(len(pl)), key=lambda k:_pl_read(pl[k])[3], reverse=True)
    # pl normalizado:
    all_polys = []
    for j in range(len(pl)):
        ii, rr, xx, yy = _pl_read(pl[j])
        all_polys.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
    for _ in range(max(1,int(passes))):
        moved=False
        for k in order:
            # time guard
            if (time.time() - t1) > t_budget:
                return pl
            idx,rot0,x0,y0=_pl_read(pl[k]); best=None
            # candidatas de rotación para refino (respeta restricciones, añade micro si procede)
            rots = _search_rots_for_refine(idx, allowed_per_piece, current_rot=rot0,
                                global_fallback=global_rots)
            for rot in rots:
                Prot=_rot_poly(parts[idx], rot)
                cx,cy=clamp_xy(x0,y0,Prot,k)
                P=_shift_poly(Prot,cx,cy); neigh=neigh_polys(k,pl)
                ok,ov=_inside_and_overlap(remnant,P,neigh)
                if not ok or ov:
                    grid=max(step_mm,1.0); found=False
                    for dy in (0, grid, -grid):
                        for dx in (0, 0.5*grid, -0.5*grid, grid, -grid):
                            tx,ty=clamp_xy(cx+dx,cy+dy,Prot,k)
                            cand=_shift_poly(Prot,tx,ty); ok2,ov2=_inside_and_overlap(remnant,cand,neigh)
                            if ok2 and not ov2: cx,cy=tx,ty; P=cand; found=True; break
                        if found: break
                    if not found: 
                        continue
                bx,by=cx,cy; step=float(step_mm)
                budget = int(os.getenv("MN_COMPACT_STEPS","160"))
                steps = 0
                while step>=max(0.25,tol) and steps < budget:
                    if (time.time() - t1) > t_budget:
                        return pl
                    improved=False
                    if os.getenv("MN_ANCHOR","TL").upper()=="TL":
                        moves=((0,+step),(-step,0),(-step,+step))
                    elif os.getenv("MN_ANCHOR","TL").upper()=="TR":
                        moves=((0,+step),(+step,0),(+step,+step))
                    elif os.getenv("MN_ANCHOR","TL").upper()=="BL":
                        moves=((0,-step),(-step,0),(-step,-step))
                    else:
                        moves=((0,-step),(+step,0),(+step,-step))
                    for dx,dy in moves:
                        tx,ty=clamp_xy(bx+dx,by+dy,Prot,k)
                        if abs(tx-bx)<MOVE_EPS and abs(ty-by)<MOVE_EPS:
                            continue
                        cand=_shift_poly(Prot,tx,ty)
                        ok3,ov3=_inside_and_overlap(remnant,cand,neigh)
                        if ok3 and not ov3 and better(bx,by,tx,ty):
                            bx,by=tx,ty; improved=True; break
                    steps += 1
                    if not improved:
                        step*=0.5
                # Criterio de puntuación: ↑ y luego ← (o según ancla)
                anch=os.getenv("MN_ANCHOR","TL").upper()
                if anch in ("TL","TR"):
                    score = (-by, bx if anch=="TL" else -bx)
                else:
                    score = (by, bx if anch=="BL" else -bx)
                if (best is None) or (score<best[0]): 
                    best=(score,rot,bx,by)

            if best is not None:
                # best=(score, rot, bx, by)
                _, brot, bx, by = best
                Prot = _rot_poly(parts[idx], brot)
                cand = _shift_poly(Prot, bx, by)

                # Revalida contra TODAS las piezas usando el estado ACTUAL de pl (no all_polys)
                full_neigh = []
                for j in range(len(pl)):
                    if j == k: continue
                    ii, rr, xx, yy = _pl_read(pl[j])
                    full_neigh.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
                ok_final, ov_final = _inside_and_overlap(remnant, cand, full_neigh)
                if tracer:
                    # polígono actual antes del movimiento (fiable)
                    ii0, rr0, xx0, yy0 = _pl_read(pl[k])
                    P_cur = _shift_poly(_rot_poly(parts[ii0], rr0), xx0, yy0)
                    tracer.move("vector_compact", k, P_cur, cand, ok_final and not ov_final, 0.0, 0.0)

                if ok_final and not ov_final:
                    # aplica posición y rotación
                    pl[k] = _pl_make_like(pl[k], bx, by)
                    if isinstance(pl[k], dict):
                        pl[k]['rot'] = brot
                    else:
                        try: setattr(pl[k], 'rot', brot)
                        except Exception: pass
                    moved = True
        
        # cinturón de seguridad al final de cada pasada global
        pl = _enforce_valid(remnant, parts, pl, grid_mm=gm)  # Use normalized gm
        # re-sincroniza all_polys con el estado actual
        all_polys = []
        for j in range(len(pl)):
            ii, rr, xx, yy = _pl_read(pl[j])
            all_polys.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))

        if not moved: break
    return pl

# --- edge snap (paralelo) ---
def _seg_angle(p,q): return math.atan2(q[1]-p[1], q[0]-p[0])
def _seg_len(p,q):   return ((q[0]-p[0])**2+(q[1]-p[1])**2)**0.5
def _proj_overlap(p1,q1,p2,q2):
    L=_seg_len(p1,q1); 
    if L<1e-9: return 0.0
    ux,uy=(q1[0]-p1[0])/L,(q1[1]-p1[1])/L
    def proj(t): return (t[0]-p1[0])*ux+(t[1]-p1[1])*uy
    a,b=0.0,L; c,d=sorted([proj(p2),proj(q2)])
    left=max(a,c); right=min(b,d)
    return max(0.0,right-left)
def _edge_pairs(P,Q,ang_eps):
    EP=[(P[i],P[(i+1)%len(P)]) for i in range(len(P))]
    EQ=[(Q[i],Q[(i+1)%len(Q)]) for i in range(len(Q))]
    out=[]
    for (a,b) in EP:
        th1=_seg_angle(a,b)
        for (c,d) in EQ:
            th2=_seg_angle(c,d)
            da=abs((th1-th2+math.pi)%(2*math.pi)-math.pi)
            if da<=ang_eps: out.append(((a,b),(c,d),th1))
    return out
def _orth_dist_to_line(p,q,r):
    vx=q[0]-p[0]; vy=q[1]-p[1]; nx=-vy; ny=vx
    nlen=(nx*nx+ny*ny)**0.5
    if nlen<1e-12: return 0.0
    return ((r[0]-p[0])*nx+(r[1]-p[1])*ny)/nlen
def snap_to_common_edges(remnant, parts, pl, ang_eps=0.5*math.pi/180.0, snap_dist=0.35, min_gain=0.5, passes=2, tracer=None):
    """
    Alinea bordes casi paralelos si hay solape proyectado >= min_gain y distancia ortogonal <= snap_dist.
    Robusto: antes de confirmar el snap revalida contra TODOS los vecinos (no solo los filtrados).
    """
    if not pl: 
        return pl
    # precompute polígonos actuales de todas las piezas
    all_polys = []
    for j in range(len(pl)):
        ii, rr, xx, yy = _pl_read(pl[j])
        all_polys.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))

    t1 = time.time()
    t_budget = float(os.getenv("MN_SNAP_TIME_S","4"))

    for _ in range(max(1, int(passes))):
        moved = False
        for k in range(len(pl)):
            if (time.time() - t1) > t_budget:
                return pl
            idx, rot, x, y = _pl_read(pl[k])
            P = all_polys[k]
            bP = _bbox(P)

            # Filtra vecinos “cercanos” por AABB para generar candidatos (rápido)
            pad = max(snap_dist * 2.0, 1.0)
            neigh_idx = []
            for j in range(len(pl)):
                if j == k: 
                    continue
                bQ = _bbox(all_polys[j])
                if not (bQ[0] > bP[2] + pad or bQ[2] < bP[0] - pad or
                        bQ[1] > bP[3] + pad or bQ[3] < bP[1] - pad):
                    neigh_idx.append(j)

            max_neigh = int(os.getenv("MN_SNAP_MAX_NEIGH","12"))
            neigh_idx = neigh_idx[:max_neigh]
            neigh = [all_polys[j] for j in neigh_idx]

            # Genera candidatos con el conjunto filtrado
            best = None
            EP = [(P[i], P[(i+1) % len(P)]) for i in range(len(P))]
            for j in neigh_idx:
                Q = all_polys[j]
                EQ = [(Q[i], Q[(i+1) % len(Q)]) for i in range(len(Q))]
                pairs = 0
                max_pairs = int(os.getenv("MN_SNAP_MAX_PAIRS","400"))
                for (a,b) in EP:
                    if _seg_len(a,b) < min_gain: 
                        continue
                    th1 = _seg_angle(a,b)
                    for (c,d) in EQ:
                        if _seg_len(c,d) < min_gain: 
                            continue
                        pairs += 1
                        if pairs > max_pairs: 
                            break
                        th2 = _seg_angle(c,d)
                        da = abs((th1 - th2 + math.pi) % (2*math.pi) - math.pi)
                        if da > ang_eps: 
                            continue
                        ov = _proj_overlap(a,b,c,d)
                        if ov < min_gain: 
                            continue
                        dist = _orth_dist_to_line(a,b,c)
                        if abs(dist) <= snap_dist:
                            nx = -(b[1] - a[1]); ny = (b[0] - a[0])
                            nlen = (nx*nx + ny*ny) ** 0.5
                            if nlen < 1e-12: 
                                continue
                            dx = (dist * (-nx)) / nlen
                            dy = (dist * (-ny)) / nlen
                            sc = abs(dist)  # menor desplazamiento = mejor
                            # Guarda mejor candidato (todavía no confirmes)
                            if (best is None) or (sc < best[0]):
                                best = (sc, dx, dy)
                    if pairs > max_pairs: 
                        break

            if best is not None:
                # Candidato hallado con vecinos filtrados -> revalida contra TODOS los vecinos antes de aplicar
                _, dx, dy = best
                cand = [(px + dx, py + dy) for (px, py) in P]
                full_neigh = [all_polys[j] for j in range(len(pl)) if j != k]
                ok_final, ov_final = _inside_and_overlap(remnant, cand, full_neigh)
                if tracer:
                    tracer.move("snap", k, P, cand, ok_final and not ov_final, 0.0, 0.0)

                if ok_final and not ov_final:
                    # Confirmar move
                    pl[k] = _pl_make_like(pl[k], x + dx, y + dy)
                    all_polys[k] = cand
                    moved = True

        if not moved:
            break
    return pl

# --- sanitize (garantiza inside && !overlap) ---
def _final_sanitize(remnant, parts, placements, x_bounds=None, grid_mm=1.0):
    try:
        import pyclipper  # noqa
    except Exception:
        return placements
    xs=[p[0] for p in remnant]; ys=[p[1] for p in remnant]
    X0,X1=min(xs),max(xs); Y0,Y1=min(ys),max(ys)
    def clamp_xy(Prot,x,y,k=None):
        b=_bbox(Prot); w=b[2]-b[0]; h=b[3]-b[1]
        x=min(max(x, X0-b[0]), X1-w-b[0])
        if x_bounds and (k in x_bounds):
            xmin,xmax=x_bounds[k]; x=min(max(x, xmin), xmax)
        y=min(max(y, Y0-b[1]), Y1-h-b[1])
        return x,y
    def neigh_polys(k, pls):
        out=[]
        for j in range(len(pls)):
            if j==k: continue
            ii, rr, xx, yy = _pl_read(pls[j])
            out.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
        return out
    def find_free(Prot, neigh, k):
        gx=max(grid_mm,1.0)
        b=_bbox(Prot); w=b[2]-b[0]; h=b[3]-b[1]
        if x_bounds and (k in x_bounds): xmin,xmax=x_bounds[k]
        else: xmin, xmax = X0, X1 - w
        xs_try=[]; x_cur=xmin
        while x_cur <= xmax + 1e-9: xs_try.append(x_cur); x_cur += gx
        if not xs_try: xs_try=[xmin]
        y_cur=Y0; y_max=Y1 - h
        while y_cur <= y_max + 1e-9:
            for xc in xs_try:
                tx,ty=clamp_xy(Prot, xc, y_cur, k)
                cand=_shift_poly(Prot, tx, ty)
                ok,ov=_inside_and_overlap(remnant, cand, neigh)
                if ok and not ov: return tx,ty
            y_cur += gx
        return None
    pl=[copy.deepcopy(p) for p in placements]
    for k in range(len(pl)):
        idx, rot, x, y = _pl_read(pl[k])
        Prot=_rot_poly(parts[idx], rot)
        neigh=neigh_polys(k, pl)
        P=_shift_poly(Prot, x, y)
        ok,ov=_inside_and_overlap(remnant, P, neigh)
        if ok and not ov: continue
        # local
        found=False
        for dy in (0, grid_mm, -grid_mm, 2*grid_mm, -2*grid_mm):
            for dx in (0, 0.5*grid_mm, -0.5*grid_mm, grid_mm, -grid_mm):
                tx,ty=clamp_xy(Prot, x+dx, y+dy, k)
                cand=_shift_poly(Prot, tx, ty)
                ok2,ov2=_inside_and_overlap(remnant, cand, neigh)
                if ok2 and not ov2: pl[k]=_pl_make_like(pl[k], tx, ty); found=True; break
            if found: break
        if found: continue
        # global
        hit=find_free(Prot, neigh, k)
        if hit is not None:
            pl[k]=_pl_make_like(pl[k], hit[0], hit[1])
        else:
            tx,ty=clamp_xy(Prot, x, y, k)
            pl[k]=_pl_make_like(pl[k], tx, ty)
    return pl

def stripe_pack_in_band(remnant, parts, placements, grid_mm=1.0, allowed_per_piece=None):
    xs=[p[0] for p in remnant]; ys=[p[1] for p in remnant]
    x0,x1=min(xs),max(xs); y0,y1=min(ys),max(ys)
    W=x1-x0; H=y1-y0
    S=int(float(os.getenv("MN_STRIPES", os.getenv("MN_BAND_MIN_COLS","3")))); S=max(1,S)
    sw=W/float(S)
    pack_up = os.getenv("MN_PACK_UP","1")=="1"  # <<< clave

    def _aabb_wh(P):
        b=_bbox(P); return (b[2]-b[0], b[3]-b[1])

    items=[]
    for k,p in enumerate(placements):
        idx,rot,_,_=_pl_read(p)
        best=None
        cand_rots = _pack_rots_for_item(idx, allowed_per_piece)
        for r in cand_rots:
            Pr=_rot_poly(parts[idx], r)
            b=_bbox(Pr); w,h=b[2]-b[0], b[3]-b[1]
            sc=(w,h)  # preferimos caber en franja: minimiza ancho; si empata, alto
            if (best is None) or (sc<best[0]): best=(sc,r,w,h)
        items.append((k,idx,best[1],best[2],best[3]))

    # “fill” por franja: si pack_up, empezamos en y1 y restamos; si no, sumamos desde y0
    fill = [ (y1 if pack_up else y0) ]*S

    placed=[]; x_bounds={}; assign={}
    for (k,idx,rot,w,h) in sorted(items, key=lambda t:(-t[4], -t[3])):  # alto→bajo
        cand=[]
        for s in range(S):
            xl=x0+s*sw; xr=xl+sw
            if w<=sw+1e-9:
                if pack_up and (fill[s]-h>=y0-1e-9):   cand.append((fill[s], s, xl, xr))
                if (not pack_up) and (fill[s]+h<=y1+1e-9): cand.append((fill[s], s, xl, xr))
        if not cand:
            s = (max(range(S), key=lambda i: fill[i]) if pack_up
                 else min(range(S), key=lambda i: fill[i]))
            xl=x0+s*sw; xr=xl+sw
        else:
            # best-fit por menor “headroom”
            _,s,xl,xr = (max(cand) if pack_up else min(cand))
        if pack_up:
            py = max(y0, fill[s]-h); fill[s] = py  # bajar desde el techo
        else:
            py = min(fill[s], y1-h); fill[s] = py + h  # subir desde la base
        px = xl
        xmin_cell, xmax_cell = xl, max(xl, xr - w)
        x_bounds[k]=(xmin_cell, xmax_cell)
        base=placements[k]
        q=_pl_make_like(base, px, py)
        if isinstance(q,dict): q['rot']=rot
        else:
            try: setattr(q,'rot',rot)
            except Exception: pass
        assign[k]=s
        placed.append((k,q))

    placed.sort(key=lambda t:t[0])
    out=[q for _,q in placed]
    stripe_info={"x0":x0,"sw":sw,"S":S,"assign":assign,"pack_up":pack_up}
    return out, x_bounds, stripe_info


def compact_stripes(remnant, parts, placements, x_bounds, stripe_info):
    x0=stripe_info["x0"]; sw=stripe_info["sw"]; S=stripe_info["S"]; assign=stripe_info["assign"]
    occ=[False]*S
    for k in range(len(placements)): occ[assign[k]]=True
    # mapa de índice antiguo → nuevo índice compacto
    new_idx={}; j=0
    for s in range(S):
        if occ[s]: new_idx[s]=j; j+=1
    # corrimiento por franja
    shift_by={s:(s-new_idx.get(s,s))*sw for s in range(S)}
    pl=[copy.deepcopy(p) for p in placements]
    xb=dict(x_bounds)
    for k in range(len(pl)):
        s=assign[k]; dx=shift_by[s]
        idx,rot,x,y=_pl_read(pl[k])
        pl[k]=_pl_make_like(pl[k], x-dx, y)
        xmin,xmax=xb[k]; xb[k]=(xmin-dx, xmax-dx)
    # saneo rápido
    pl=_final_sanitize(remnant, parts, pl, x_bounds=xb, grid_mm=max(0.5,float(os.getenv("MN_GRID_MM","1"))))
    return pl, xb

def lift_up_in_stripes(remnant, parts, placements, x_bounds, grid_mm=1.0):
    pl=[copy.deepcopy(p) for p in placements]
    for k in range(len(pl)):
        idx,rot,x,y=_pl_read(pl[k])
        Prot=_rot_poly(parts[idx], rot)
        # vecinos
        neigh=[]
        for j in range(len(pl)):
            if j==k: continue
            ii, rr, xx, yy=_pl_read(pl[j])
            neigh.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
        # subir en pasos
        step=max(grid_mm,1.0); moved=False
        for _ in range(64):
            tx,ty=x,y+step
            # respeta x_bounds y contenedor
            xmin,xmax=x_bounds.get(k,(x,x))
            tx=min(max(tx, xmin), xmax)
            cand=_shift_poly(Prot, tx, ty)
            ok,ov=_inside_and_overlap(remnant, cand, neigh)
            if ok and not ov:
                x,y=tx,ty; moved=True
            else:
                break
        if moved:
            pl[k]=_pl_make_like(pl[k], x, y)
    return pl


def merge_stripes_left(remnant, parts, placements, grid_mm=1.0, passes=2):
    """Quita huecos entre franjas: empuja a la IZQUIERDA manteniendo y (o subiendo)."""
    try:
        import pyclipper  # noqa
    except Exception:
        return placements

    xs=[p[0] for p in remnant]; ys=[p[1] for p in remnant]
    X0,X1=min(xs),max(xs); Y0,Y1=min(ys),max(ys)

    def neigh_polys(k, pls):
        out=[]
        for j in range(len(pls)):
            if j==k: continue
            ii, rr, xx, yy = _pl_read(pls[j])
            out.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
        return out

    pl=[copy.deepcopy(p) for p in placements]
    order = sorted(range(len(pl)), key=lambda k: (_pl_read(pl[k])[2], -_pl_read(pl[k])[3]))  # x asc, y desc

    for _ in range(max(1,int(passes))):
        moved=False
        for k in order:
            idx, rot, x, y = _pl_read(pl[k])
            Prot = _rot_poly(parts[idx], rot)
            neigh = neigh_polys(k, pl)

            # clamp inicial (por seguridad)
            bx0,by0,bx1,by1 = _bbox(Prot)
            w=bx1-bx0; h=by1-by0
            x = min(max(x, X0-bx0), X1-w-bx0)
            y = min(max(y, Y0-by0), Y1-h-by0)

            # empuje a la izquierda con pequeños ajustes en y (no bajar)
            step = max(grid_mm, 1.0)
            max_steps = int(os.getenv("MN_MERGE_MAX_STEPS","120"))
            cnt = 0
            while True:
                improved=False
                # intentos en orden preferente: ←, ↑←, (↑ si desbloquea)
                for dx,dy in ((-step,0), (-step, +0.5*step), (0, +0.5*step)):
                    tx,ty = x+dx, y+dy
                    # no bajar
                    if ty < y - 1e-9: 
                        continue
                    # limites caja
                    tx = max(X0-bx0, min(tx, X1-w-bx0))
                    ty = max(Y0-by0, min(ty, Y1-h-by0))
                    cand = _shift_poly(Prot, tx, ty)
                    ok,ov = _inside_and_overlap(remnant, cand, neigh)
                    if ok and not ov:
                        # mejor si más a la izquierda o más arriba si x igual
                        better = (tx < x - 1e-9) or (abs(tx-x)<1e-9 and ty > y + 1e-9)
                        if better:
                            x,y = tx,ty
                            improved=True
                            break
                if not improved: break
                cnt += 1
                if cnt >= max_steps: break
            if abs(x-_pl_read(pl[k])[2])>1e-9 or abs(y-_pl_read(pl[k])[3])>1e-9:
                pl[k] = _pl_make_like(pl[k], x, y); moved=True
        if not moved: break
    return pl




def _time_up(t0):
    limit = float(os.getenv("MN_MAX_TIME_S","20"))
    return (time.time() - t0) > limit


def _enforce_valid(remnant, parts, pl, x_bounds=None, grid_mm=1.0):
    """
    Garantiza inside && !overlap. Aplica:
      1) saneo estricto por retroceso
      2) búsqueda global en rejilla
      3) lazo de seguridad (máx. 3 rondas)
      4) si todo falla y MN_SAN_ALLOW_DROP=1, descarta conflictivas.
    """
    rounds = 3
    allow_drop = (os.getenv("MN_SAN_ALLOW_DROP","1") == "1")

    cur = [copy.deepcopy(p) for p in pl]
    for _ in range(rounds):
        ok, _, _, bad = _all_valid(remnant, parts, cur)
        if ok:
            return cur

        # 1) retrocesos suaves sobre las "bad"
        cur1, _ = _final_sanitize_strict(
            remnant, parts, cur,
            anchor=os.getenv("MN_ANCHOR","TL"),
            grid_mm=max(0.5, grid_mm),
            max_tries=int(os.getenv("MN_SAN_MAX_TRIES","8")),
            allow_drop=False
        )
        ok1, _, _, _ = _all_valid(remnant, parts, cur1)
        if ok1:
            return cur1

        # 2) búsqueda global
        cur2 = _final_sanitize(remnant, parts, cur1, x_bounds=x_bounds, grid_mm=max(0.5, grid_mm))
        ok2, _, _, bad2 = _all_valid(remnant, parts, cur2)
        if ok2:
            return cur2

        # 3) si aún queda conflicto, continúa siguiente ronda con cur2
        cur = cur2

    # 4) última opción: descartar conflictivas si está permitido
    ok, _, _, bad = _all_valid(remnant, parts, cur)
    if (not ok) and allow_drop and bad:
        keep = [p for i,p in enumerate(cur) if i not in bad]
        return keep
    return cur


# --- pipeline ---
def refine_from_raster(remnant, parts, placements_init, grid_mm, 
                       step_init_mm=2.0, allowed_per_piece=None, micro_deg=0.0, tracer=None):
    """Pipeline compacto 'arriba-izquierda' con invariantes inside && !overlap."""
    allow_drop = _env_bool("MN_SAN_ALLOW_DROP", True)
    
    t0 = time.time()
    pl = [copy.deepcopy(p) for p in placements_init]
    stripe_info = None

    # 0) normalización rápida de etapas iniciales (no cambian topología)
    try: pl = compact_solution(remnant, parts, pl, grid_mm, micro_deg)
    except Exception: pass
    try: pl = horizontal_squeeze(remnant, parts, pl, grid_mm, micro_deg)
    except Exception: pass

    # 1) ráster (slide-to-contact) para quitar aire grueso
    rp = int(os.getenv("MN_RASTER_PASSES", "5"))
    if tracer: tracer.frame("slide_to_contact_in", _placements_to_polys(parts, pl), band=remnant)
    pl = slide_to_contact(remnant, parts, pl, grid_mm, tol_mm=0.05, passes=max(1, rp))
    if _time_up(t0):
        # arma info mínimo y retorna temprano
        ok, outA, ovA, _ = _all_valid(remnant, parts, pl)
        A_used = used_area_inside(remnant, parts, pl)
        A_rem  = _poly_area(remnant)
        info = {
            "band_poly": remnant,
            "x_bounds": locals().get("x_bounds"),
            "stripe_info": locals().get("stripe_info"),
            "outside_mm2": outA, "overlap_mm2": ovA,
            "area_used_mm2": A_used,
            "utilization_pct": (100.0 * A_used / (A_rem if A_rem>1e-9 else 1.0)),
            "time_s": (time.time() - t0), "early_stop": True,
        }
        return pl, info
    if tracer: tracer.frame("slide_to_contact_out", _placements_to_polys(parts, pl), band=remnant)

    # 2) franjas (DEVUELVE 3 valores)
    if tracer: tracer.frame("stripe_pack_in", _placements_to_polys(parts, pl), band=remnant)
    pl, x_bounds, stripe_info = stripe_pack_in_band(remnant, parts, pl, grid_mm=grid_mm, allowed_per_piece=allowed_per_piece)
    if _time_up(t0):
        # arma info mínimo y retorna temprano 
        ok, outA, ovA, _ = _all_valid(remnant, parts, pl)
        A_used = used_area_inside(remnant, parts, pl)
        A_rem  = _poly_area(remnant)
        info = {
            "band_poly": remnant,
            "x_bounds": locals().get("x_bounds"),
            "stripe_info": locals().get("stripe_info"), 
            "outside_mm2": outA, "overlap_mm2": ovA,
            "area_used_mm2": A_used,
            "utilization_pct": (100.0 * A_used / (A_rem if A_rem>1e-9 else 1.0)),
            "time_s": (time.time() - t0), "early_stop": True,
        }
        return pl, info
    if tracer: tracer.frame("stripe_pack_out", _placements_to_polys(parts, pl), band=remnant)

    # 3) conjunto global de rotaciones (acepta lista o dict)
    if allowed_per_piece:
        S = set()
        it = (allowed_per_piece.values()
              if isinstance(allowed_per_piece, dict)
              else allowed_per_piece)
        for v in it:
            try:
                for a in v: S.add(float(a) % 360.0)
            except Exception:
                pass
        global_rots = sorted(S) if S else [0.0, 180.0]
    else:
        global_rots = [0.0, 180.0]

    # 4) refino vectorial (pasa x_bounds y grid_mm)
    pl = vector_compact_dl(remnant, parts, pl, step_mm=max(0.5, grid_mm*0.5), passes=2, tol=0.02,
                           allowed_per_piece=allowed_per_piece, global_rots=global_rots, grid_mm=grid_mm, tracer=tracer, x_bounds=x_bounds)
    if _time_up(t0):
        # arma info mínimo y retorna temprano
        ok, outA, ovA, _ = _all_valid(remnant, parts, pl)
        A_used = used_area_inside(remnant, parts, pl)
        A_rem  = _poly_area(remnant)
        info = {
            "band_poly": remnant,
            "x_bounds": locals().get("x_bounds"),
            "stripe_info": locals().get("stripe_info"),
            "outside_mm2": outA, "overlap_mm2": ovA,
            "area_used_mm2": A_used,
            "utilization_pct": (100.0 * A_used / (A_rem if A_rem>1e-9 else 1.0)),
            "time_s": (time.time() - t0), "early_stop": True,
        }
        return pl, info
    if tracer: tracer.frame("vector_compact_out", _placements_to_polys(parts, pl), band=remnant)

    # 5) merge de franjas a la izquierda
    pl = merge_stripes_left(remnant, parts, pl, grid_mm=max(0.5, grid_mm), passes=2)
    if _time_up(t0):
        # arma info mínimo y retorna temprano
        ok, outA, ovA, _ = _all_valid(remnant, parts, pl)
        A_used = used_area_inside(remnant, parts, pl)
        A_rem  = _poly_area(remnant)
        info = {
            "band_poly": remnant,
            "x_bounds": locals().get("x_bounds"),
            "stripe_info": locals().get("stripe_info"),
            "outside_mm2": outA, "overlap_mm2": ovA,
            "area_used_mm2": A_used,
            "utilization_pct": (100.0 * A_used / (A_rem if A_rem>1e-9 else 1.0)),
            "time_s": (time.time() - t0), "early_stop": True,
        }
        return pl, info
    if tracer: tracer.frame("merge_left_out", _placements_to_polys(parts, pl), band=remnant)

    # 6) snap de aristas
    pl = snap_to_common_edges(remnant, parts, pl, ang_eps=float(os.getenv("MN_EDGE_ANG_EPS","0.5"))*math.pi/180.0,
                              snap_dist=float(os.getenv("MN_SNAP_DIST_MM","0.35")),
                              min_gain=float(os.getenv("MN_SNAP_MIN_OV_MM","0.5")),
                              passes=int(os.getenv("MN_SNAP_PASSES","2")),
                              tracer=tracer)
    if _time_up(t0):
        # arma info mínimo y retorna temprano
        ok, outA, ovA, _ = _all_valid(remnant, parts, pl)
        A_used = used_area_inside(remnant, parts, pl)
        A_rem  = _poly_area(remnant)
        info = {
            "band_poly": remnant,
            "x_bounds": locals().get("x_bounds"),
            "stripe_info": locals().get("stripe_info"),
            "outside_mm2": outA, "overlap_mm2": ovA,
            "area_used_mm2": A_used,
            "utilization_pct": (100.0 * A_used / (A_rem if A_rem>1e-9 else 1.0)),
            "time_s": (time.time() - t0), "early_stop": True,
        }
        return pl, info
    if tracer: tracer.frame("snap_out", _placements_to_polys(parts, pl), band=remnant)

    # 7) cinturón final (usa x_bounds) 
    pl = _enforce_valid(remnant, parts, pl, x_bounds=x_bounds, grid_mm=max(0.5, grid_mm))
    if tracer: tracer.frame("post_enforce", _placements_to_polys(parts, pl), band=remnant)
    # verificación final
    ok, outA, ovA, bad = _all_valid(remnant, parts, pl)
    if not ok and allow_drop:
        keep=[]
        for i,p in enumerate(pl):
            if i in bad: continue
            keep.append(p)
        pl=keep
        ok, outA, ovA, _ = _all_valid(remnant, parts, pl)

    # --- armar 'info' para el caller ---
    A_used = used_area_inside(remnant, parts, pl)
    A_rem  = _poly_area(remnant)
    info = {
        "band_poly": remnant,          # la banda usada en esta corrida
        "x_bounds":  locals().get("x_bounds"),   # límites por franja (si hubo)
        "stripe_info": locals().get("stripe_info"),
        "outside_mm2": outA,
        "overlap_mm2": ovA,
        "area_used_mm2": A_used,
        "utilization_pct": (100.0 * A_used / (A_rem if A_rem>1e-9 else 1.0)),
        "time_s": (time.time() - t0),
    }
    return pl, info


def _placements_to_polys(parts, pl):
    out=[]
    for p in pl:
        i,r,x,y = _pl_read(p)
        out.append(_shift_poly(_rot_poly(parts[i], r), x, y))
    return out

def used_area_inside(remnant, parts, placements, S=CLIP_S):
    R = [[int(round(x*S)), int(round(y*S))] for (x,y) in remnant]
    subjects=[]
    for p in placements:
        idx, rot, x, y = _pl_read(p)
        P = _shift_poly(_rot_poly(parts[idx], rot), x, y)
        subjects.append([[int(round(xx*S)), int(round(yy*S))] for (xx,yy) in P])
    cu = pc.Pyclipper(); cu.AddPaths(subjects, pc.PT_SUBJECT, True)
    U = cu.Execute(pc.CT_UNION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    ci = pc.Pyclipper(); ci.AddPaths(U, pc.PT_SUBJECT, True); ci.AddPath(R, pc.PT_CLIP, True)
    I = ci.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    a=0
    for d in I: a += abs(pc.Area(d))
    return a/(S*S)

def _poly_area(P):
    a = 0.0
    for i in range(len(P)):
        x1, y1 = P[i]
        x2, y2 = P[(i + 1) % len(P)]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5
    return a/(S*S)

def _poly_area(P):
    a = 0.0
    for i in range(len(P)):
        x1, y1 = P[i]
        x2, y2 = P[(i + 1) % len(P)]
        a += x1 * y2 - x2 * y1
    return abs(a) * 0.5

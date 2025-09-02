# nfp_refine.py (consolidado)
import os, time, math, copy
from typing import List, Tuple, Any
import pyclipper as pc
from placement_helpers import _pl_read, _pl_make_like, normalize_placements, normalize_placements_loose


# --- util bool env ---
def _env_bool(name: str, default: bool=False) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    return str(v).strip().lower() not in ("0","false","no","off","")

CLIP_S = int(os.getenv("MN_CLIP_SCALE", "10000"))  # antes usábamos 100000
MOVE_EPS = 1e-6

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

def _poly_area(P):
    """Área absoluta de un polígono en mm² (shoelace)."""
    s = 0.0
    n = len(P)
    if n < 3:
        return 0.0
    for i in range(n):
        x1, y1 = P[i]
        x2, y2 = P[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5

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
    descarta piezas (allow_drop) sin romper el resto.
    Blindajes clave:
      - Normaliza al entrar y ANTES de cada lectura.
      - Nunca itera sobre entries None (si se marcan para dropear).
    """
    if max_tries is None:
        max_tries = int(os.getenv("MN_SAN_MAX_TRIES", "80"))

    # normaliza la lista al entrar
    pl = normalize_placements_loose(placements)
    dropped = []

    # vector de retroceso según ancla
    g = {"TL":(-1.0,-1.0), "TR":(1.0,-1.0), "BL":(-1.0,1.0), "BR":(1.0,1.0)}
    gx, gy = g.get(anchor.upper(), (-1.0, -1.0))

    for _ in range(max_tries):
        # evita None “rezagados” de ciclos previos
        pl = [p for p in pl if p is not None]
        pl = normalize_placements_loose(pl)

        ok, outA, ovA, bad = _all_valid(remnant, parts, pl)
        if ok:
            return pl, dropped
        if not bad:
            break

        step = max(grid_mm, 0.5)
        moved = False

        for k in sorted(bad):
            # si índice quedó fuera de rango tras filtrados, salta
            if k < 0 or k >= len(pl):
                continue
            # si ya fue marcado None por un k anterior en este mismo ciclo, salta
            if pl[k] is None:
                continue

            # lectura robusta
            try:
                idx, rot, x, y = _pl_read(pl[k])
            except Exception:
                # rescata normalizando toda la lista y reintenta
                pl = normalize_placements_loose([p for p in pl if p is not None])
                if k >= len(pl) or pl[k] is None:
                    continue
                idx, rot, x, y = _pl_read(pl[k])

            Prot = _rot_poly(parts[idx], rot)

            # vecinos: ignorar None y el propio k
            neigh = []
            for j in range(len(pl)):
                if j == k or pl[j] is None:
                    continue
                ii, rr, xx, yy = _pl_read(pl[j])
                neigh.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))

            # probar pequeños retrocesos (no introduce solapes)
            found = False
            for t in range(1, 6):
                dx = -gx * step * (1.0 / t)
                dy = -gy * step * (1.0 / t)
                cand = _shift_poly(Prot, x + dx, y + dy)
                inside, overlap = _inside_and_overlap(remnant, cand, neigh)
                if inside and not overlap:
                    pl[k] = _pl_make_like(pl[k], x + dx, y + dy)
                    found = True
                    moved = True
                    break

            if not found and allow_drop:
                # marca para dropear sin romper los bucles
                dropped.append(pl[k])
                pl[k] = None
                moved = True

        # limpia None generados en esta pasada
        pl = [p for p in pl if p is not None]

        if not moved:
            break

    # verificación final y, si allow_drop, quita conflictivas residuales
    pl = [p for p in pl if p is not None]
    pl = normalize_placements_loose(pl)
    ok, outA, ovA, bad = _all_valid(remnant, parts, pl)
    if (not ok) and allow_drop and bad:
        keep = [p for i, p in enumerate(pl) if i not in bad and p is not None]
        pl = normalize_placements_loose(keep)

    return pl, dropped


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
    gm = max(0.5, float(grid_mm))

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
            if j == k or pls[j] is None:  # Skip self and None entries
                continue
            ii, rr, xx, yy = _pl_read(pls[j])
            out.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
        return out

    def better(bx,by, tx,ty):
        if anchor in ("TL","TR"):
            if ty > by + 1e-9: return True
            if abs(ty-by) < 1e-9:
                return (tx < bx - 1e-9) if anchor=="TL" else (tx > bx + 1e-9)
            return False
        else:
            if ty < by - 1e-9: return True
            if abs(ty-by) < 1e-9:
                return (tx < bx - 1e-9) if anchor=="BL" else (tx > bx + 1e-9)
            return False

    pl=[copy.deepcopy(p) for p in placements]
    order=sorted(range(len(pl)), key=lambda k:_pl_read(pl[k])[3], reverse=True)

    for _ in range(max(1,int(passes))):
        moved=False
        for k in order:
            if (time.time() - t1) > t_budget:
                return pl

            idx,rot0,x0,y0=_pl_read(pl[k]); best=None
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
                    if anchor=="TL":
                        moves=((0,+step),(-step,0),(-step,+step))
                    elif anchor=="TR":
                        moves=((0,+step),(+step,0),(+step,+step))
                    elif anchor=="BL":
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

                # puntuación según ancla
                if anchor in ("TL","TR"):
                    score = (-by, bx if anchor=="TL" else -bx)
                else:
                    score = (by, bx if anchor=="BL" else -bx)
                if (best is None) or (score<best[0]): 
                    best=(score,rot,bx,by)

            if best is not None:
                _, brot, bx, by = best
                Prot = _rot_poly(parts[idx], brot)
                cand = _shift_poly(Prot, bx, by)

                # REVALIDACIÓN GLOBAL (todas las piezas), clave para eliminar solapes residuales
                full_neigh = []
                for j in range(len(pl)):
                    if j == k: continue
                    ii, rr, xx, yy = _pl_read(pl[j])
                    full_neigh.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))
                ok_final, ov_final = _inside_and_overlap(remnant, cand, full_neigh)
                if tracer:
                    ii0, rr0, xx0, yy0 = _pl_read(pl[k])
                    P_cur = _shift_poly(_rot_poly(parts[ii0], rr0), xx0, yy0)
                    tracer.move("vector_compact", k, P_cur, cand, ok_final and not ov_final, 0.0, 0.0)

                if ok_final and not ov_final:
                    pl[k] = _pl_make_like(pl[k], bx, by)
                    if isinstance(pl[k], dict): pl[k]['rot']=brot
                    else:
                        try: setattr(pl[k],'rot',brot)
                        except Exception: pass
                    moved = True

        # cinturón de seguridad por pasada
        pl = _enforce_valid(remnant, parts, pl, grid_mm=gm)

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
    if not pl:
        return pl

    # precompute polígonos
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

            # vecinos cercanos por AABB
            pad = max(snap_dist * 2.0, 1.0)
            neigh_idx = []
            for j in range(len(pl)):
                if j == k: continue
                bQ = _bbox(all_polys[j])
                if not (bQ[0] > bP[2] + pad or bQ[2] < bP[0] - pad or
                        bQ[1] > bP[3] + pad or bQ[3] < bP[1] - pad):
                    neigh_idx.append(j)

            max_neigh = int(os.getenv("MN_SNAP_MAX_NEIGH","12"))
            neigh_idx = neigh_idx[:max_neigh]
            neigh = [all_polys[j] for j in neigh_idx]

            # candidatos con filtrados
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
                            sc = abs(dist)
                            if (best is None) or (sc < best[0]):
                                best = (sc, dx, dy)
                    if pairs > max_pairs: 
                        break

            if best is not None:
                _, dx, dy = best
                cand = [(px + dx, py + dy) for (px, py) in P]
                full_neigh = [all_polys[j] for j in range(len(pl)) if j != k]
                ok_final, ov_final = _inside_and_overlap(remnant, cand, full_neigh)
                if tracer:
                    tracer.move("snap", k, P, cand, ok_final and not ov_final, 0.0, 0.0)
                if ok_final and not ov_final:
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
    xs = [p[0] for p in remnant]; ys = [p[1] for p in remnant]
    x0, x1 = min(xs), max(xs); y0, y1 = min(ys), max(ys)
    W = x1 - x0

    S = int(float(os.getenv("MN_STRIPES", os.getenv("MN_BAND_MIN_COLS", "3"))))
    S = max(1, S)
    sw = W / float(S)
    pack_up = (os.getenv("MN_PACK_UP", "1") == "1")

    def _aabb_wh(P): b=_bbox(P); return (b[2]-b[0], b[3]-b[1])

    def _pick_rot_for_pack(idx):
        rots = _pack_rots_for_item(idx, allowed_per_piece)
        best=None
        for r in rots:
            Pr = _rot_poly(parts[idx], r); w,h=_aabb_wh(Pr); sc=(w,h)
            if (best is None) or (sc<best[0]): best=(sc,r,w,h,Pr)
        return best[1], best[2], best[3], best[4]

    placed_polys_by_s = [[] for _ in range(S)]
    fill = [ (y1 if pack_up else y0) ] * S

    items=[]
    for k, p in enumerate(placements):
        idx, _, _, _ = _pl_read(p)
        rot, w, h, Prot = _pick_rot_for_pack(idx)
        items.append((k, idx, rot, w, h, Prot))
    items.sort(key=lambda t: (-t[4], -t[3]))

    placed=[]; x_bounds={}; assign={}
    step = max(0.5, float(grid_mm))
    for (k, idx, rot, w, h, Prot) in items:
        cand=[]
        for s in range(S):
            xl = x0 + s*sw; xr = xl + sw
            if w <= sw + 1e-9:
                head = (fill[s] if pack_up else (y1 - fill[s]))
                cand.append((head, s, xl, xr))
        if not cand:
            s = max(range(S), key=lambda i: (fill[i] if pack_up else (y1 - fill[i])))
            xl = x0 + s*sw; xr = xl + sw
        else:
            head, s, xl, xr = (max(cand) if pack_up else min(cand))

        px = xl
        py0 = max(y0, fill[s] - h) if pack_up else min(fill[s], y1 - h)

        ok_place=False; tries=0
        max_tries = 1 + int(max(5.0, (y1 - y0) / step))
        cur_y = py0
        while tries < max_tries:
            bx0,by0,bx1,by1 = _bbox(Prot); wP=bx1-bx0; hP=by1-by0
            tx = min(max(px, x0 - bx0), x1 - wP - bx0)
            ty = min(max(cur_y, y0 - by0), y1 - hP - by0)
            candP = _shift_poly(Prot, tx, ty)
            neigh = placed_polys_by_s[s]
            inside, overlap = _inside_and_overlap(remnant, candP, neigh)
            if inside and not overlap:
                px, py = tx, ty; ok_place=True; break
            cur_y = (cur_y - step) if pack_up else (cur_y + step)
            tries += 1

        if not ok_place:
            bx0,by0,bx1,by1 = _bbox(Prot); wP=bx1-bx0; hP=by1-by0
            px = min(max(px, x0 - bx0), x1 - wP - bx0)
            py = min(max(py0, y0 - by0), y1 - hP - by0)
            candP = _shift_poly(Prot, px, py)

        if pack_up:  fill[s] = min(fill[s], py)
        else:        fill[s] = max(fill[s], py + h)

        xmin_cell, xmax_cell = x0 + s*sw, max(x0 + s*sw, x0 + s*sw + sw - w)
        x_bounds[k] = (xmin_cell, xmax_cell)

        base = placements[k]
        q = _pl_make_like(base, px, py)
        if isinstance(q, dict): q['rot'] = rot
        else:
            try: setattr(q,'rot',rot)
            except Exception: pass

        placed.append((k, q))
        assign[k] = s
        placed_polys_by_s[s].append(candP)

    placed.sort(key=lambda t:t[0])
    out = [q for _, q in placed]

    # saneo local
    out = _final_sanitize(remnant, parts, out, x_bounds=x_bounds, grid_mm=max(0.5, grid_mm))

    stripe_info = {"x0": x0, "sw": sw, "S": S, "assign": assign, "pack_up": pack_up}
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
    rounds = 3
    allow_drop = (os.getenv("MN_SAN_ALLOW_DROP","1") == "1")
    cur = normalize_placements_loose(pl)
    for _ in range(rounds):
        ok, _, _, bad = _all_valid(remnant, parts, cur)
        if ok:
            return cur

        cur = normalize_placements_loose(cur)  # ← blindaje
        cur1, _ = _final_sanitize_strict(remnant, parts, cur,
                                        anchor=os.getenv("MN_ANCHOR","TL"),
                                        grid_mm=max(0.5, grid_mm),
                                        max_tries=int(os.getenv("MN_SAN_MAX_TRIES","8")),
                                        allow_drop=False)

        ok1, _, _, _ = _all_valid(remnant, parts, cur1)
        if ok1:
            return cur1

        cur2 = _final_sanitize(remnant, parts, cur1, x_bounds=x_bounds, grid_mm=max(0.5, grid_mm))
        ok2, _, _, _ = _all_valid(remnant, parts, cur2)
        if ok2:
            return cur2
        cur = cur2

    ok, _, _, bad = _all_valid(remnant, parts, cur)
    if (not ok) and allow_drop and bad:
        keep = [p for i,p in enumerate(cur) if i not in bad]
        return keep
    return cur

# -----------------------------
# Overlap repair helpers
# -----------------------------
def _intersect_area(P, Q):
    """Área de intersección (mm²) entre dos polígonos."""
    try:
        import pyclipper as pc
    except Exception:
        return 0.0
    S = float(os.getenv("MN_CLIP_SCALE","20000"))
    c = pc.Pyclipper()
    c.AddPath([[int(round(x*S)), int(round(y*S))] for (x,y) in P], pc.PT_SUBJECT, True)
    c.AddPath([[int(round(x*S)), int(round(y*S))] for (x,y) in Q], pc.PT_CLIP,    True)
    r = c.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
    if not r: return 0.0
    a = 0.0
    for path in r:
        a += abs(pc.Area(path)) / (S*S)
    return a

def _clip_intersect_area(P, R):
    """Área de intersección P∩R donde R es un solo polígono (remanente)."""
    # reusamos _intersect_area; R llega como polígono; si tu remanente es multi-path, adáptalo aquí.
    return _intersect_area(P, R)

def _poly_area_safe(P):
    try:
        return _poly_area(P)
    except Exception:
        s=0.0
        for i in range(len(P)):
            x1,y1=P[i]; x2,y2=P[(i+1)%len(P)]
            s += x1*y2 - x2*y1
        return abs(s)*0.5

def _per_piece_overlap_stats(remnant, parts, placements):
    """
    Devuelve:
      stats: [{'ov':overlap_mm2,'out':outside_mm2,'score':..., 'k':idx_en_pl}, ...]
      polys: lista de polígonos actuales por k
    """
    # polígonos actuales
    polys=[]
    for k,p in enumerate(placements):
        if p is None:  # Skip None entries
            continue
        i,r,x,y = _pl_read(p)
        polys.append(_shift_poly(_rot_poly(parts[i], r), x, y))

    stats=[]
    for k,P in enumerate(polys):
        # área fuera del remanente
        aP   = _poly_area_safe(P)
        aPin = _clip_intersect_area(P, remnant)
        out  = max(0.0, aP - aPin)

        # área solapada con otros
        ov = 0.0
        for j,Q in enumerate(polys):
            if j==k: continue
            ov += _intersect_area(P, Q)

        # prioridad: primero solape, luego fuera
        score = ov + 1.25*out
        stats.append({'k':k, 'ov':ov, 'out':out, 'score':score})
    #  NO ordenar aquí. Mantener alineación con posiciones (k).
    # El ranking lo hará _violations_by_piece.
    return stats, polys


def _nudge_apart_once(remnant, parts, placements, k, grid_mm=1.0, x_bounds=None):
    """
    Pequeño “empujón” local (micro-desplazamientos) para apagar un solape
    sin tocar rotación. Devuelve (ok, new_pl_or_pl).
    """
    i,r,x,y = _pl_read(placements[k])
    Prot = _rot_poly(parts[i], r)
    P0   = _shift_poly(Prot, x, y)
    neigh=[]
    for j,p in enumerate(placements):
        if j == k or p is None:  # Skip self and None entries
            continue
        ii,rr,xx,yy = _pl_read(p)
        neigh.append(_shift_poly(_rot_poly(parts[ii], rr), xx, yy))

    ok0,ov0 = _inside_and_overlap(remnant, P0, neigh)
    if ok0 and not ov0: 
        return True, placements

    step = max(0.25, float(grid_mm)*0.5)
    # ordenado para acercar a esquina superior-izquierda (por defecto)
    dirs = [(0, step), (-step, 0), (-step, step),
            ( step, 0), (0,-step), ( step, step), (-step,-step)]
    tries = int(os.getenv("MN_NUDGE_TRIES", "80"))
    Xs=[p[0] for p in remnant]; Ys=[p[1] for p in remnant]
    X0,X1=min(Xs),max(Xs); Y0,Y1=min(Ys),max(Ys)

    def clamp(x,y):
        b=_bbox(Prot); w=b[2]-b[0]; h=b[3]-b[1]
        x=min(max(x, X0-b[0]), X1-w-b[0])
        y=min(max(y, Y0-b[1]), Y1-h-b[1])
        if x_bounds and (k in x_bounds):
            xmin,xmax=x_bounds[k]; x=min(max(x, xmin), xmax)
        return x,y

    bx,by=x,y
    for _ in range(tries):
        improved=False
        for dx,dy in dirs:
            tx,ty=clamp(bx+dx,by+dy)
            cand=_shift_poly(Prot, tx, ty)
            ok,ov=_inside_and_overlap(remnant, cand, neigh)
            if ok and not ov:
                q=_pl_make_like(placements[k], tx, ty)
                new = placements.copy(); new[k]=q
                return True, new
            # si mejora (menos solape), aceptar y seguir
            inter=0.0
            for Q in neigh: inter += _intersect_area(cand,Q)
            if inter < ov0 - 1e-3:
                bx,by=tx,ty; P0=cand; ov0=inter; improved=True; break
        if not improved: 
            break

    # quedó con algo de solape
    q=_pl_make_like(placements[k], bx, by)
    new=placements.copy(); new[k]=q
    return False, new


def used_area_inside(remnant, parts, pl):
    """
    Área (mm²) de la unión de todas las piezas, intersectada con el remanente.
    Usa Clipper: (⋃ piezas) ∩ R, y calcula el área de la unión resultante.
    """
    import pyclipper as pc
    S = _pc_scale()

    # Remanente a ints
    R = _to_pc_path(remnant, S)

    # Todas las piezas en su posición actual (mm → ints)
    polys_mm = _placements_to_polys(parts, pl)
    polys_pc = [_to_pc_path(P, S) for P in polys_mm]

    # Intersecta cada pieza con R y acumula paths
    inter_paths = []
    for Pi in polys_pc:
        c = pc.Pyclipper()
        c.AddPath(Pi, pc.PT_SUBJECT, True)
        c.AddPath(R,  pc.PT_CLIP,    True)
        Ii = c.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
        if Ii:
            inter_paths.extend(Ii)

    if not inter_paths:
        return 0.0

    # Unión de todos los pedazos dentro de R
    cu = pc.Pyclipper()
    cu.AddPaths(inter_paths, pc.PT_SUBJECT, True)
    U = cu.Execute(pc.CT_UNION, pc.PFT_NONZERO, pc.PFT_NONZERO)

    return _paths_area_mm2(U, S)


# --- pipeline ---
def refine_from_raster(remnant, parts, placements_init, grid_mm,
                       step_init_mm=2.0, allowed_per_piece=None, micro_deg=0.0, tracer=None,
                       repair_remnant=None, repair_band=None):


    """Pipeline compacto 'arriba-izquierda' con invariantes inside && !overlap."""
    allow_drop = _env_bool("MN_SAN_ALLOW_DROP", True)
    
    t0 = time.time()
    pl = normalize_placements(placements_init)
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
    pl = snap_to_common_edges(remnant, parts, pl,
                              ang_eps=float(os.getenv("MN_EDGE_ANG_EPS","0.5"))*math.pi/180.0,
                              snap_dist=float(os.getenv("MN_SNAP_DIST_MM","0.35")),
                              min_gain=float(os.getenv("MN_SNAP_MIN_OV_MM","0.5")),
                              passes=int(os.getenv("MN_SNAP_PASSES","2")),
                              tracer=tracer)
    if tracer: tracer.frame("snap_out", _placements_to_polys(parts, pl), band=remnant)

    # 7) cinturón final (usa x_bounds)
    pl = _enforce_valid(remnant, parts, pl, x_bounds=x_bounds, grid_mm=max(0.5, grid_mm))
    if tracer: tracer.frame("post_enforce", _placements_to_polys(parts, pl), band=remnant)

    # 8) reparación final de solapes/"fuera"
    pl = _repair_overlaps_pipeline(repair_remnant or remnant, parts, pl,
                                grid_mm=max(0.5, grid_mm),
                                x_bounds=None,
                                allowed_per_piece=allowed_per_piece,
                                max_passes=int(os.getenv("MN_REPAIR_PASSES","3")),
                                tracer=tracer,
                                band_poly=repair_band)

    # blindaje antes del strict:
    pl = normalize_placements_loose(pl)

    # --- strict final: respetar flag de drop y NO perder piezas en tries intermedios ---
    if tracer:
        tracer.frame("repair_before_strict", _placements_to_polys(parts, pl), band=remnant)

    allow_drop = (os.getenv("MN_SAN_ALLOW_DROP","1") == "1")
    pl_before  = list(pl)  # por si el strict intentara dropear en tries intermedios

    pl_norm = normalize_placements_loose(pl)  # blindaje
    pl_after, dropped = _final_sanitize_strict(
        remnant, parts, pl_norm,
        anchor=os.getenv("MN_ANCHOR","TL"),
        grid_mm=max(0.5, grid_mm),
        max_tries=int(os.getenv("MN_SAN_MAX_TRIES","8")),
        allow_drop=allow_drop
    )

    # si NO se permite drop y el strict volvió con menos piezas, revertimos
    if (not allow_drop) and (len(pl_after) < len(pl_before)):
        pl = pl_before
    else:
        pl = pl_after

    if tracer:
        tracer.frame("repair_final", _placements_to_polys(parts, pl), band=remnant)
    if allow_drop:
        print(f"[strict] allow_drop=1  after={len(pl)}")
    else:
        print(f"[strict] allow_drop=0  kept={len(pl)}")


    # KPI / salida
    ok, outA, ovA, _ = _all_valid(remnant, parts, pl)
    A_used = used_area_inside(remnant, parts, pl)
    A_rem  = _poly_area(remnant)
    info = {
        "band_poly": remnant,
        "x_bounds": x_bounds,
        "outside_mm2": outA, "overlap_mm2": ovA,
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

# --- Violaciones por pieza: fuera de remanente y solape con vecinos ----
def _pc_scale():
    return float(os.getenv("MN_CLIP_SCALE", "20000"))

def _to_pc_path(poly, S):
    # poly: [(x,y), ...] en mm -> [(X,Y),...] ints
    return [(int(round(x*S)), int(round(y*S))) for (x,y) in poly]

def _paths_area_mm2(paths, S):
    # áreas positivas en mm² (suma de caminos)
    if not paths: 
        return 0.0
    invS2 = 1.0/(S*S)
    a = 0.0
    for P in paths:
        # área signed de un path (int coords); Clipper usa orientación
        s = 0
        n = len(P)
        if n < 3: 
            continue
        for i in range(n):
            x1,y1 = P[i]
            x2,y2 = P[(i+1)%n]
            s += x1*y2 - x2*y1
        a += abs(s)*0.5
    return a*invS2

def _violations_by_piece(remnant, parts, pl, tol_mm2=None):
    """
    Devuelve lista de tuplas por **posición** de placement:
      (pos, idx, outside_mm2, overlap_mm2, score)
    donde:
      - pos: índice en la lista 'pl'
      - idx: id de pieza (geom) leído del placement
    """
    tol = float(os.getenv("MN_OVERLAP_TOL_MM2", "0.5")) if tol_mm2 is None else float(tol_mm2)

    stats, _polys = _per_piece_overlap_stats(remnant, parts, pl)
    out = []
    for pos, p in enumerate(pl):
        i, r, x, y = _pl_read(p)          # id de pieza en este placement
        s = stats[pos]                    # <-- alineado por POSICIÓN
        outA = float(s["out"])
        ovA  = float(s["ov"])
        sc   = outA + ovA
        if sc > tol:
            out.append( (pos, i, outA, ovA, sc) )

    # peor primero
    out.sort(key=lambda t: t[4], reverse=True)
    return out




def _piece_poly_at(parts, pl, k):
    # polígono en mm de la pieza k en su placement actual
    return _placements_to_polys(parts, [pl[k]])[0]

def _fits_without_conflict(remnant, parts, pl, k, x_mm, y_mm, tol_mm=0.05):
    """Coloca temporalmente k en (x,y) y verifica:
       - todo el polígono dentro de remanente
       - sin solapar a vecinos.
    """
    sample = pl[k]
    tmp = _pl_make_like(sample, x_mm, y_mm)
    P = _placements_to_polys(parts, [tmp])[0]
    neigh = _placements_to_polys(parts, [q for i,q in enumerate(pl) if i != k])
    inside, overlap = _inside_and_overlap(remnant, P, neigh)
    # inside True => todo dentro; overlap mm> tol_area?
    tol_area = max(tol_mm*tol_mm, 1e-6)
    return inside and (overlap <= tol_area)


def _reinsert_greedy(remnant, parts, pl, k,
                     grid_mm=1.0, x_bounds=None,
                     allowed_per_piece=None, tracer=None, band_poly=None):
    """
    Reinsertar la pieza k explorando rejilla y rotaciones.
    Preferencias:
      - Arriba/izquierda (columnar).
      - Penalizar derrame a la derecha de la BANDA (suave).
      - Permitir salir de la banda si hace falta.
    """
    import os, numpy as np, pyclipper as pc
    S = _pc_scale()

    # base sin la víctima
    base = [pl[i] for i in range(len(pl)) if i != k]
    polys_base = _placements_to_polys(parts, base)
    union_base = None
    if polys_base:
        cu = pc.Pyclipper()
        cu.AddPaths([_to_pc_path(P, S) for P in polys_base], pc.PT_SUBJECT, True)
        union_base = cu.Execute(pc.CT_UNION, pc.PFT_NONZERO, pc.PFT_NONZERO)

    idx, rot0, x0, y0 = _pl_read(pl[k])

    # rotaciones candidatas
    rots = _rot_candidates(idx, allowed_per_piece)
    if not rots:
        rots = [rot0]

    # bbox del REMANENTE
    xs = [p[0] for p in remnant]; ys = [p[1] for p in remnant]
    X0, X1 = min(xs), max(xs); Y0, Y1 = min(ys), max(ys)

    # límite derecho de la banda (para penalizar spill), si existe
    band_xmax = None
    if band_poly:
        bx = [p[0] for p in band_poly]
        band_xmax = max(bx)

    # paso de rejilla
    step = max(float(os.getenv("MN_REPAIR_GRID_MM", str(grid_mm))), 0.25)
    xsam = np.arange(X0, X1 + 1e-9, step)
    ysam = np.arange(Y1, Y0 - 1e-9, -step)   # ← recorre de ARRIBA hacia ABAJO

    # pesos del score
    W_LEFT = 2.0            # empuja a la izquierda
    W_UP   = 1.0            # empuja hacia arriba
    W_SPILL= 5.0            # penaliza salir de la banda (suave)
    W_MOVE = 0.05           # no moverse demasiado si hay empates

    best = None  # (score, (x,y,rot))

    for rot in rots:
        Pgeom = _rot_poly(parts[idx], rot)
        Ppc_geom = _to_pc_path(Pgeom, S)
        aP = _paths_area_mm2([Ppc_geom], S)

        # ancho de la pieza para estimar spill
        ax = [p[0] for p in Pgeom]; wP = (max(ax) - min(ax)) if ax else 0.0

        for x in xsam:
            for y in ysam:
                Ppc = [[int(round(px*S + x*S)), int(round(py*S + y*S))] for (px,py) in Pgeom]

                # 1) contención en remanente
                cI = pc.Pyclipper()
                cI.AddPath(Ppc, pc.PT_SUBJECT, True)
                cI.AddPath(_to_pc_path(remnant, S), pc.PT_CLIP, True)
                I = cI.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
                if not I: 
                    continue
                aI = _paths_area_mm2(I, S)
                if aI < 0.995 * aP:   # más estricto para evitar “esquinas” fuera
                    continue

                # 2) sin solape con el resto
                if union_base:
                    cO = pc.Pyclipper()
                    cO.AddPaths(union_base, pc.PT_SUBJECT, True)
                    cO.AddPath(Ppc, pc.PT_CLIP, True)
                    O = cO.Execute(pc.CT_INTERSECTION, pc.PFT_NONZERO, pc.PFT_NONZERO)
                    if O and _paths_area_mm2(O, S) > float(os.getenv("MN_OVERLAP_TOL_MM2","0.05")):
                        continue

                # 3) score: izquierda + arriba + poco derrame + poco movimiento
                spill = 0.0
                if band_xmax is not None:
                    spill = max(0.0, (x + wP) - band_xmax)  # cuánto “se sale” a la derecha

                # preferir x pequeño y y grande (arriba)
                score = (W_LEFT * (x - X0)) \
                        + (W_UP   * (Y1 - y)) \
                        + (W_SPILL * spill) \
                        + (W_MOVE * ((x - x0)**2 + (y - y0)**2) ** 0.5)

                if (best is None) or (score < best[0]):
                    best = (score, (x, y, rot))

    if best is None:
        if tracer:
            tracer.frame(f"repair_after_{k}_fail",
                         _placements_to_polys(parts, pl), band=None)
        return False, pl

    _, (x, y, rot) = best
    newk = _pl_make_like(pl[k], x, y)
    try:
        if isinstance(newk, dict):
            newk["rot_deg"] = float(rot)
        else:
            setattr(newk, "rot_deg", float(rot))
    except Exception:
        pass

    out = base[:k] + [newk] + base[k:]

    if tracer:
        tracer.frame(f"repair_after_{k}_ok",
                     _placements_to_polys(parts, out), band=None)
    return True, out

def _repair_overlaps_pipeline(remnant, parts, pl, grid_mm=1.0, x_bounds=None,
                              allowed_per_piece=None, max_passes=3, tracer=None,
                              band_poly=None):
    """
    Itera pases de reparación. En cada pase:
      1) Calcula violaciones por **posición** de placement (outside + overlap).
      2) Intenta reinsertar, en orden, al primer placement culpable que logre recolocarse.
      3) Recalcula violaciones en el siguiente pase.
    Se permite salir de la banda (x_bounds se ignora en repair) pero se puede penalizar
    con band_poly dentro de _reinsert_greedy.
    """
    import os

    tol = float(os.getenv("MN_OVERLAP_TOL_MM2", "0.5"))
    passes = int(max_passes)
    cur = list(pl)

    for it in range(1, passes + 1):
        # Violaciones alineadas por POSICIÓN en 'cur'
        viols = _violations_by_piece(remnant, parts, cur, tol_mm2=tol)
        if not viols:
            break

        if tracer:
            tracer.frame(f"repair_iter_{it}_start",
                         _placements_to_polys(parts, cur), band=None)

        # Log de los 5 peores
        print("[repair] iter", it, "TOP:",
              [(pos, {"idx": idx,
                      "out": round(outA, 2),
                      "ov":  round(ovA, 2),
                      "score": round(sc, 2)})
               for (pos, idx, outA, ovA, sc) in viols[:5]])

        placed_this_iter = False

        # Probar en orden hasta que alguno se reubique
        for (pos, idx, outA, ovA, sc) in viols:
            if tracer:
                tracer.frame(f"repair_iter_{it}_pick_{pos}",
                             _placements_to_polys(parts, cur), band=None)

            ok, newcur = _reinsert_greedy(remnant, parts, cur, pos,
                                          grid_mm=grid_mm, x_bounds=None,
                                          allowed_per_piece=allowed_per_piece,
                                          tracer=tracer, band_poly=band_poly)
            if ok:
                if tracer:
                    tracer.frame(f"repair_iter_{it}_ok_{pos}",
                                 _placements_to_polys(parts, newcur), band=None)
                cur = newcur
                placed_this_iter = True
                break
            else:
                if tracer:
                    tracer.frame(f"repair_iter_{it}_fail_{pos}",
                                 _placements_to_polys(parts, cur), band=None)

        if not placed_this_iter:
            # No hubo forma de recolocar a nadie en este pase → detener
            break

        # Se recolocó al menos uno: volver a calcular violaciones en el próximo pase
        continue

    return cur

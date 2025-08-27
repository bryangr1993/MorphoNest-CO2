import sys, json, os
import xml.etree.ElementTree as ET
from typing import List, Tuple, Dict, Any

def signed_area(poly: List[Tuple[float,float]]) -> float:
    a = 0.0
    n = len(poly)
    for i in range(n):
        x1,y1 = poly[i]
        x2,y2 = poly[(i+1)%n]
        a += x1*y2 - x2*y1
    return 0.5*a

def ensure_ccw(poly: List[Tuple[float,float]]) -> List[Tuple[float,float]]:
    return poly if signed_area(poly) > 0 else list(reversed(poly))

def polygon_from_segments(seg_elems, flip_y: bool) -> List[Tuple[float,float]]:
    pts = []
    first = True
    for s in seg_elems:
        x0 = float(s.attrib['x0']); y0 = float(s.attrib['y0'])
        x1 = float(s.attrib['x1']); y1 = float(s.attrib['y1'])
        if flip_y:
            y0 = -y0; y1 = -y1
        if first:
            pts.append((x0,y0))
            first = False
        pts.append((x1,y1))
    if pts and pts[0] == pts[-1]:
        pts = pts[:-1]
    return ensure_ccw(pts)

def parse_esicup_xml(xml_path: str, flip_y_if_up_left: bool=True) -> Dict[str, Any]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    ns = {'ns': root.tag[1:].split('}')[0]} if root.tag.startswith('{') else {'ns': ''}

    coords_origin = root.findtext('ns:coordinatesOrigin', namespaces=ns)
    flip_y = (coords_origin == 'up-left') and flip_y_if_up_left

    # Polígonos por id
    polygons: Dict[str, List[Tuple[float,float]]] = {}
    for pe in root.findall('ns:polygons/ns:polygon', namespaces=ns):
        pid = pe.attrib['id']
        lines = pe.find('ns:lines', namespaces=ns)
        segs = [] if lines is None else list(lines.findall('ns:segment', namespaces=ns))
        polygons[pid] = polygon_from_segments(segs, flip_y=flip_y)

    # Tablero (board)
    comp_board = root.find('ns:problem/ns:boards/ns:piece/ns:component', namespaces=ns)
    if comp_board is None:
        raise RuntimeError("Board component not found in XML")
    board_pid = comp_board.attrib['idPolygon']
    board_poly = polygons[board_pid]

    # Piezas y rotaciones
    pieces_out = []
    for p in root.findall('ns:problem/ns:lot/ns:piece', namespaces=ns):
        comp = p.find('ns:component', namespaces=ns)
        pid = comp.attrib['idPolygon']
        qty = int(p.attrib.get('quantity','1'))
        ori = p.find('ns:orientation', namespaces=ns)
        angles = []
        if ori is not None:
            for e in ori.findall('ns:enumeration', namespaces=ns):
                ang = float(e.attrib.get('angle','0')) % 360.0
                angles.append(ang)
            angles = sorted(set([round(a,5) for a in angles]))
        else:
            angles = [0.0]
        pieces_out.append({
            'id': p.attrib.get('id', pid),
            'outer': polygons[pid],
            'holes': [],
            'qty': qty,
            'allowed_deg': angles
        })

    return {
        'remnant': board_poly,
        'parts': pieces_out,
        'meta': {
            'source': os.path.basename(xml_path),
            'coordinatesOrigin': coords_origin
        }
    }

def shift_to_origin_mn2(data: Dict[str, Any]) -> Dict[str, Any]:
    xs = [x for (x,_) in data['remnant']]
    ys = [y for (_,y) in data['remnant']]
    for p in data['parts']:
        xs += [x for (x,_) in p['outer']]
        ys += [y for (_,y) in p['outer']]
    minx = min(xs); miny = min(ys)
    def shift(poly):
        return [(x-minx, y-miny) for (x,y) in poly]
    out = dict(data)
    out['remnant'] = shift(data['remnant'])
    out['parts'] = [dict(p, outer=shift(p['outer'])) for p in data['parts']]
    return out

def save_json(data: Dict[str,Any], out_path: str):
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

def save_preview_svg_mn2(data, out_path: str):
    rem = data['remnant']
    parts = data['parts']

    def bbox(poly):
        xs = [x for x,_ in poly]; ys = [y for _,y in poly]
        return (min(xs), min(ys), max(xs), max(ys))

    rx0,ry0,rx1,ry1 = bbox(rem)
    rw = (rx1 - rx0); rh = (ry1 - ry0)
    margin = 10.0
    extra_w = max(200.0, rw)
    extra_h = max(200.0, rh)
    width  = rw + extra_w + 3*margin
    height = max(rh, extra_h) + 2*margin

    # auto-escala para que quepa aprox en 1200x800 px
    target_w, target_h = 1200.0, 800.0
    scale = min(target_w / max(width, 1.0), target_h / max(height, 1.0))

    def poly_to_path(poly, dx=0.0, dy=0.0):
        d = []
        for i,(x,y) in enumerate(poly):
            X = (x - rx0 + dx + margin) * scale
            Y = (y - ry0 + dy + margin) * scale
            d.append(("M" if i==0 else "L") + f"{X:.2f},{Y:.2f}")
        d.append("Z")
        return " ".join(d)

    svg_elems = [f'<path d="{poly_to_path(rem)}" fill="none" stroke="red" stroke-width="1"/>']

    dx = rw + margin
    dy = 0.0
    row_h = 0.0
    wrap_w = rw + extra_w

    for p in parts:
        poly = p['outer']
        px0,py0,px1,py1 = bbox(poly)
        w = (px1 - px0); h = (py1 - py0)
        svg_elems.append(f'<path d="{poly_to_path(poly, dx, dy)}" fill="none" stroke="black" stroke-width="0.8"/>')
        dx += w + 8.0
        row_h = max(row_h, h)
        if dx > wrap_w:
            dx = rw + margin
            dy += row_h + 8.0
            row_h = 0.0

    W = max(width*scale, 1.0); H = max(height*scale, 1.0)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" viewBox="0 0 {W:.0f} {H:.0f}">' + "".join(svg_elems) + "</svg>"
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(svg)

    rem = data['remnant']
    parts = data['parts']

    def bbox(poly):
        xs = [x for x,_ in poly]; ys = [y for _,y in poly]
        return (min(xs), min(ys), max(xs), max(ys))

    rx0,ry0,rx1,ry1 = bbox(rem)
    rw = (rx1 - rx0); rh = (ry1 - ry0)
    margin = 10.0
    extra_w = max(200.0, rw)
    extra_h = max(200.0, rh)
    width  = rw + extra_w + 3*margin
    height = max(rh, extra_h) + 2*margin

    def poly_to_path(poly, dx=0.0, dy=0.0):
        d = []
        for i,(x,y) in enumerate(poly):
            X = (x - rx0 + dx + margin) * scale
            Y = (y - ry0 + dy + margin) * scale
            d.append(("M" if i==0 else "L") + f"{X:.2f},{Y:.2f}")
        d.append("Z")
        return " ".join(d)

    svg_elems = []
    svg_elems.append(f'<path d="{poly_to_path(rem)}" fill="none" stroke="red" stroke-width="1"/>')

    dx = rw + margin
    dy = 0.0
    row_h = 0.0
    wrap_w = rw + extra_w

    for p in parts:
        poly = p['outer']
        px0,py0,px1,py1 = bbox(poly)
        w = (px1 - px0); h = (py1 - py0)
        svg_elems.append(f'<path d="{poly_to_path(poly, dx, dy)}" fill="none" stroke="black" stroke-width="0.8"/>')
        dx += w + 8.0
        row_h = max(row_h, h)
        if dx > wrap_w:
            dx = rw + margin
            dy += row_h + 8.0
            row_h = 0.0

    W = (width) * scale
    H = (height) * scale
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W:.0f}" height="{H:.0f}" viewBox="0 0 {W:.0f} {H:.0f}">' + "".join(svg_elems) + "</svg>"
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(svg)

def main():
    if len(sys.argv) < 2:
        print("Uso: python src/esicup_convert.py data/esicup/<nombre>.xml [salida_json]")
        sys.exit(1)
    xml_path = sys.argv[1]
    base = os.path.splitext(os.path.basename(xml_path))[0]
    out_json = sys.argv[2] if len(sys.argv) >= 3 else os.path.join(os.path.dirname(xml_path), f"{base}.mn2.json")
    out_svg  = os.path.join(os.path.dirname(out_json), f"{base}_preview.svg")

    mn2 = parse_esicup_xml(xml_path)
    mn2 = shift_to_origin_mn2(mn2)
    save_json(mn2, out_json)
    save_preview_svg_mn2(mn2, out_svg)

    total_qty = sum(p.get('qty',1) for p in mn2['parts'])
    uniq_angles = sorted(sorted(set(a for p in mn2['parts'] for a in p.get('allowed_deg',[]))))
    print("Conversión ESICUP → MorphoNest OK")
    print(f"- Archivo fuente: {os.path.basename(xml_path)}")
    print(f"- Piezas únicas: {len(mn2['parts'])}  | Total cantidades declaradas: {total_qty}")
    print(f"- Rotaciones permitidas (unión): {uniq_angles}")
    print(f"- Salidas: {out_json}  y  {out_svg}")

if __name__ == "__main__":
    main()

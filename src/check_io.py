# check_io.py — prueba rápida del lector SVG
import sys
from io_geom import load_svg

def main():
    if len(sys.argv) < 2:
        print("Uso: python src/check_io.py data/real/demo.svg")
        return
    svg_path = sys.argv[1]
    rem, parts = load_svg(svg_path)
    print("=== IO/Normalización (SVG) ===")
    print(f"Archivo: {svg_path}")
    print(f"Retazo: {len(rem)} puntos")
    print(f"Piezas: {len(parts)}")
    for i,p in enumerate(parts[:5]):
        print(f"  - Pieza {i}: {len(p)} puntos")
    print("OK")

if __name__ == "__main__":
    main()

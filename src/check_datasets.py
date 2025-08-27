# check_datasets.py — prueba rápida de load_instance()
import sys, os
import numpy as np
from datasets import load_instance

def area(poly):
    x = np.array([p[0] for p in poly], dtype=float)
    y = np.array([p[1] for p in poly], dtype=float)
    return 0.5*abs(np.dot(x, np.roll(y,-1)) - np.dot(y, np.roll(x,-1)))

def main():
    if len(sys.argv) < 2:
        print("Uso: python src/check_datasets.py <ruta a .svg | .mn2.json | carpeta>")
        print("Ejemplo 1: python src/check_datasets.py data/real/demo.svg")
        print("Ejemplo 2: python src/check_datasets.py data/real/demo.mn2.json")
        return
    path = sys.argv[1]
    rem, parts = load_instance(path)
    print("=== datasets.load_instance ===")
    print("Path:", path)
    print("Retazo: %d puntos | área=%.2f mm^2" % (len(rem), area(rem)))
    print("Piezas:", len(parts))
    if parts:
        print("  - Primera pieza: %d puntos | área=%.2f mm^2" % (len(parts[0]), area(parts[0])))
    print("OK")

if __name__ == "__main__":
    main()

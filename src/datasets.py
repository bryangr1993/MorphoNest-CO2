# datasets.py — cargador unificado de instancias (SVG o MN2 JSON)
from __future__ import annotations
from typing import List, Tuple
import os, json
import numpy as np
from io_geom import load_svg

Polygon = list[tuple[float, float]]

def load_mn2_json(path:str) -> tuple[Polygon, list[Polygon]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rem = data["remnant"]
    parts = []
    for obj in data["parts"]:
        outer = obj["outer"]
        # Si hay agujeros, los agregamos después de outer con un separador lógico:
        # En este paso no los necesitamos como polígonos separados; el NFP los respetará más adelante.
        # Por ahora, devolvemos solo contornos externos (simple) y dejamos holes para el refino.
        parts.append(outer)
    # normalización a listas de tuplas float
    rem = [(float(x), float(y)) for x,y in rem]
    parts = [[(float(x), float(y)) for x,y in poly] for poly in parts]
    return rem, parts

def load_instance(path:str) -> tuple[Polygon, list[Polygon]]:
    """
    Retorna: (retazo, [piezas]) como listas de (x,y).
    Acepta:
      - .svg  -> usa load_svg()
      - .mn2.json -> usa load_mn2_json()
      - carpeta -> intenta encontrar .mn2.json o .svg adentro
    """
    if os.path.isdir(path):
        # prioridad a mn2.json
        cands = []
        for root, _, files in os.walk(path):
            for fn in files:
                if fn.lower().endswith(".mn2.json"):
                    cands.append(os.path.join(root, fn))
        if not cands:
            for root, _, files in os.walk(path):
                for fn in files:
                    if fn.lower().endswith(".svg"):
                        cands.append(os.path.join(root, fn))
        if not cands:
            raise FileNotFoundError("No se encontró *.mn2.json ni *.svg dentro de la carpeta.")
        path = sorted(cands)[0]

    low = path.lower()
    if low.endswith(".svg"):
        return load_svg(path)
    if low.endswith(".mn2.json"):
        return load_mn2_json(path)
    raise ValueError("Formato no soportado. Usa .svg o .mn2.json (o una carpeta que contenga alguno).")

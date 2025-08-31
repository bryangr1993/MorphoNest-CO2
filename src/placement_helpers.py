# src/placement_helpers.py
from typing import Any, Tuple
import dataclasses, copy

def _pl_read(p):
    """
    Lee un placement heterogéneo y retorna (idx:int, rot_deg:float, x_mm:float, y_mm:float).
    Ignora atributos/campos que sean callables (métodos) para evitar capturar, p. ej., builtins.id.
    """
    def pick(obj, keys):
        # Prioridad: claves de dict no-callables -> atributos no-callables
        if isinstance(obj, dict):
            for k in keys:
                if k in obj and not callable(obj[k]):
                    return obj[k]
        for k in keys:
            if hasattr(obj, k):
                v = getattr(obj, k)
                if not callable(v):
                    return v
        return None

    # Preferimos 'idx' o 'k'; 'id' solo si es valor numérico, no callable.
    idx = pick(p, ("idx", "k", "id"))
    rot = pick(p, ("rot_deg", "rot", "theta"))
    x   = pick(p, ("x_mm", "x", "cx", "tx"))
    y   = pick(p, ("y_mm", "y", "cy", "ty"))

    # Defaults seguros
    if rot is None: rot = 0.0
    if x   is None: x   = 0.0
    if y   is None: y   = 0.0

    # Cast robusto con mensajes claros
    try:
        idx = int(idx)
    except Exception:
        raise TypeError(f"_pl_read: idx inválido (tipo={type(idx).__name__}, valor={idx!r})")

    try:
        rot = float(rot)
        x   = float(x)
        y   = float(y)
    except Exception as e:
        raise TypeError(f"_pl_read: campos numéricos inválidos rot/x/y en {p!r}: {e}")

    return idx, rot, x, y
def _pl_make_like(sample, x_mm, y_mm):
    """
    Clona/actualiza un placement conservando tipo/campos,
    pero **garantizando** que 'idx' sea numérico y esté presente.
    También mantiene 'id' si existía.
    """
    # Leemos un idx válido del sample (lanza si no hay manera)
    idx, rot, _, _ = _pl_read(sample)

    # Caso dict: copiamos y normalizamos llaves de posición
    if isinstance(sample, dict):
        out = dict(sample)

        # actualizar posición
        if "x_mm" in out or "y_mm" in out:
            out["x_mm"], out["y_mm"] = float(x_mm), float(y_mm)
        elif "x" in out or "y" in out:
            out["x"], out["y"] = float(x_mm), float(y_mm)
        else:
            out["x_mm"], out["y_mm"] = float(x_mm), float(y_mm)

        # **garantizar idx numérico**
        out["idx"] = int(idx)

        # si 'id' existe, mantenerlo; si no existe, no lo forzamos para no romper otros flujos
        # (si quieres duplicarlo, descomenta la siguiente línea)
        # out.setdefault("id", int(idx))

        return out

    # Caso objeto con atributos (incluye dataclass con __dict__)
    if hasattr(sample, "__dict__"):
        out = sample

        # actualizar posición
        if hasattr(out, "x_mm") or hasattr(out, "y_mm"):
            setattr(out, "x_mm", float(x_mm)); setattr(out, "y_mm", float(y_mm))
        elif hasattr(out, "x") or hasattr(out, "y"):
            setattr(out, "x", float(x_mm)); setattr(out, "y", float(y_mm))
        else:
            # si no tiene atributos, los creamos como x_mm/y_mm
            setattr(out, "x_mm", float(x_mm)); setattr(out, "y_mm", float(y_mm))

        # **garantizar idx numérico**
        try:
            setattr(out, "idx", int(idx))
        except Exception:
            pass

        # si tiene 'id' y NO es callable, lo actualizamos para mantener coherencia
        if hasattr(out, "id"):
            v = getattr(out, "id")
            if not callable(v):
                try:
                    setattr(out, "id", int(idx))
                except Exception:
                    pass

        return out

    # Fallback: cualquier otro tipo → devolvemos dict bien formado
    return {"idx": int(idx), "rot_deg": float(rot), "x_mm": float(x_mm), "y_mm": float(y_mm)}
def normalize_placements(pl_list):
    """
    Normaliza una lista de placements a dicts canónicos:
    {"idx": int, "rot_deg": float, "x_mm": float, "y_mm": float}
    """
    out = []
    for j, p in enumerate(pl_list):
        i, r, x, y = _pl_read(p)  # _pl_read robusto (ignora callables)
        out.append({"idx": int(i), "rot_deg": float(r), "x_mm": float(x), "y_mm": float(y)})
    return out

def normalize_placements_loose(pl_list):
    """
    Igual que normalize_placements, pero si _pl_read falla por idx ausente,
    intenta rescatar idx desde 'id' o 'k', y usa rot/x/y si existen.
    """
    out = []
    for j, p in enumerate(pl_list):
        try:
            i, r, x, y = _pl_read(p)
        except Exception:
            i = None; r = 0.0; x = 0.0; y = 0.0
            if isinstance(p, dict):
                for key in ("idx", "id", "k"):
                    v = p.get(key)
                    if isinstance(v, (int, float)):
                        i = int(v); break
                r = float(p.get("rot_deg", p.get("rot", 0.0)))
                x = float(p.get("x_mm", p.get("x", 0.0)))
                y = float(p.get("y_mm", p.get("y", 0.0)))
            if i is None:
                raise TypeError(f"normalize_placements_loose: placement #{j} sin idx recuperable: {p!r}")
        out.append({"idx": int(i), "rot_deg": float(r), "x_mm": float(x), "y_mm": float(y)})
    return out

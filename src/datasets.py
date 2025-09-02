# datasets.py
import json
from typing import Tuple, Any

def load_instance(path) -> Tuple[Any, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rem = data.get("remnant", data.get("container", []))
    if isinstance(rem, dict) and "outer" in rem: rem = rem["outer"]
    parts = data.get("parts", data.get("shapes", []))
    return rem, parts

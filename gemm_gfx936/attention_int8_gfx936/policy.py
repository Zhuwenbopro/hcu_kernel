"""Frozen single-rank gfx936 attention policy and launch plans."""
from functools import lru_cache
import gzip
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
PAYLOAD = ROOT / "kernels"
BUILD = ROOT / "build"
K = 5120
WIDTHS = (7168, 8192)
MAX_M = 81920
GROUPED = re.compile(r"(.+_grouped)_g([1-9][0-9]*)")
CHUNKS = {
    "carry20k": ("20k", 20480, False),
    "bal20k": ("20k", 20480, True),
    "chunk:fixed4096": ("4k", 4096, False),
    "chunk:balance4096": ("4k", 4096, True),
}


def ceildiv(a, b):
    return (a + b - 1) // b


@lru_cache(maxsize=1)
def routes():
    with gzip.open(PAYLOAD / "routes.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


@lru_cache(maxsize=1)
def chunk_routes():
    return json.loads((PAYLOAD / "chunk_routes.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def catalog():
    return json.loads((PAYLOAD / "catalog.json").read_text(encoding="utf-8"))


def selected_route(n, m):
    if n not in WIDTHS or not 1 <= m <= MAX_M:
        raise ValueError(f"Expected N in {WIDTHS} and M=1..{MAX_M}, got M={m}, N={n}")
    return routes()[str(n)][str(m)]


def leaves(n, m, name):
    """Expand an archived route into successive, disjoint row intervals."""
    if name in CHUNKS:
        key, rows, balanced = CHUNKS[name]
        parts = chunk_routes()[str(n)][key]
        if balanced:
            count = ceildiv(m, rows)
            each, remainder = divmod(m, count)
            sizes = (each + (i < remainder) for i in range(count))
        else:
            sizes = (min(rows, m - start) for start in range(0, m, rows))
        return tuple(leaf for size in sizes for leaf in leaves(n, size, parts[str(size)]))
    if name.startswith("split:"):
        _, cut, left, right = name.split(":")
        cut = int(cut)
        if not 0 < cut < m:
            raise ValueError(f"Invalid split for M={m}: {name}")
        return (*leaves(n, cut, left), *leaves(n, m-cut, right))
    return ((m, name),)


def resolve(n, m, name):
    """Return the measured code object metadata and grid for one leaf."""
    grouped = GROUPED.fullmatch(name)
    family = grouped[1] if grouped else name
    rec = catalog()[str(n)][family]
    kind = rec["kind"]
    if not rec.get("min_m", 1) <= m <= rec.get("max_m", MAX_M):
        raise ValueError(f"{name} does not support M={m}")
    mt, nt = ceildiv(m, rec["bm"]), n // rec["bn"]
    if kind in ("knasm", "triton"):
        return family, rec, (mt * nt, 1, 1), m
    order = rec["order"]
    if order == "grouped_m":
        width = int(grouped[2]) if grouped else 0
        if not 1 <= width <= mt:
            raise ValueError(f"Invalid M-band width {width} for M={m} and {name}")
        return family, rec, (width, nt, ceildiv(mt, width)), width
    if order == "flat_banded":
        width = rec["fixed_group_m"]
        remainder = mt % width
        argument = ceildiv(1 << 16, remainder) if remainder else 0
        return family, rec, (mt * nt, 1, 1), argument
    if order == "cliff_mixed":
        return family, rec, tuple(rec["fixed_grid"]), m
    if order == "m":
        return family, rec, (mt, nt, 1), m
    if order == "n":
        return family, rec, (nt, mt, 1), m
    raise ValueError(f"Unknown CTA order {order!r} in {name}")

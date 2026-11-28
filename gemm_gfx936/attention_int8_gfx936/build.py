"""Build the audited gfx936 attention code objects with the DTK assembler."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..gate_up_gemm_gfx936.build_tools import assemble


ROOT = Path(__file__).resolve().parent
KERNELS = ROOT / "kernels"
BUILD = ROOT / "build"
WIDTHS = (7168, 8192)


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _checked(path, digest, label):
    if _digest(path) != digest:
        raise ValueError(f"{label} differs from the measured asset: {path}")
    return path


def build(widths=WIDTHS, *, check_sources=False):
    """Validate source hashes and rebuild each assembly leaf used by the policy."""
    catalog = json.loads((KERNELS / "catalog.json").read_text(encoding="utf-8"))
    provenance = json.loads((KERNELS / "assembly_provenance.json").read_text(encoding="utf-8"))
    include = provenance["include"]
    include_path = _checked(ROOT.parent.parent / include["file"], include["sha256"], "Shared include")
    for n in widths:
        built = 0
        for name, record in catalog[str(n)].items():
            kind = record["kind"]
            if kind == "triton":
                continue
            source = _checked(KERNELS / record["source"], record["source_sha256"], "Assembly source")
            if kind == "knasm":
                _checked(KERNELS / record["file"], record["sha256"], "Measured KN object")
                continue
            if check_sources:
                continue
            target = BUILD / f"attention_{n}" / record["file"]
            if not target.is_file() or _digest(target) != record["sha256"]:
                target.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=target.parent) as temp:
                    rebuilt = assemble(
                        Path(temp) / source.name, source.read_text(encoding="utf-8"), include_path.parent,
                    )
                    _checked(rebuilt, record["sha256"], f"Rebuilt kernel {name} (N={n})").replace(target)
            built += 1
        action = "Checked" if check_sources else f"Ready ({built} assembled code objects)"
        print(f"{action} for gfx936 attention N={n}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=WIDTHS, nargs="+", default=WIDTHS)
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    build(args.n, check_sources=args.check_sources)


if __name__ == "__main__":
    main()

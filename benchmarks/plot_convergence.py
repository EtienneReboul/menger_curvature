"""Redraw ``convergence.png`` from the ``per_chain/<chain>.npz`` files of ``tubulin_pf_analysis.py``.

LCs (time mean of the PMC) and LFs (time standard deviation) of the first and
second half of the trajectory are compared for each chain, as in
``tubulin_pf_analysis.py``, without re-reading the trajectory.

usage: python plot_convergence.py <analysis_outdir> [--chains C E G I K]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tubulin_pf_analysis import convergence_row, plot_convergence


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--chains", nargs="+", default=None, help="default: every per_chain/*.npz, sorted")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    chains = args.chains or sorted(f.stem for f in (outdir / "per_chain").glob("*.npz"))
    rows = [convergence_row(c, np.load(outdir / "per_chain" / f"{c}.npz")["curvature"]) for c in chains]
    for r in rows:
        print(f"chain {r['chain']}: R² LCs {r['r2_lc']:.3f}, R² LFs {r['r2_lf']:.3f}")
    plot_convergence(rows, outdir / "convergence.png")


if __name__ == "__main__":
    main()

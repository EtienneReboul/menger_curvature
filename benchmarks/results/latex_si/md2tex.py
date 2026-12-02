import sys
from pathlib import Path

R = Path("/Users/ereboul/projects/menger_curvature/benchmarks/results")
OUT = R / "latex_si"

def rows(md):
    lines = [l for l in Path(md).read_text().splitlines() if l.startswith("| method")]
    txt = Path(md).read_text().splitlines()
    i = txt.index(lines[0])
    head = [c.strip() for c in txt[i].strip("|").split("|")]
    out = []
    for l in txt[i + 2:]:
        if not l.startswith("|"):
            break
        out.append(dict(zip(head, [c.strip() for c in l.strip("|").split("|")])))
    return out

METHOD = {"menger_serial": "Menger", "menger_parallel": "Menger", "rmsf": "RMSF",
          "rmsf_split_serial": "RMSF (split)", "rmsf_split_parallel": "RMSF (split)", "neq": "$N_\\mathrm{eq}$"}

def cell(v):
    if v == "–":
        return "--"
    return v.replace(" ± ", " $\\pm$ ")

def table(md, cols, header, caption, label, fname, size="\\footnotesize", abbr=None, sep="4pt"):
    abbr = abbr or {}
    rs = rows(R / md)
    body, prev = [], None
    for r in rs:
        key = (r["method"], r["backend"], r["start method"])
        if prev is not None and key[:2] != prev[:2]:
            body.append("\\addlinespace")
        prev = key
        vals = []
        for c in cols:
            if c == "method":
                vals.append(abbr.get(r[c], METHOD[r[c]]))
            elif c in ("backend", "start method", "I/O"):
                vals.append("--" if r[c] == "–" else abbr.get(r[c], r[c]))
            else:
                vals.append(cell(r[c]))
        body.append(" & ".join(vals) + " \\\\")
    spec = "l" * min(5, sum(c in ("method", "backend", "start method", "I/O", "workers") for c in cols))
    spec += "r" * (len(cols) - len(spec))
    tex = "\n".join([
        "\\begin{table}[htbp]", "\\centering", size, f"\\setlength{{\\tabcolsep}}{{{sep}}}",
        f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{spec}}}", "\\toprule", header, "\\midrule", *body,
        "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (OUT / fname).write_text(tex)
    print(f"% ===== {fname} ({len(rs)} rows)")

COMMON = ("Times in seconds, mean $\\pm$ SD over 5 repetitions, each in a fresh process. "
          "Total = load + preload + JIT + average structure + alignment + analysis (library imports excluded). "
          "Peak RSS is the maximum over repetitions; worker RSS is not measurable with \\texttt{forkserver} (--) "
          "and, with \\texttt{fork}, mostly counts pages touched after the fork.")

# 1. start methods
table("tubulin_caius_startmethods_20261110-193745.md",
      ["method", "backend", "start method", "workers", "JIT", "analysis", "total",
       "peak RSS main (MiB)", "peak RSS largest worker (MiB)"],
      "Method & Backend & Start & Workers & JIT (s) & Analysis (s) & Total (s) & RSS main (MiB) & RSS worker (MiB) \\\\",
      "\\textbf{Effect of the multiprocessing start method on Menger curvature computation.} "
      "Tubulin chain A test trajectory (1000 frames, 450 C$_\\alpha$ atoms) read from disk, on one node of the "
      "CAIUS cluster (Intel Xeon Gold 6326, 32 cores, 125 GiB RAM), Python 3.12.16, MDAnalysis 2.10.0, "
      "NumPy 2.1.0, Numba 0.65.1, menger-curvature 1.1.2. Trajectory loading took 0.04--0.05\\,s in every run. "
      + COMMON,
      "tab:si_startmethods", "startmethods.tex")

# 2. RMSF
table("tubulin_caius_rmsf_20261110-201757.md",
      ["method", "backend", "start method", "workers", "avg. struct.", "alignment", "analysis", "total",
       "peak RSS largest worker (MiB)"],
      "Method & Backend & Start & Workers & Avg.\\ struct.\\ (s) & Alignment (s) & Analysis (s) & Total (s) & RSS worker (MiB) \\\\",
      "\\textbf{Serial and parallel RMSF computation.} "
      "RMSF: standard serial MDAnalysis pipeline (\\texttt{AverageStructure}, \\texttt{AlignTraj} with \\texttt{in\\_memory=True}, then \\texttt{RMSF}). "
      "RMSF (split): the same computation as two parallelisable \\texttt{AnalysisBase} passes (average structure, then alignment and RMSF fused in one pass, timed in the Analysis column), "
      "with per-block Welford accumulators merged with Chan et al.'s formula; results agree with MDAnalysis to float32 precision. "
      "Tubulin chain A test trajectory (1000 frames, 450 C$_\\alpha$ atoms) read from disk, on one node of the "
      "CAIUS cluster (Intel Xeon Gold 6126, 24 cores, 93 GiB RAM), Python 3.12.16, MDAnalysis 2.10.0, "
      "NumPy 2.1.0, menger-curvature 1.1.2. Loading took about 0.05\\,s and the peak RSS of the main process was 182--183\\,MiB in every run. "
      + COMMON,
      "tab:si_rmsf", "rmsf.tex")

# 3. protofilament chain C
table("tubulin_pf_chainC_caius_20261113-180726.md",
      ["method", "backend", "start method", "I/O", "workers", "preload", "JIT", "avg. struct.", "alignment",
       "analysis", "total", "peak RSS main (MiB)", "peak RSS largest worker (MiB)"],
      "Method & Backend & Start & I/O & Workers & Preload (s) & JIT (s) & Avg.\\ struct.\\ (s) & Align.\\ (s) & Analysis (s) & Total (s) & RSS main (MiB) & RSS worker (MiB) \\\\",
      "\\textbf{Performance of Menger curvature, RMSF and $N_\\mathrm{eq}$ on a long trajectory.} "
      "Chain C of the $\\alpha_1/\\beta_1$ tubulin protofilament without Tau (10\\,000 frames, 99\\,393 atoms in the system). "
      "Selections: 451 C$_\\alpha$ atoms for Menger curvature and RMSF, and 1803 backbone atoms for $N_\\mathrm{eq}$ (PBxplore 1.4.0). "
      "I/O: frames read from disk or preloaded in memory (\\texttt{MemoryReader}, Preload column). "
      "One node of the CAIUS cluster (Intel Xeon Gold 6454S, 64 cores, 220 GiB RAM), Python 3.12.16, MDAnalysis 2.11.0, "
      "NumPy 2.1.0, Numba 0.65.1, menger-curvature 1.1.2. Trajectory loading took 0.33--0.34\\,s in every run. "
      + COMMON,
      "tab:si_pf_chainC", "pf_chainC.tex", size="\\tiny", sep="3pt",
      abbr={k: f"\\acrshort{{{v}}}" for k, v in {
          "menger_serial": "mc", "menger_parallel": "mc", "serial": "ser", "multiprocessing": "mp", "dask": "da",
          "fork": "fk", "spawn": "sp", "forkserver": "fs", "disk": "dsk", "memory": "mem"}.items()})

ACRONYMS = """\\newacronym{mc}{MC}{Menger curvature}
\\newacronym{ser}{SER}{serial}
\\newacronym{mp}{MP}{multiprocessing}
\\newacronym{da}{DA}{Dask}
\\newacronym{fk}{FK}{fork}
\\newacronym{sp}{SP}{spawn}
\\newacronym{fs}{FS}{forkserver}
\\newacronym{dsk}{DSK}{disk}
\\newacronym{mem}{MEM}{memory}
"""
(OUT / "acronyms.tex").write_text(ACRONYMS)


# 4. agreement of LF / RMSF / Neq profiles across replicas (chains) and blocks
def num(v):
    return v.replace("-", "$-$") if v.startswith("-") else v

def agreement_table():
    md = (R / "tubulin_pf_blocks_18577587" / "profile_agreement_replicas.md").read_text().splitlines()
    i = next(k for k, l in enumerate(md) if l.startswith("| residues"))
    region = {"all residues": "All", "M-loop": "M-loop", "C-terminal tail": "\\acrshort{ctt}",
              "rest (outside named regions)": "Rest", "helix (DSSP consensus)": "Helix",
              "strand (DSSP consensus)": "Strand", "coil (DSSP consensus)": "Coil"}
    metric = {"LF": "\\acrshort{lf}", "RMSF": "\\acrshort{rmsf}", "Neq": "\\acrshort{neq}"}
    body, prev = [], None
    for l in md[i + 2:]:
        if not l.startswith("|"):
            break
        res, n, pair, ci, per, blk, r = [c.strip() for c in l.strip("|").split("|")]
        if prev is not None and res != prev:
            body.append("\\addlinespace")
        a, b = pair.split(" vs ")
        mean, lo, hi = ci.replace("[", "").replace("]", "").replace(",", "").split()
        bmean, brange = blk.split(" ", 1)
        bmin, bmax = brange.strip("()").rsplit("–", 1)
        body.append(" & ".join([
            region[res] if res != prev else "", n.replace("-", "--") if res != prev else "",
            f"{metric[a]} vs {metric[b]}", f"{num(mean)} [{num(lo)}, {num(hi)}]",
            " ".join(num(v) for v in per.split()), f"{num(bmean)} [{num(bmin)}, {num(bmax)}]", num(r)]) + " \\\\")
        prev = res
    caption = (
        "\\textbf{Agreement between the \\acrshort{lf}, \\acrshort{rmsf} and \\acrshort{neq} profiles across replicas and time blocks.} "
        "The five $\\alpha$I-tubulin chains (C, E, G, I, K) of the $\\alpha_1/\\beta_1$ tubulin protofilament without Tau are used as replicas "
        "(10\\,000 frames, 1000\\,ns, 100\\,ps per frame). Profiles are compared on the residues that have a PMC (residues 3--449, spacing $s = 2$). "
        "$\\rho$: Spearman correlation between two profiles of the same chain. "
        "Chains: whole-trajectory profile of each chain, mean over the five chains with its 95\\,\\% $t$ confidence interval, and the value for each chain (in the order C, E, G, I, K). "
        "Blocks: the 4 $\\times$ 250\\,ns block profiles of the five chains (20 profiles), mean [min, max]. "
        "$r$: Pearson correlation, mean over chains, for reference. "
        "Regions: M-loop, residues 274--287; \\acrshort{ctt}, residues 436--451 (436--449 compared); "
        "Rest, all compared residues outside the M-loop, the \\acrshort{ctt} and Gly144. "
        "Helix, Strand and Coil are each chain's DSSP consensus class over the whole trajectory, so $n$ (number of residues) is given as the range over chains. "
        "Computed with menger-curvature 1.1.2, MDAnalysis 2.11.0 and PBxplore 1.4.0.")
    tex = "\n".join([
        "\\begin{table}[htbp]", "\\centering", "\\tiny", "\\setlength{\\tabcolsep}{3pt}",
        f"\\caption{{{caption}}}", "\\label{tab:si_profile_agreement_replicas}",
        "\\begin{tabular}{lrlcccc}", "\\toprule",
        "Residues & $n$ & Pair & $\\rho$ chains, mean [95\\,\\% CI] & $\\rho$ per chain & $\\rho$ blocks, mean [min, max] & $r$ chains \\\\",
        "\\midrule", *body, "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (OUT / "profile_agreement_replicas.tex").write_text(tex)
    (OUT / "acronyms_profile_agreement.tex").write_text(
        "\\newacronym{ctt}{CTT}{C-terminal tail}\n"
        "\\newacronym{lf}{LF}{local flexibility}\n"
        "\\newacronym{rmsf}{RMSF}{root mean square fluctuation}\n"
        "\\newacronym{neq}{$N_\\mathrm{eq}$}{equivalent number of protein blocks}\n")
    print("% ===== profile_agreement_replicas.tex")

agreement_table()

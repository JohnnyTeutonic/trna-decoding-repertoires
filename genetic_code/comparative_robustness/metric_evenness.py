"""Size-independent decoding metrics from the tRNA gene-copy distribution.

The bipartite-network robustness collapsed onto repertoire size (R^2=0.76) because
the wobble wiring is universal. The copy-number distribution, by contrast, has a
SHAPE that is independent of how many anticodons a genome has. We import two
size-free quantities:

  effective anticodons  = (sum c)^2 / sum(c^2)   (inverse Simpson / Hill q=2;
                          ecology's 'effective number', = economics' inverse-HHI)
  evenness E            = effective anticodons / observed anticodons  in (0,1]
                          (concentration of translational capacity; low E = a few
                          anticodons hold most gene copies)

  workload matching m   = Spearman corr, within a genome, between an anticodon's
                          copy number and its decoding 'workload' (number of
                          codons it reads). Positive m = invest in generalists.

Test of value: does evenness predict growth rate WITHIN a domain, where the count
metrics (repertoire, box excess) did not (within bacteria p=0.11)? If so it is a
new, size-independent lens; if it just re-tracks size, discard it.
"""

import os
import numpy as np
import pandas as pd
from scipy import stats

from growth_floor import species_key, DATA, load_repertoires
from decoding_network import codons_read
from nee_hypotheses import load_madin_rich


def per_genome():
    a = pd.read_csv(os.path.join(DATA, "trna_scale_anticodons.tsv"), sep="\t")
    a = a[a["anticodon"].str.fullmatch(r"[ACGT]{3}", na=False)].copy()
    rows = []
    for (org, dom), g in a.groupby(["organism", "domain"]):
        gg = g.groupby("anticodon")["copies"].sum()
        gg = gg[gg > 0]
        deg = {ac: len(codons_read(ac)) for ac in gg.index}
        gg = gg[[d > 0 for d in [deg[ac] for ac in gg.index]]]
        if len(gg) < 5:
            continue
        c = gg.to_numpy(float)
        eff = c.sum() ** 2 / (c ** 2).sum()
        N = len(c)
        degv = np.array([deg[ac] for ac in gg.index], float)
        m = stats.spearmanr(c, degv).correlation if np.ptp(degv) > 0 else np.nan
        rows.append(dict(organism=org, domain=dom, n_anticodon=N,
                         total_copies=int(c.sum()), eff_anticodon=eff,
                         evenness=eff / N, workload_match=m,
                         species=species_key(org)))
    return pd.DataFrame(rows)


def main():
    df = per_genome()
    rep = load_repertoires()[["organism", "repertoire", "genome_size_bp"]]
    df = df.merge(rep, on="organism", how="left")
    mad = load_madin_rich()
    df = df.merge(mad, left_on="species", right_on="species_key", how="left")
    print(f"genomes: {len(df)}")
    print("\nby domain (mean):")
    print(df.groupby("domain")[["n_anticodon", "evenness", "workload_match"]]
            .mean().round(3).to_string())

    print("\n[1] Is evenness size-independent?")
    d = df.dropna(subset=["evenness", "repertoire"])
    r, p = stats.pearsonr(d["repertoire"], d["evenness"])
    print(f"  corr(repertoire, evenness) r={r:+.3f} (p={p:.1e})  R2={r**2:.2f}")

    print("\n[2] Does evenness predict GROWTH RATE where counts failed?")
    pro = df[df["domain"].isin(["bacteria", "archaea"])].copy()
    pro = pro.dropna(subset=["doubling_h"])
    pro["log_dt"] = np.log10(pro["doubling_h"])
    for dom, g in pro.groupby("domain"):
        for var in ["evenness", "workload_match", "repertoire"]:
            gg = g.dropna(subset=[var, "log_dt"])
            if len(gg) < 8:
                continue
            r, p = stats.pearsonr(gg[var], gg["log_dt"])
            flag = "  <==" if (p < 0.05 and var != "repertoire") else ""
            print(f"  {dom:9s} corr({var:14s}, log doubling) "
                  f"n={len(gg):3d} r={r:+.3f} p={p:.2e}{flag}")

    print("\n[3] Evenness vs GC and genome size (prokaryotes):")
    p2 = df[df["domain"].isin(["bacteria", "archaea"])]
    for var in ["gc_content", "genome_size"]:
        gg = p2.dropna(subset=["evenness", var])
        r, p = stats.pearsonr(gg["evenness"], gg[var])
        print(f"  corr(evenness, {var:12s}) n={len(gg):3d} r={r:+.3f} p={p:.2e}")


if __name__ == "__main__":
    main()

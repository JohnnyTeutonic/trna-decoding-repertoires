"""Dual-optimality efficiency eta of the natural genetic codes.

A code-intrinsic, GC-free, size-free metric. Every genetic code lives at a point
(S3, D_sw) = (third-position silent edges, minimal superwobble decoding-set size)
on the robustness x economy plane. The dual-optimality theorem says the standard
code sits on the JOINT Pareto frontier of its block-size spectrum.

The 18 documented natural variant codes (mitochondrial, ciliate, candida, ...)
are real reassignment experiments: each changes the block-size spectrum and so
defines its OWN same-spectrum null. We score each code by how close it sits to
its spectrum's joint optimum:

    eta = 1/2 * [ P(S3_null <= S3_code) + P(D_sw_null >= D_sw_code) ]

eta = 1 means no same-spectrum repartition is more robust OR more economical;
eta ~ 0.5 means the code is typical for its spectrum. Because eta is defined
relative to each code's OWN spectrum, it is comparable across codes with
different degeneracy and is independent of genome composition entirely.

Question: do natural codes (and especially reductive mitochondrial codes) stay
near the dual optimum, i.e. is the joint optimum an attractor under code change?

Usage:  python efficiency_eta.py [--n 30000]
"""

from __future__ import annotations

import argparse
import random

import codes
from code_joint_optimality import block_sizes, s3_dsw
from codes import LINEAGE_GROUP


def random_same_spectrum(sense, stops, sizes, rng):
    """Random partition of THIS code's sense codons into blocks of the given
    sizes; stops fixed at this code's stop positions."""
    perm = sense[:]
    rng.shuffle(perm)
    code = {s: "Stop" for s in stops}
    i = 0
    for b, size in enumerate(sizes):
        for _ in range(size):
            code[perm[i]] = f"aa{b}"
            i += 1
    return code


def eta_for(code, n, rng):
    s3_0, dsw_0 = s3_dsw(code)
    sizes = block_sizes(code)
    stops = [c for c, a in code.items() if a == "Stop"]
    sense = [c for c, a in code.items() if a != "Stop"]
    import statistics as st
    s3s, dsws = [], []
    dom = 0
    for _ in range(n):
        rc = random_same_spectrum(sense, stops, sizes, rng)
        s3, dsw = s3_dsw(rc)
        s3s.append(s3); dsws.append(dsw)
        if s3 > s3_0 and dsw < dsw_0:
            dom += 1
    m_s3, sd_s3 = st.mean(s3s), st.pstdev(s3s) or 1.0
    m_d, sd_d = st.mean(dsws), st.pstdev(dsws) or 1.0
    z_s3 = (s3_0 - m_s3) / sd_s3          # higher = more robust than spectrum mean
    z_d = (m_d - dsw_0) / sd_d            # higher = more economical than mean
    return dict(S3=s3_0, D_sw=dsw_0, eta=0.5 * (z_s3 + z_d),
                z_S3=z_s3, z_Dsw=z_d, dominated_by=dom / n)


def kind(tid):
    if tid is None:
        return "standard"
    g = LINEAGE_GROUP.get(tid, "")
    if "mito" in g:
        return "mito"
    if "nuclear" in g:
        return "nuclear"
    return "bacterial"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rows = []
    rows.append(("Standard", None, eta_for(codes.STANDARD_CODE, args.n, rng)))
    for tid, (name, code) in sorted(codes.all_variant_codes().items()):
        rows.append((name, tid, eta_for(code, args.n, rng)))

    rows.sort(key=lambda r: r[2]["eta"], reverse=True)
    print(f"{'code':<44}{'kind':<10}{'S3':>4}{'D_sw':>6}{'eta':>7}"
          f"{'z_S3':>7}{'z_Dsw':>7}{'dom':>8}")
    print("-" * 95)
    for name, tid, r in rows:
        print(f"{name[:43]:<44}{kind(tid):<10}{r['S3']:>4}{r['D_sw']:>6}"
              f"{r['eta']:>7.2f}{r['z_S3']:>7.2f}{r['z_Dsw']:>7.2f}"
              f"{r['dominated_by']:>8.4f}")

    import statistics as st
    for k in ("standard", "mito", "nuclear", "bacterial"):
        es = [r[2]["eta"] for r in rows if kind(r[1]) == k]
        if es:
            print(f"\n  mean eta [{k}] = {st.mean(es):.3f}  (n={len(es)})")
    print("\n  eta=1 => no same-spectrum repartition beats this code on robustness "
          "OR economy.")


if __name__ == "__main__":
    main()

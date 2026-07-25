"""Stress-test the dual-optimality depth metric eta before believing it.

Three worries:
  (W1) eta is just a repackaging of raw (S3, -D_sw).
  (W2) the mito > standard ranking is a stop-count artifact: mito codes have
       fewer stops -> more sense codons -> mechanically more silent edges.
  (W3) eta conflates two different things:
        (a) SPECTRUM AFFORDANCE -- does reductive reassignment build a spectrum
            whose best-achievable (S3*, D_sw*) is better?
        (b) REALIZATION -- does the actual code attain its spectrum's optimum?

We decompose eta into affordance + realization and report the confound
correlations.
"""

from __future__ import annotations

import random
import statistics as st

import codes
from code_joint_optimality import block_sizes, s3_dsw
from efficiency_eta import random_same_spectrum, kind


def profile(code, n, rng):
    s3_0, dsw_0 = s3_dsw(code)
    sizes = block_sizes(code)
    stops = [c for c, a in code.items() if a == "Stop"]
    sense = [c for c, a in code.items() if a != "Stop"]
    s3s, dsws = [], []
    for _ in range(n):
        rc = random_same_spectrum(sense, stops, sizes, rng)
        s3, dsw = s3_dsw(rc)
        s3s.append(s3); dsws.append(dsw)
    m_s3, sd_s3 = st.mean(s3s), st.pstdev(s3s) or 1.0
    m_d, sd_d = st.mean(dsws), st.pstdev(dsws) or 1.0
    s3_max, d_min = max(s3s), min(dsws)
    # realization in [0,1]: how far from spectrum mean toward the best draw
    real_s3 = (s3_0 - m_s3) / (s3_max - m_s3) if s3_max > m_s3 else 1.0
    real_d = (m_d - dsw_0) / (m_d - d_min) if m_d > d_min else 1.0
    return dict(
        n_sense=len(sense), S3=s3_0, D_sw=dsw_0,
        eta=0.5 * ((s3_0 - m_s3) / sd_s3 + (m_d - dsw_0) / sd_d),
        # affordance = how good the spectrum's BEST achievable optimum is
        afford_S3=s3_max, afford_Dsw=d_min,
        real_S3=real_s3, real_Dsw=real_d,
        realization=0.5 * (real_s3 + real_d),
    )


def corr(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs) ** 0.5
    vy = sum((b - my) ** 2 for b in ys) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def main():
    rng = random.Random(11)
    n = 20000
    rows = [("Standard", None, profile(codes.STANDARD_CODE, n, rng))]
    for tid, (name, code) in sorted(codes.all_variant_codes().items()):
        rows.append((name, tid, profile(code, n, rng)))

    rows.sort(key=lambda r: r[2]["eta"], reverse=True)
    print(f"{'code':<40}{'kind':<10}{'ns':>4}{'S3':>4}{'Dsw':>5}{'eta':>7}"
          f"{'real':>7}{'affS3':>7}{'affDsw':>7}")
    print("-" * 91)
    for name, tid, r in rows:
        print(f"{name[:39]:<40}{kind(tid):<10}{r['n_sense']:>4}{r['S3']:>4}"
              f"{r['D_sw']:>5}{r['eta']:>7.2f}{r['realization']:>7.2f}"
              f"{r['afford_S3']:>7}{r['afford_Dsw']:>7}")

    P = [r[2] for r in rows]
    eta = [p["eta"] for p in P]
    print("\n--- W1: is eta just raw (S3, -D_sw)? ---")
    print(f"  corr(eta, S3)    = {corr(eta, [p['S3'] for p in P]):+.3f}")
    print(f"  corr(eta, -D_sw) = {corr(eta, [-p['D_sw'] for p in P]):+.3f}")
    print(f"  corr(eta, realization-only) = "
          f"{corr(eta, [p['realization'] for p in P]):+.3f}")
    print("\n--- W2: stop-count / sense-count artifact? ---")
    ns = [p["n_sense"] for p in P]
    print(f"  corr(S3,  n_sense) = {corr([p['S3'] for p in P], ns):+.3f}")
    print(f"  corr(eta, n_sense) = {corr(eta, ns):+.3f}")
    print("\n--- W3: affordance vs realization (mean by kind) ---")
    for k in ("standard", "mito", "nuclear", "bacterial"):
        sub = [r[2] for r in rows if kind(r[1]) == k]
        if sub:
            print(f"  {k:<10} eta={st.mean(p['eta'] for p in sub):6.2f}  "
                  f"realization={st.mean(p['realization'] for p in sub):.3f}  "
                  f"affordable_S3*={st.mean(p['afford_S3'] for p in sub):5.1f}  "
                  f"affordable_Dsw*={st.mean(p['afford_Dsw'] for p in sub):4.1f}")
    # realization-only ranking: does mito still lead once affordance is removed?
    rows.sort(key=lambda r: r[2]["realization"], reverse=True)
    print("\n  realization-only top 5 (affordance removed):")
    for name, tid, r in rows[:5]:
        print(f"    {name[:38]:<39}{kind(tid):<10}real={r['realization']:.3f}")


if __name__ == "__main__":
    main()

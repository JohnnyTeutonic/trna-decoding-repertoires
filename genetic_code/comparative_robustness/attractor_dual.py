"""Is the dual-optimality frontier a DYNAMICAL attractor of code change?

Across-codes correlation (random partitions) shows robust groupings are cheap to
decode. That is a static fact about the code space. Here we ask the dynamical
question on the LOCAL move space that real code evolution actually traverses:

  codon capture: a single codon c drifts to the meaning of one of its
  single-substitution neighbours (the classic mechanism for natural reassignment).

For every such single-codon move from the standard code we record the change in
robustness (Delta S3, third-position silent edges) and economy (Delta D_sw,
minimal superwobble tRNA cover). Questions:

  - across the move neighbourhood, is Delta S3 anti-correlated with Delta D_sw?
    (economy-improving moves tend to be robustness-improving => the frontier pulls)
  - of moves that REDUCE the tRNA requirement, what fraction also raise/keep S3?
  - do the DOCUMENTED natural reassignments land in the win-win quadrant?
"""

from __future__ import annotations

import random
import statistics as st

import codes
from metric import silent_edges
from wobble_decoding import decoding_set_size


MODE = "superwobble"


def s3(code):
    return silent_edges(code, position=2)


def dsw(code):
    return decoding_set_size(code, MODE)


def neighbours_h1(codon):
    out = []
    for pos in range(3):
        for b in "ACGT":
            if b != codon[pos]:
                out.append(codon[:pos] + b + codon[pos + 1:])
    return out


def capture_moves(code):
    """All single-codon reassignments where a codon takes the meaning of a
    Hamming-1 neighbour (incl. Stop). Returns list of (codon, old_aa, new_aa)."""
    moves = []
    for c in code:
        old = code[c]
        for nb in neighbours_h1(c):
            new = code.get(nb)
            if new is not None and new != old:
                moves.append((c, old, new))
    return moves


def corr(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs) ** 0.5
    vy = sum((b - my) ** 2 for b in ys) ** 0.5
    return cov / (vx * vy) if vx and vy else float("nan")


def analyse(mode):
    global MODE
    MODE = mode
    std = codes.STANDARD_CODE
    s3_0, d_0 = s3(std), dsw(std)
    print(f"\n{'='*70}\nWOBBLE MODE: {mode}   (standard code: S3={s3_0}  D_sw={d_0})\n{'='*70}")

    ds3, dd = [], []
    winwin = econ = 0
    moves = capture_moves(std)
    for c, old, new in moves:
        m = dict(std); m[c] = new
        x, y = s3(m) - s3_0, dsw(m) - d_0
        ds3.append(x); dd.append(y)
        if y < 0:
            econ += 1
            if x >= 0:
                winwin += 1
    n = len(moves)
    print(f"single-codon capture moves: {n}")
    print(f"  corr(Delta S3, Delta D_sw) = {corr(ds3, dd):+.3f}  "
          f"(negative => frontier pulls)")
    print(f"  mean Delta S3 = {st.mean(ds3):+.2f}   mean Delta D_sw = {st.mean(dd):+.2f}")
    print(f"  economy-improving moves (Delta D_sw<0): {econ}/{n}")
    if econ:
        print(f"    of those, also robustness non-decreasing (Delta S3>=0): "
              f"{winwin}/{econ} = {winwin/econ:.2f}")
    # quadrant table
    q = {"winwin": 0, "econ_only": 0, "robust_only": 0, "lose": 0, "neutral": 0}
    for x, y in zip(ds3, dd):
        if x > 0 and y < 0:
            q["winwin"] += 1
        elif y < 0:
            q["econ_only"] += 1
        elif x > 0:
            q["robust_only"] += 1
        elif x == 0 and y == 0:
            q["neutral"] += 1
        else:
            q["lose"] += 1
    print(f"  quadrants: {q}")

    print("\n--- documented natural reassignments: where do they land? ---")
    for tid, (name, _) in sorted(codes.VARIANT_OVERRIDES.items()):
        _, overrides = codes.VARIANT_OVERRIDES[tid]
        m = dict(std); m.update(overrides)
        x, y = s3(m) - s3_0, dsw(m) - d_0
        tag = "WIN-WIN" if (x >= 0 and y <= 0 and (x > 0 or y < 0)) else \
              ("neutral" if (x == 0 and y == 0) else "")
        print(f"  {name[:42]:<43} dS3={x:+3d} dD_sw={y:+3d}  {tag}")

    # ---- matched null: random reassignment of the SAME number of codons ----
    print("\n--- matched null (random k-codon captures vs the natural code) ---")
    print("  p_joint = P(random k-capture is at least as far onto the frontier:")
    print("            dS3>=natural AND dD_sw<=natural)\n")
    rng = random.Random(7)
    N = 5000
    nat_better = []
    sig = {}
    for tid, (name, overrides) in sorted(codes.VARIANT_OVERRIDES.items()):
        k = len(overrides)
        m = dict(std); m.update(overrides)
        nx, ny = s3(m) - s3_0, dsw(m) - d_0
        ge = 0
        for _ in range(N):
            cs = rng.sample(list(std), k)
            r = dict(std)
            for c in cs:
                opts = [std[nb] for nb in neighbours_h1(c)
                        if std.get(nb) is not None and std.get(nb) != std[c]]
                if opts:
                    r[c] = rng.choice(opts)
            rx, ry = s3(r) - s3_0, dsw(r) - d_0
            if rx >= nx and ry <= ny:
                ge += 1
        p = ge / N
        nat_better.append(p)
        flag = "*" if p <= 0.05 else ""
        sig[tid] = p <= 0.05
        print(f"  {name[:40]:<41} k={k}  dS3={nx:+3d} dD_sw={ny:+3d}  "
              f"p_joint={p:.3f} {flag}")
    print(f"\n  median p_joint across natural codes = {st.median(nat_better):.3f}")
    print(f"  natural codes with p_joint <= 0.05: "
          f"{sum(p <= 0.05 for p in nat_better)}/{len(nat_better)}")
    return corr(ds3, dd), sig


def independent_origins(sig):
    """How many DISTINCT lineage groups are significantly frontier-biased?
    Convergence across independent origins => selection, not shared ancestry."""
    groups = {}
    for tid, is_sig in sig.items():
        g = codes.LINEAGE_GROUP.get(tid, f"table{tid}")
        groups.setdefault(g, []).append(is_sig)
    sig_groups = [g for g, v in groups.items() if any(v)]
    print(f"\n--- independent-origin enrichment (superwobble) ---")
    print(f"  distinct lineage groups represented: {len(groups)}")
    print(f"  groups with >=1 significant code:    {len(sig_groups)}")
    print("  significant independent lineages: " + ", ".join(sorted(sig_groups)))


def main():
    r_super, sig = analyse("superwobble")
    r_crick, _ = analyse("crick")
    independent_origins(sig)
    print(f"\nlocal-move corr(dS3,dD_sw): superwobble={r_super:+.3f}  "
          f"crick={r_crick:+.3f}")


if __name__ == "__main__":
    main()

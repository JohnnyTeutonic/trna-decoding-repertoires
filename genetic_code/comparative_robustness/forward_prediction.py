"""
FORWARD PREDICTION on HELD-OUT natural codes.

The majorization model (Paper A) and the by-product verdict (Paper B) were built
and verified on NCBI translation tables {2,3,4,5,6,9,10,12,13,14,16,21,22,24,25,33}.
This script tests the framework on natural codes it has NEVER seen:

    23  Thraustochytrium Mitochondrial   TTA -> Stop        (creates a stop inside the CT_ Leu box)
    26  Pachysolen tannophilus Nuclear   CTG -> Ala         (sense split of the CT_ Leu box)
    29  Mesodinium Nuclear               TAA,TAG -> Tyr     (stop -> sense, into the TA_ Tyr box)
    30  Peritrich Nuclear                TAA,TAG -> Glu     (stop -> sense, scatters Glu across GA_ and TA_)
    31  Blastocrithidia Nuclear          TAA,TAG -> Glu; TGA -> Trp   (as 30 + TGA capture)

Codes 27/28 (Karyorelict, Condylostoma) are excluded: their TGA/TAA/TAG are
genuinely AMBIGUOUS (dual sense/stop), so they are not representable as a
deterministic codon->aa map. (31's TAA/TAG are also context-dependent stops in
vivo; we take the NCBI primary sense assignment and flag it.)

------------------------------------------------------------------------------
PRE-REGISTERED PREDICTIONS  (stated here, in code, BEFORE the numbers are read):

P1  SOUNDNESS (low-risk).  On every held-out code the graph/decoding engine
    equals the box-separable closed forms
        S3   = sum over 16 boxes of  sum_label C(count_label, 2)      [Stop is a label]
        D_sw = sum over 16 boxes of  #distinct non-stop amino acids
    with ZERO mismatches. (Rules out representation bugs on unseen partitions.)

P2  ROBUSTNESS AXIS.  Every held-out code sits at/above its own same-spectrum
    random MEDIAN on S3 (s3_pct >= ~0.5): natural reassignments preserve
    within-box synonymy clustering.

P3  ECONOMY AXIS (the risky, mechanistic one).
      P3a  Box-preserving / sense reassignments (tables 23, 26) -> dsw_pct HIGH (>=0.5).
      P3b  Ciliate/flagellate STOP->SENSE reassignments (29, 30, 31) that scatter
           ONE amino acid across a family box AND a former-stop box -> dsw_pct LOW
           (< 0.5): predicted OFF-FRONTIER on economy, matching Paper B's
           documented "ciliate stop->Gln" off-frontier exemplar.

A clean win = P1 holds exactly, P2 holds, and P3's split (sense high / ciliate
low) comes out as signed. A clean loss = P1 mismatches, or the ciliate codes
come out economy-optimal (which would contradict the by-product story).
------------------------------------------------------------------------------

Usage:  python forward_prediction.py [--n 20000] [--seed 11]
"""

from __future__ import annotations

import argparse
import random
from math import comb
from typing import Dict, List, Tuple

import codes
from metric import silent_edges
from wobble_decoding import decoding_set_size

Code = Dict[str, str]

# Held-out natural codes as overrides on the standard code (NCBI tables).
HELD_OUT: Dict[int, Tuple[str, Dict[str, str], str]] = {
    23: ("Thraustochytrium Mito", {"TTA": "Stop"}, "sense/stop-in-box"),
    26: ("Pachysolen Nuclear",    {"CTG": "Ala"}, "sense-split"),
    29: ("Mesodinium Nuclear",    {"TAA": "Tyr", "TAG": "Tyr"}, "ciliate stop->sense"),
    30: ("Peritrich Nuclear",     {"TAA": "Glu", "TAG": "Glu"}, "ciliate stop->sense"),
    31: ("Blastocrithidia Nuclear", {"TAA": "Glu", "TAG": "Glu", "TGA": "Trp"}, "ciliate stop->sense"),
}


def held_out_code(overrides: Dict[str, str]) -> Code:
    code = dict(codes.STANDARD_CODE)
    code.update(overrides)
    return code


# --- box-separable closed forms (computed independently of the engine) ---

def boxes(code: Code) -> Dict[str, List[str]]:
    b: Dict[str, List[str]] = {}
    for codon, aa in code.items():
        b.setdefault(codon[:2], []).append(aa)
    return b


def s3_boxform(code: Code) -> int:
    total = 0
    for aas in boxes(code).values():
        counts: Dict[str, int] = {}
        for a in aas:
            counts[a] = counts.get(a, 0) + 1
        total += sum(comb(n, 2) for n in counts.values())  # Stop counted as a label
    return total


def dsw_boxform(code: Code) -> int:
    total = 0
    for aas in boxes(code).values():
        total += len({a for a in aas if a != "Stop"})
    return total


# --- same-spectrum null (stdlib only; mirrors variant_phylo) ---

def block_sizes(code: Code) -> List[int]:
    counts: Dict[str, int] = {}
    for c, a in code.items():
        if a != "Stop":
            counts[a] = counts.get(a, 0) + 1
    return sorted(counts.values(), reverse=True)


def random_same_spectrum(code: Code, rng: random.Random) -> Code:
    stops = [c for c, a in code.items() if a == "Stop"]
    sense = [c for c in code if c not in stops]
    sizes = block_sizes(code)
    perm = sense[:]
    rng.shuffle(perm)
    rc: Code = {s: "Stop" for s in stops}
    i = 0
    for b, size in enumerate(sizes):
        for _ in range(size):
            rc[perm[i]] = f"aa{b}"
            i += 1
    return rc


def percentiles(code: Code, n: int, rng: random.Random) -> Tuple[int, int, float, float]:
    s3 = silent_edges(code, position=2)
    dsw = decoding_set_size(code, "superwobble")
    ge_s3 = le_dsw = 0
    for _ in range(n):
        rc = random_same_spectrum(code, rng)
        if silent_edges(rc, position=2) <= s3:
            ge_s3 += 1
        if decoding_set_size(rc, "superwobble") >= dsw:
            le_dsw += 1
    return s3, dsw, ge_s3 / n, le_dsw / n


def binom_tail_ge(k: int, n: int, p: float = 0.5) -> float:
    """One-sided P(X >= k) for X ~ Binomial(n, p)."""
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20_000)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    used = sorted(codes.VARIANT_OVERRIDES)
    print("=" * 84)
    print("FORWARD PREDICTION on HELD-OUT natural codes")
    print("=" * 84)
    print(f"Model construction/verification set (NCBI tables): {used}")
    print(f"Held-out (never used):                              {sorted(HELD_OUT)}")
    print(f"Standard code reference: S3={silent_edges(codes.STANDARD_CODE, position=2)}, "
          f"D_sw={decoding_set_size(codes.STANDARD_CODE, 'superwobble')}")
    print(f"Per-code same-spectrum null: {args.n:,} repartitions (seed {args.seed}).\n")

    print("--- P1  soundness: engine vs box-separable closed form ---")
    print(f"{'code':<26}{'S3_eng':>7}{'S3_box':>7}{'Dsw_eng':>8}{'Dsw_box':>8}  match")
    p1_ok = True
    engine_vals = {}
    for tid, (name, ov, _kind) in sorted(HELD_OUT.items()):
        code = held_out_code(ov)
        s3e = silent_edges(code, position=2)
        s3b = s3_boxform(code)
        dse = decoding_set_size(code, "superwobble")
        dsb = dsw_boxform(code)
        ok = (s3e == s3b) and (dse == dsb)
        p1_ok = p1_ok and ok
        engine_vals[tid] = (s3e, dse)
        print(f"{name:<26}{s3e:>7}{s3b:>7}{dse:>8}{dsb:>8}  {'OK' if ok else 'MISMATCH'}")
    print(f"  P1 verdict: {'CONFIRMED (0 mismatches)' if p1_ok else 'FALSIFIED'}\n")

    print("--- P2/P3  position vs same-spectrum null ---")
    print(f"{'code':<26}{'kind':<20}{'S3':>4}{'Dsw':>5}{'s3_pct':>9}{'dsw_pct':>9}")
    rows = []
    for tid, (name, ov, kind) in sorted(HELD_OUT.items()):
        code = held_out_code(ov)
        s3, dsw, s3p, dswp = percentiles(code, args.n, rng)
        rows.append((tid, name, kind, s3, dsw, s3p, dswp))
        print(f"{name:<26}{kind:<20}{s3:>4}{dsw:>5}{s3p:>9.3f}{dswp:>9.3f}")

    # P2: robustness axis above median
    s3_above = sum(1 for r in rows if r[5] >= 0.5)
    print(f"\n  P2 (robustness): {s3_above}/{len(rows)} held-out codes at/above "
          f"same-spectrum median on S3.")

    # P3: economy axis split by mechanism
    sense = [r for r in rows if r[2] != "ciliate stop->sense"]
    ciliate = [r for r in rows if r[2] == "ciliate stop->sense"]
    sense_hi = sum(1 for r in sense if r[6] >= 0.5)
    cil_lo = sum(1 for r in ciliate if r[6] < 0.5)
    print(f"  P3a (sense codes economy-HIGH):   {sense_hi}/{len(sense)} with dsw_pct >= 0.5")
    print(f"  P3b (ciliate codes economy-LOW):  {cil_lo}/{len(ciliate)} with dsw_pct < 0.5 "
          f"(predicted OFF-FRONTIER)")

    # signed summary
    print("\n  Interpretation:")
    if p1_ok:
        print("   - P1 holds: the theorem's box functionals reproduce the independent")
        print("     graph/decoding engine on codes it was never built on.")
    if sense_hi == len(sense) and cil_lo == len(ciliate):
        print("   - P3 signed AS PREDICTED: sense/box-preserving reassignments stay")
        print("     jointly near-optimal; ciliate stop->sense reassignments fall OFF the")
        print("     economy frontier by scattering one amino acid across boxes -- exactly")
        print("     the by-product mechanism Paper B documents ('ciliate stop->Gln').")
    else:
        print("   - P3 partially/failed: see per-code dsw_pct above; report honestly.")


if __name__ == "__main__":
    main()

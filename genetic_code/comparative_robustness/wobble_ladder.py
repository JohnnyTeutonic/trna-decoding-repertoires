"""Wobble-chemistry floor ladder for the standard genetic code.

The dual-optimality / redundancy work treats the minimal decoding number as a
single value (the superwobble floor, 23 anticodons). But that floor is a function
of the WOBBLE CHEMISTRY a lineage deploys. Here we compute the exact minimal
faithful anticodon cover of the standard code under a sequence of increasingly
permissive wobble rule sets:

  WC            Watson-Crick only (anticodon34 reads one codon-3 base)
  crick         Crick (1966) wobble: G34->{C,U}, U34->{A,G}
  crick+I       add inosine I34->{U,C,A}
  superwobble   U34 reads all four (Rogalski 2008), no inosine
  super+I       superwobble AND inosine

'Faithful' = a chosen anticodon may only read sense codons of its own amino acid
(no reading a stop, no reading another amino acid's codon). Minimal cover is solved
exactly per (codon-prefix, amino-acid) block by brute force over the <=5 usable
wobble bases.

Letters are DNA (T == U). Codon position 3 pairs with anticodon position 34.
"""

from itertools import combinations, product

BASES = "ACGT"

# Standard genetic code (DNA codons -> amino acid; '*' = stop)
CODON_TABLE = {}
_aa = (
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG")
_codons = ["".join(c) for c in product("TCAG", repeat=3)]
for c, a in zip(_codons, _aa):
    CODON_TABLE[c] = a

# read34[rule][wobble_base] = set of codon-3 bases that anticodon can pair with.
RULES = {
    "WC":          {"A": {"T"}, "C": {"G"}, "G": {"C"}, "T": {"A"}},
    "crick":       {"A": {"T"}, "C": {"G"}, "G": {"C", "T"}, "T": {"A", "G"}},
    "crick+I":     {"A": {"T"}, "C": {"G"}, "G": {"C", "T"}, "T": {"A", "G"},
                    "I": {"A", "C", "T"}},
    "superwobble": {"A": {"T"}, "C": {"G"}, "G": {"C", "T"}, "T": {"A", "C", "G", "T"}},
    "super+I":     {"A": {"T"}, "C": {"G"}, "G": {"C", "T"}, "T": {"A", "C", "G", "T"},
                    "I": {"A", "C", "T"}},
}


def sense_codons_by_block():
    """Group sense codons by (prefix=first two bases, amino acid)."""
    blocks = {}
    for codon, aa in CODON_TABLE.items():
        if aa == "*":
            continue
        blocks.setdefault((codon[:2], aa), set()).add(codon[2])
    return blocks


def min_cover_block(prefix, aa, third_set, read34):
    """Minimum number of anticodons to read all `third_set` codon-3 bases of this
    (prefix, aa) block, where an anticodon with wobble base w is usable only if
    every sense codon it would read in this prefix is this same aa (faithful)."""
    usable = []  # (wobble_base, frozenset of third bases it covers within this aa)
    for w, reads in read34.items():
        covered_here = set()
        faithful = True
        for c3 in reads:
            codon = prefix + c3
            tgt = CODON_TABLE.get(codon)
            if tgt is None:
                continue
            if tgt == aa:
                covered_here.add(c3)
            else:
                # reads a stop or a different amino acid -> mis-decoding
                faithful = False
                break
        if faithful and covered_here:
            usable.append(frozenset(covered_here))
    # exact minimal set cover over `usable` to cover third_set
    need = set(third_set)
    for k in range(1, len(usable) + 1):
        for combo in combinations(usable, k):
            u = set().union(*combo)
            if need <= u:
                return k
    return None  # uncoverable under this rule (e.g. WC always covers singly)


def ladder():
    blocks = sense_codons_by_block()
    print(f"standard code: {sum(len(v) for v in blocks.values())} sense codons "
          f"in {len(blocks)} (prefix,aa) blocks")
    print("\nMinimal faithful anticodon cover under each wobble chemistry:")
    results = {}
    for rule, read34 in RULES.items():
        total = 0
        uncoverable = 0
        for (prefix, aa), thirds in blocks.items():
            m = min_cover_block(prefix, aa, thirds, read34)
            if m is None:
                # fall back: cover each base singly via WC (always possible)
                m = len(thirds)
                uncoverable += 1
            total += m
        results[rule] = total
        note = f"  ({uncoverable} blocks needed WC fallback)" if uncoverable else ""
        print(f"   {rule:12s} floor = {total:2d} anticodons{note}")
    print("\nLadder summary (fewer = cheaper decoding):")
    order = ["WC", "crick", "crick+I", "superwobble", "super+I"]
    print("   " + "  >  ".join(f"{r}:{results[r]}" for r in order))
    print("\nReference points: cytoplasmic superwobble floor = 23 (Rogalski 2008);")
    print("animal mitochondria decode all 60 sense codons with 22 tRNAs (I34 + U34).")
    return results


if __name__ == "__main__":
    ladder()

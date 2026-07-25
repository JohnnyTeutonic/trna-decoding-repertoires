"""
Molecular-distance neighbour-joining tree builder.

The PGLS pipeline (phylo.py, scale_pgls.py, model_a_usage.py) currently runs on
an NCBI-*taxonomy*-topology cladogram (build_tree.py). Taxonomy topology is a
classification, not an inferred phylogeny: branch lengths are arbitrary (unit or
Grafen), so the variance-covariance matrix encodes only nesting depth, not
evolutionary divergence. This module supplies the missing piece -- a genuine
*molecular* tree inferred from aligned marker-gene sequences by neighbour
joining (Saitou & Nei 1987) -- whose Newick output is a drop-in replacement for
the taxonomy tree on the existing `--tree` interface.

Pipeline:
  p_distance(a, b)                  -> uncorrected proportion of differing sites
  jukes_cantor(p)                   -> JC69 evolutionary distance
  distance_matrix(aligned, labels)  -> (D, labels)
  neighbour_join(D, labels)         -> Tree (phylo.Tree-compatible nested dict)
  to_newick(tree)                   -> Newick string parseable by phylo.parse_newick

Sequences must be supplied ALREADY ALIGNED (equal length, gap char '-'). This
module does not perform alignment; fetch + align is a separate, network-bound
step (see build_tree_molecular handoff in the module docstring at bottom).

Requires numpy only. Offline self-test: `python phylo_nj.py`.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import math

import numpy as np

Tree = dict  # phylo.Tree: {"name": str|None, "length": float, "children": [Tree, ...]}


# ---------------------------------------------------------------------------
# Sequence distances
# ---------------------------------------------------------------------------

def p_distance(a: str, b: str) -> float:
    """Uncorrected p-distance: fraction of aligned positions that differ,
    ignoring positions where either sequence has a gap ('-') or 'N'."""
    if len(a) != len(b):
        raise ValueError(f"sequences not aligned: len {len(a)} != {len(b)}")
    diff = 0
    used = 0
    for ca, cb in zip(a.upper(), b.upper()):
        if ca in "-N" or cb in "-N":
            continue
        used += 1
        if ca != cb:
            diff += 1
    if used == 0:
        return 0.0
    return diff / used


def jukes_cantor(p: float) -> float:
    """JC69 correction of a p-distance. Saturates (returns a large finite value)
    when p >= 3/4 rather than diverging, so a single saturated pair cannot make
    the whole matrix non-finite."""
    if p <= 0.0:
        return 0.0
    arg = 1.0 - (4.0 / 3.0) * p
    if arg <= 1e-9:
        # Beyond JC saturation; clamp to the distance implied by arg = 1e-9.
        arg = 1e-9
    return -0.75 * math.log(arg)


def distance_matrix(aligned: Dict[str, str],
                    labels: Sequence[str] = None,
                    model: str = "jc") -> Tuple["np.ndarray", List[str]]:
    """Pairwise evolutionary-distance matrix from an aligned sequence dict.

    model: 'jc' (Jukes-Cantor, default) or 'p' (uncorrected).
    """
    labels = list(labels) if labels is not None else list(aligned)
    n = len(labels)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            p = p_distance(aligned[labels[i]], aligned[labels[j]])
            d = jukes_cantor(p) if model == "jc" else p
            D[i, j] = D[j, i] = d
    return D, labels


# ---------------------------------------------------------------------------
# Neighbour joining (Saitou & Nei 1987)
# ---------------------------------------------------------------------------

def neighbour_join(D: "np.ndarray", labels: Sequence[str]) -> Tree:
    """Build an unrooted NJ tree from a distance matrix, returned in the
    phylo.Tree nested-dict format (rooted at the final internal node for
    serialisation). Negative branch lengths are floored at 0, the standard
    convention (Kuhner & Felsenstein 1994)."""
    D = np.array(D, dtype=float)
    n0 = D.shape[0]
    if D.shape != (n0, n0):
        raise ValueError("distance matrix must be square")
    if n0 != len(labels):
        raise ValueError("labels length must match distance matrix")
    if n0 < 2:
        raise ValueError("need at least 2 taxa")

    # Active node set: list of (Tree node) with parallel distance matrix rows.
    nodes: List[Tree] = [{"name": lbl, "length": 0.0, "children": []}
                         for lbl in labels]
    D = D.copy()

    while len(nodes) > 2:
        n = len(nodes)
        row_sum = D.sum(axis=1)
        # Q-matrix; only off-diagonal entries matter.
        Q = (n - 2) * D - row_sum[:, None] - row_sum[None, :]
        np.fill_diagonal(Q, np.inf)
        i, j = np.unravel_index(np.argmin(Q), Q.shape)
        if i > j:
            i, j = j, i

        d_ij = D[i, j]
        delta = (row_sum[i] - row_sum[j]) / (n - 2)
        li = 0.5 * d_ij + 0.5 * delta
        lj = d_ij - li
        li = max(li, 0.0)
        lj = max(lj, 0.0)

        ci = nodes[i]
        cj = nodes[j]
        ci["length"] = li
        cj["length"] = lj
        new_node: Tree = {"name": None, "length": 0.0, "children": [ci, cj]}

        # Distances from the new node u to every remaining node k.
        new_row = 0.5 * (D[i, :] + D[j, :] - d_ij)

        keep = [k for k in range(n) if k not in (i, j)]
        D_new = np.zeros((len(keep) + 1, len(keep) + 1))
        for a, ka in enumerate(keep):
            for b, kb in enumerate(keep):
                D_new[a, b] = D[ka, kb]
        for a, ka in enumerate(keep):
            D_new[a, -1] = D_new[-1, a] = new_row[ka]

        nodes = [nodes[k] for k in keep] + [new_node]
        D = D_new

    # Two nodes remain: join them under a root, splitting the final distance.
    a, b = nodes
    d = float(D[0, 1])
    a["length"] = d
    b["length"] = 0.0
    return {"name": None, "length": 0.0, "children": [a, b]}


# ---------------------------------------------------------------------------
# Newick serialisation (round-trips through phylo.parse_newick)
# ---------------------------------------------------------------------------

def to_newick(tree: Tree) -> str:
    def fmt(node: Tree, is_root: bool) -> str:
        if node["children"]:
            inner = ",".join(fmt(c, False) for c in node["children"])
            s = f"({inner})"
            if node["name"]:
                s += node["name"]
        else:
            s = node["name"] or ""
        if not is_root:
            s += f":{node['length']:.6f}"
        return s

    return fmt(tree, True) + ";"


def build_from_alignment(aligned: Dict[str, str],
                         labels: Sequence[str] = None,
                         model: str = "jc") -> str:
    """Convenience: aligned sequence dict -> NJ Newick string."""
    D, labs = distance_matrix(aligned, labels, model=model)
    tree = neighbour_join(D, labs)
    return to_newick(tree)


# ---------------------------------------------------------------------------
# Offline self-test
# ---------------------------------------------------------------------------

def _self_test() -> None:
    # 1) NJ exactly recovers an additive distance matrix's tree.
    #    True tree (unrooted):  A--+        +--C
    #                              |--int1--|
    #                           B--+        +--D
    #    with limb lengths A=2, B=3, C=4, D=5, internal edge=1.
    #    Additive distances:
    labels = ["A", "B", "C", "D"]
    #            A   B   C   D
    D = np.array([
        [0.0, 5.0, 7.0, 8.0],   # A-B=2+3, A-C=2+1+4, A-D=2+1+5
        [5.0, 0.0, 8.0, 9.0],   # B-C=3+1+4, B-D=3+1+5
        [7.0, 8.0, 0.0, 9.0],   # C-D=4+5
        [8.0, 9.0, 9.0, 0.0],
    ])
    tree = neighbour_join(D, labels)

    # Recompute pairwise path lengths from the inferred tree; must match D.
    import phylo  # reuse the project's Newick parser + path machinery
    nwk = to_newick(tree)
    parsed = phylo.parse_newick(nwk)

    def path_len(t: "Tree", x: str, y: str) -> float:
        # root->tip depths and shared (MRCA) depth -> patristic distance
        depths = phylo._tip_depths(t)
        shared = phylo._shared_depth(t, x, y)
        return depths[x] + depths[y] - 2.0 * shared

    for a in labels:
        for b in labels:
            if a == b:
                continue
            got = path_len(parsed, a, b)
            want = D[labels.index(a), labels.index(b)]
            assert abs(got - want) < 1e-6, f"patristic {a},{b}: {got} != {want}"

    # Topology check: A,B must be a clade and C,D must be a clade.
    def tipset(node):
        if not node["children"]:
            return frozenset([node["name"]])
        s = frozenset()
        for c in node["children"]:
            s |= tipset(c)
        return s

    clades = set()

    def collect(node):
        if node["children"]:
            clades.add(tipset(node))
            for c in node["children"]:
                collect(c)

    collect(parsed)
    assert frozenset(["A", "B"]) in clades or frozenset(["C", "D"]) in clades, \
        f"expected (A,B)/(C,D) split, got {clades}"

    # 2) Distance functions.
    assert abs(p_distance("AAAA", "AAAA") - 0.0) < 1e-12
    assert abs(p_distance("AAAA", "AAAT") - 0.25) < 1e-12
    assert abs(p_distance("A-AA", "ATAA") - 0.0) < 1e-12  # gap column ignored
    assert jukes_cantor(0.0) == 0.0
    assert jukes_cantor(0.25) > 0.25  # JC inflates uncorrected distance
    # JC monotonic and finite even at saturation.
    assert jukes_cantor(0.74) < jukes_cantor(0.75) < float("inf")

    # 3) End-to-end from a tiny alignment; sister sequences group together.
    aln = {
        "s1": "AAAAAAAAAA",
        "s2": "AAAAAAAAAT",  # 1 diff from s1
        "s3": "GGGGGGGGGG",
        "s4": "GGGGGGGGGC",  # 1 diff from s3
    }
    nwk2 = build_from_alignment(aln)
    parsed2 = phylo.parse_newick(nwk2)
    clades2 = set()

    def collect2(node):
        if node["children"]:
            clades2.add(tipset(node))
            for c in node["children"]:
                collect2(c)

    collect2(parsed2)
    assert (frozenset(["s1", "s2"]) in clades2
            or frozenset(["s3", "s4"]) in clades2), \
        f"expected (s1,s2)/(s3,s4) grouping, got {clades2}"

    print("phylo_nj self-test OK: JC/p-distance, NJ additive recovery, "
          "topology, end-to-end alignment grouping.")


if __name__ == "__main__":
    _self_test()


# ---------------------------------------------------------------------------
# HANDOFF (network-bound, run by the user):
#
# To produce a real molecular tree for the PGLS, an aligned marker-gene
# alignment is needed. Suggested route, mirroring build_tree.py conventions:
#   1. For each taxid in data/scale_taxids.tsv, fetch a conserved marker
#      (16S rRNA for bacteria/archaea; 18S rRNA SSU for eukaryotes) from NCBI
#      via E-utilities efetch (db=nuccore), caching FASTA in data/markers/.
#   2. Align (e.g. MAFFT, or a profile aligner). Alignment is intentionally
#      NOT implemented here; it requires an external aligner.
#   3. Load the alignment into a {label: aligned_seq} dict and call
#      build_from_alignment(...) -> write data/tree_molecular.nwk.
#   4. Feed to the existing PGLS:
#        python model_a_usage.py --input data/usage.tsv --trna data/trna.tsv \
#               --tree data/tree_molecular.nwk
#      and compare the slope/lambda against the taxonomy-tree run as a
#      tree-specification robustness check.
# ---------------------------------------------------------------------------

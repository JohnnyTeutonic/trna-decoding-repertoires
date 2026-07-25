from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan

PROJECT_DIR = Path(__file__).resolve().parents[2] / "comparative_robustness"
sys.path.insert(0, str(PROJECT_DIR))

import codes
import phylo
from gc_pressure import taxid_map
from paper_stats import assemble
from growth_floor import DATA
from wobble_decoding import WOBBLE, min_cover

RESULT_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(DATA)
PRIMARY_THRESHOLD = 20
BOX_MAX_EXCESS = 24


def report_model(label: str, model, terms: list[str]) -> None:
    print(f"{label}: n={int(model.nobs)} R2={model.rsquared:.3f}")
    ci = model.conf_int()
    for term in terms:
        if term in model.params:
            print(
                f"  {term:24s} beta={model.params[term]:+.4f} "
                f"95%CI=[{ci.loc[term, 0]:+.4f},{ci.loc[term, 1]:+.4f}] "
                f"p={model.pvalues[term]:.3e}"
            )


def drop_one_r2(data: pd.DataFrame, response: str, terms: list[str]) -> tuple[object, dict[str, float]]:
    full = smf.ols(f"{response} ~ {' + '.join(terms)}", data=data).fit()
    delta = {}
    for term in terms:
        reduced = [candidate for candidate in terms if candidate != term]
        fit = smf.ols(f"{response} ~ {' + '.join(reduced)}", data=data).fit()
        delta[term] = full.rsquared - fit.rsquared
    return full, delta


def cluster_bootstrap_delta(data: pd.DataFrame, iterations: int = 2000) -> np.ndarray:
    rng = np.random.default_rng(20260719)
    species = data["species"].unique()
    differences = []
    terms = ["gc_content", "log_rrna", "log_gsize", "C(domain)"]
    for _ in range(iterations):
        sampled = rng.choice(species, size=len(species), replace=True)
        pieces = []
        for index, key in enumerate(sampled):
            piece = data[data["species"] == key].copy()
            piece["bootstrap_species"] = index
            pieces.append(piece)
        boot = pd.concat(pieces, ignore_index=True)
        try:
            _, delta = drop_one_r2(boot, "box_excess", terms)
            differences.append(delta["gc_content"] - delta["log_rrna"])
        except (np.linalg.LinAlgError, ValueError):
            continue
    return np.asarray(differences)


def write_master_table(df: pd.DataFrame) -> pd.DataFrame:
    master = df.copy()
    tmap = taxid_map()
    master["taxid"] = master["organism"].map(tmap)
    for name, filename in [
        ("molecular_tree", "scale_tree_molecular.nwk"),
        ("grafen_tree", "scale_tree.nwk"),
    ]:
        tree = phylo.parse_newick((DATA_DIR / filename).read_text(encoding="utf-8"))
        tips = set(phylo._tip_depths(tree))
        master[name] = master["taxid"].map(lambda value: pd.notna(value) and f"t{int(value)}" in tips)
    master["primary_threshold"] = master["repertoire"] >= PRIMARY_THRESHOLD
    master["madin_match"] = master["gc_content"].notna()
    master["multivariate_complete"] = master[
        ["box_excess", "gc_content", "rRNA16S_genes", "genome_size"]
    ].notna().all(axis=1)
    master["temperature_complete"] = master[
        ["box_excess", "gc_content", "rRNA16S_genes", "genome_size", "optimum_tmp"]
    ].notna().all(axis=1)
    master["eukaryotic_gc_available"] = master["euk_gc_content"].notna()
    master["sampling_design"] = "alphabetical stride sample; one cleaned organism label per GtRNAdb index"
    master["assembly_accession"] = ""
    order = [
        "organism", "species", "domain", "taxid", "assembly_accession",
        "repertoire", "total_genes", "genome_size_bp", "box_channels", "box_excess",
        "frac_GC34", "frac_U34", "frac_A34", "adat_a34_count", "adat_a34_possible",
        "adat_a34_any", "adat_a34_fraction", "gc_content", "euk_gc_content",
        "rRNA16S_genes", "genome_size", "optimum_tmp", "doubling_h",
        "primary_threshold", "madin_match", "multivariate_complete", "temperature_complete",
        "molecular_tree", "grafen_tree", "eukaryotic_gc_available", "sampling_design",
    ]
    master[order].to_csv(RESULT_DIR / "master_analysis_table.tsv", sep="\t", index=False)
    return master


def write_benchmark_table() -> None:
    groups: dict[tuple[str, str], set[str]] = {}
    for codon, amino_acid in codes.STANDARD_CODE.items():
        if amino_acid == "Stop":
            continue
        rna = codon.replace("T", "U")
        groups.setdefault((rna[:2], amino_acid), set()).add(rna[2])
    rows = []
    for (prefix, amino_acid), third_bases in sorted(groups.items()):
        target = frozenset(third_bases)
        rows.append(
            {
                "codon_prefix": prefix,
                "amino_acid": amino_acid,
                "third_bases": "".join(sorted(third_bases)),
                "codons": ",".join(prefix + base for base in sorted(third_bases)),
                "minimum_channels": min_cover(target, WOBBLE["superwobble"]),
            }
        )
    benchmark = pd.DataFrame(rows)
    benchmark.to_csv(RESULT_DIR / "benchmark_23_channels.tsv", sep="\t", index=False)
    print(f"benchmark groups={len(benchmark)} minimum channels={benchmark['minimum_channels'].sum()}")


def pgls_suite(data: pd.DataFrame, tree_filename: str, grafen: bool) -> None:
    tree = phylo.parse_newick((DATA_DIR / tree_filename).read_text(encoding="utf-8"))
    if grafen:
        phylo.assign_grafen_lengths(tree)
    tips = set(phylo._tip_depths(tree))
    tmap = taxid_map()
    work = data.copy()
    work["tip"] = work["organism"].map(lambda value: f"t{tmap.get(value)}")
    work = work[work["tip"].isin(tips)].drop_duplicates("tip")

    def fit(label: str, subset: pd.DataFrame, predictors: list[str]) -> None:
        if len(subset) <= len(predictors) + 3:
            print(f"  {label}: insufficient taxa")
            return
        taxa = subset["tip"].tolist()
        covariance = phylo.vcv_matrix(tree, taxa)
        columns = [np.ones(len(subset))]
        names = ["Intercept"]
        for predictor in predictors:
            if predictor == "domain_bacteria":
                columns.append((subset["domain"] == "bacteria").astype(float).to_numpy())
            else:
                columns.append(subset[predictor].to_numpy(float))
            names.append(predictor)
        design = np.column_stack(columns)
        response = subset["box_excess"].to_numpy(float)
        try:
            result = phylo.pgls_lambda(response, design, covariance)
        except (np.linalg.LinAlgError, ValueError) as error:
            print(f"  {label}: failed ({error})")
            return
        gc_index = names.index("gc_content")
        gc_low = result["beta"][gc_index] - 1.96 * result["se"][gc_index]
        gc_high = result["beta"][gc_index] + 1.96 * result["se"][gc_index]
        print(
            f"  {label}: n={len(subset)} lambda={result['lambda']:.3f} "
            f"GC={result['beta'][gc_index]:+.4f} 95%CI=[{gc_low:+.4f},{gc_high:+.4f}] "
            f"p={result['p'][gc_index]:.3e}"
        )
        if "optimum_tmp" in names:
            index = names.index("optimum_tmp")
            low = result["beta"][index] - 1.96 * result["se"][index]
            high = result["beta"][index] + 1.96 * result["se"][index]
            print(
                f"    temperature={result['beta'][index]:+.4f} "
                f"95%CI=[{low:+.4f},{high:+.4f}] p={result['p'][index]:.3e}"
            )

    baseline_columns = ["box_excess", "gc_content", "log_rrna", "log_gsize", "domain", "tip"]
    baseline = work.dropna(subset=baseline_columns)
    fit("pooled multivariate", baseline, ["gc_content", "log_rrna", "log_gsize", "domain_bacteria"])
    for domain in ["bacteria", "archaea"]:
        subset = baseline[baseline["domain"] == domain]
        fit(domain, subset, ["gc_content", "log_rrna", "log_gsize"])
    temperature = work.dropna(
        subset=["box_excess", "gc_content", "log_rrna", "log_gsize", "optimum_tmp", "domain", "tip"]
    )
    fit(
        "pooled temperature",
        temperature,
        ["gc_content", "log_rrna", "log_gsize", "optimum_tmp", "domain_bacteria"],
    )


def main() -> None:
    source = pd.read_csv(DATA_DIR / "trna_scale.tsv", sep="\t")
    source["repertoire"] = pd.to_numeric(source["repertoire"], errors="coerce")
    df = assemble(min_repertoire=PRIMARY_THRESHOLD)
    master = write_master_table(df)
    write_benchmark_table()

    print("S0 SAMPLE FLOW")
    print(f"source rows={len(source)}")
    print(source.groupby("domain").size().to_string())
    excluded = source[source["repertoire"] < PRIMARY_THRESHOLD]
    print(f"excluded below {PRIMARY_THRESHOLD}={len(excluded)}")
    if len(excluded):
        print(excluded[["organism", "domain", "repertoire"]].to_string(index=False))
    print(f"primary rows={len(df)} unique species={df['species'].nunique()}")
    print(df.groupby("domain").agg(genomes=("organism", "size"), species=("species", "nunique")).to_string())

    pro = df[df["domain"].isin(["bacteria", "archaea"])].copy()
    model_data = pro.dropna(
        subset=["box_excess", "gc_content", "rRNA16S_genes", "genome_size"]
    ).copy()
    model_data["log_rrna"] = np.log10(model_data["rRNA16S_genes"])
    model_data["log_gsize"] = np.log10(model_data["genome_size"])
    terms = ["gc_content", "log_rrna", "log_gsize", "C(domain)"]
    full, delta = drop_one_r2(model_data, "box_excess", terms)

    print("\nS1 PRIMARY MULTIVARIATE MODEL")
    report_model(
        "OLS",
        full,
        ["gc_content", "log_rrna", "log_gsize", "C(domain)[T.bacteria]"],
    )
    print("drop-one Delta-R2 " + " ".join(f"{key}={value:.4f}" for key, value in delta.items()))
    bootstrap = cluster_bootstrap_delta(model_data)
    print(
        f"cluster bootstrap Delta-R2(GC)-Delta-R2(rRNA): median={np.median(bootstrap):+.4f} "
        f"95%CI=[{np.quantile(bootstrap, 0.025):+.4f},{np.quantile(bootstrap, 0.975):+.4f}] "
        f"Pr(GC>rRNA)={(bootstrap > 0).mean():.3f} iterations={len(bootstrap)}"
    )
    bp = het_breuschpagan(full.resid, full.model.exog)
    print(f"residual diagnostics Jarque-Bera p={stats.jarque_bera(full.resid).pvalue:.3e} Breusch-Pagan p={bp[1]:.3e}")

    model_data["box_fraction"] = model_data["box_excess"] / BOX_MAX_EXCESS
    binomial = smf.glm(
        "box_fraction ~ gc_content + log_rrna + log_gsize + C(domain)",
        data=model_data,
        family=sm.families.Binomial(),
        freq_weights=np.repeat(BOX_MAX_EXCESS, len(model_data)),
    ).fit(cov_type="HC3")
    ci = binomial.conf_int().loc["gc_content"]
    print(
        f"bounded-response binomial sensitivity: GC log-odds={binomial.params['gc_content']:+.4f} "
        f"95%CI=[{ci.iloc[0]:+.4f},{ci.iloc[1]:+.4f}] p={binomial.pvalues['gc_content']:.3e}"
    )

    species_data = (
        model_data.groupby(["species", "domain"], as_index=False)
        .agg(
            box_excess=("box_excess", "median"),
            gc_content=("gc_content", "median"),
            log_rrna=("log_rrna", "median"),
            log_gsize=("log_gsize", "median"),
        )
    )
    species_fit = smf.ols(
        "box_excess ~ gc_content + log_rrna + log_gsize + C(domain)", data=species_data
    ).fit(cov_type="HC3")
    species_ci = species_fit.conf_int().loc["gc_content"]
    print(
        f"one-species median sensitivity: n={len(species_data)} GC={species_fit.params['gc_content']:+.4f} "
        f"95%CI=[{species_ci.iloc[0]:+.4f},{species_ci.iloc[1]:+.4f}] "
        f"HC3 p={species_fit.pvalues['gc_content']:.3e}"
    )

    temperature = pro.dropna(
        subset=["box_excess", "gc_content", "rRNA16S_genes", "genome_size", "optimum_tmp"]
    ).copy()
    temperature["log_rrna"] = np.log10(temperature["rRNA16S_genes"])
    temperature["log_gsize"] = np.log10(temperature["genome_size"])
    base_temperature_terms = ["gc_content", "log_rrna", "log_gsize", "C(domain)", "optimum_tmp"]
    temperature_fit, temperature_delta = drop_one_r2(temperature, "box_excess", base_temperature_terms)
    interaction = smf.ols(
        "box_excess ~ gc_content * optimum_tmp + log_rrna + log_gsize + C(domain)",
        data=temperature,
    ).fit(cov_type="HC3")

    print("\nS2 CONDITIONAL TEMPERATURE MODEL")
    report_model(
        "OLS",
        temperature_fit,
        ["gc_content", "optimum_tmp", "log_rrna", "log_gsize", "C(domain)[T.bacteria]"],
    )
    print(f"temperature Delta-R2={temperature_delta['optimum_tmp']:.4f}")
    interaction_ci = interaction.conf_int().loc["gc_content:optimum_tmp"]
    print(
        f"GC x temperature={interaction.params['gc_content:optimum_tmp']:+.4f} "
        f"95%CI=[{interaction_ci.iloc[0]:+.4f},{interaction_ci.iloc[1]:+.4f}] "
        f"HC3 p={interaction.pvalues['gc_content:optimum_tmp']:.3e}"
    )
    for domain, subset in temperature.groupby("domain"):
        fit = smf.ols(
            "box_excess ~ gc_content + optimum_tmp + log_rrna + log_gsize", data=subset
        ).fit(cov_type="HC3")
        report_model(domain, fit, ["gc_content", "optimum_tmp"])

    print("\nS3 DOMAIN-APPROPRIATE A34 SUBSTRATES")
    for domain, subset in df.groupby("domain"):
        unrestricted = subset["frac_A34"].dropna()
        restricted = subset["adat_a34_fraction"].dropna()
        any_relevant = subset["adat_a34_any"].mean()
        print(
            f"{domain}: n={len(subset)} unrestricted_A34_mean={unrestricted.mean():.3f} "
            f"relevant_substrate_fraction_mean={restricted.mean() if len(restricted) else float('nan'):.3f} "
            f"any_relevant_A34={any_relevant:.3f}"
        )

    model_data_for_phylo = pro.copy()
    model_data_for_phylo["log_rrna"] = np.log10(model_data_for_phylo["rRNA16S_genes"])
    model_data_for_phylo["log_gsize"] = np.log10(model_data_for_phylo["genome_size"])
    print("\nS4 PGLS PRIMARY: TAXONOMY TOPOLOGY WITH GRAFEN LENGTHS")
    pgls_suite(model_data_for_phylo, "scale_tree.nwk", True)
    print("\nS5 PGLS SENSITIVITY: RAW MOLECULAR BRANCH LENGTHS")
    pgls_suite(model_data_for_phylo, "scale_tree_molecular.nwk", False)

    print("\nS6 MASTER-TABLE COMPLETENESS")
    print(master.groupby("domain")[["madin_match", "multivariate_complete", "temperature_complete", "molecular_tree", "grafen_tree"]].sum().to_string())


if __name__ == "__main__":
    main()

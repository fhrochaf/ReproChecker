"""Draw a stratified random ground-truth sample of included papers, a second-reviewer subsample of it, and report
the agreement between the reviewers and with the pipeline.

Works on a run's masterlist (`scopus_search.csv`). The population is every paper whose effective screening
decision (the human correction when one is filled in) is the include label.

Design (stratified random sampling, Cochran 1977):
  1. stratify  Every included paper is put in one stratum by a fixed rule applied to its full text, before
               any assessment: LINKED if the text contains a link to a code or data repository (the hosts in
               REPOSITORY_HOSTS, searched with all whitespace removed, since PDF text often breaks URLs),
               UNLINKED otherwise. Papers whose text cannot be read are NO_TEXT and stay out of the
               population. The rule never looks at a pipeline result.
  2. draw      A fixed number of papers is drawn at random (seeded) within each stratum, 37 + 37 by
               default. The linked stratum is oversampled on purpose: it holds most reproducible papers.
  3. draw-second
               A random subsample (own seed) of the sampled papers is drawn within each stratum, 20 + 20 by
               default, for a second reviewer who labels it independently.
  4. report    If a second sample is drawn, the reviewers' agreement on it: per stratum and weighted, with
               Cohen's kappa and Gwet's AC1 (weighted, stratified bootstrap interval).
               After the reviewer has labelled the sample (without seeing the pipeline's verdicts), the pipeline's
               agreement is reported per stratum (Wilson interval with finite population correction) and
               for the whole population, weighted by stratum size (W_h = N_h / N), with the stratified
               variance. The weighted share of each status in the population is reported too.

Columns written to the masterlist:
    GT_Stratum            LINKED, UNLINKED or NO_TEXT (included papers only)
    GT_Stratum_Evidence   the repository hosts found in the text (empty for UNLINKED)
    GT_Sample             SAMPLED for the drawn papers
    GT_Reviewed_Status    left empty; the reviewer writes the status (a label of ReproducibilityVerdict.status)
    GT_Second_Sample      SAMPLED for the papers of the second review (written by draw-second)
    GT_Second_Reviewed_Status
                          left empty; the second reviewer writes the status

The reviewer's status goes in its own column, not in User_Reproducibility_Status: that column overrides the
pipeline's verdict, which would hide the disagreements the sample is meant to measure. The second reviewer must
not see the first reviewer's status or the pipeline's verdict, and both statuses stay as first written (record any
consensus label elsewhere).

Usage:
    uv run python scripts/sample_ground_truth.py stratify runs/<run> [--pdf-dir publications]
    uv run python scripts/sample_ground_truth.py draw runs/<run> [--n-per-stratum 37] [--seed 42] [--dry-run] [--reset]
    uv run python scripts/sample_ground_truth.py draw-second runs/<run> [--n-per-stratum 20] [--seed 43] [--dry-run] [--reset]
    uv run python scripts/sample_ground_truth.py report runs/<run> [--against runs/<assessed run>]

`--against` reads the pipeline's verdicts from another run's masterlist (matched by EID), e.g. a run made
of the sampled papers only. Running `draw` or `draw-second` again without --reset keeps the existing sample, so
the draws stay reproducible. `draw --reset` clears both samples and their reviews; `draw-second --reset` clears
the second sample and its reviews only.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from reprochecker.definitions import load_definitions
from reprochecker.masterlist import effective_value, read_masterlist, write_masterlist
from reprochecker.runs import Run
from reprochecker.stages.fulltext import extract_text

STRATUM_COLUMN = "GT_Stratum"
EVIDENCE_COLUMN = "GT_Stratum_Evidence"
SAMPLE_COLUMN = "GT_Sample"
REVIEW_COLUMN = "GT_Reviewed_Status"
SECOND_SAMPLE_COLUMN = "GT_Second_Sample"
SECOND_REVIEW_COLUMN = "GT_Second_Reviewed_Status"
SAMPLED = "SAMPLED"
LINKED, UNLINKED, NO_TEXT = "LINKED", "UNLINKED", "NO_TEXT"
STRATA = (LINKED, UNLINKED)

# Hosts of code and data repositories. Fixed before the draw; changing it changes the strata.
REPOSITORY_HOSTS = [
    "github.com", "gitlab.com", "bitbucket.org", "zenodo", "figshare", "huggingface.co", "code.earthengine",
    "osf.io", "mendeley.com/datasets", "data.mendeley.com", "pangaea.de", "kaggle.com", "dryad", "dataverse",
]
HOST_RE = re.compile("|".join(re.escape(h) for h in REPOSITORY_HOSTS), re.I)

SEED = 42
N_PER_STRATUM = 37
SECOND_SEED = 43
N_SECOND_PER_STRATUM = 20
EXPECTED_AGREEMENT = 0.9  # planning value for the margin printed by draw-second
BOOTSTRAP_REPLICATES = 5000
Z_SCORES = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}


# ---------------------------------------------------------------- statistics
def wilson_interval_fpc(successes: int, n: int, population: int, confidence: float) -> tuple[float, float, float]:
    """Wilson score interval for a proportion, half-width reduced by the finite population correction."""
    z = Z_SCORES[confidence]
    p_hat = successes / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    half = (z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))) / denom
    half *= math.sqrt((population - n) / (population - 1)) if population > n else 0.0
    return center, max(0.0, center - half), min(1.0, center + half)


def margin(n: int, population: int, confidence: float, proportion: float = 0.5) -> float:
    """Expected half-width of the interval for a proportion, with finite population correction."""
    z = Z_SCORES[confidence]
    fpc = math.sqrt((population - n) / (population - 1)) if population > 1 else 0.0
    return z * math.sqrt(proportion * (1 - proportion) / n) * fpc


def stratified_estimate(parts: list[tuple[int, int, int]], confidence: float) -> tuple[float, float, float]:
    """Weighted proportion over strata, from (successes, n, N) per stratum, with a normal interval."""
    total = sum(N for _, _, N in parts)
    p = sum((N / total) * (s / n) for s, n, N in parts if n)
    var = sum((N / total) ** 2 * (1 - n / N) * (s / n) * (1 - s / n) / (n - 1) for s, n, N in parts if n > 1)
    half = Z_SCORES[confidence] * math.sqrt(var)
    return p, max(0.0, p - half), min(1.0, p + half)


def agreement_coefficients(first: np.ndarray, second: np.ndarray, weights: np.ndarray, k: int) -> tuple[float, float]:
    """Cohen's kappa and Gwet's AC1 of two reviewers' label codes (0..k-1), with a weight per paper."""
    table = np.zeros((k, k))
    np.add.at(table, (first, second), weights / weights.sum())
    observed = np.trace(table)
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    chance_kappa = rows @ cols
    mean = (rows + cols) / 2
    chance_ac1 = (mean * (1 - mean)).sum() / (k - 1)
    # kappa is undefined when both reviewers use a single label throughout
    kappa = (observed - chance_kappa) / (1 - chance_kappa) if chance_kappa < 1 - 1e-12 else float("nan")
    return float(kappa), float((observed - chance_ac1) / (1 - chance_ac1))


def bootstrap_intervals(first: np.ndarray, second: np.ndarray, weights: np.ndarray, strata: np.ndarray, k: int,
                        confidence: float) -> list[tuple[float, float]]:
    """Percentile intervals of (kappa, AC1), resampling papers within each stratum (seeded, no FPC)."""
    rng = np.random.default_rng(SECOND_SEED)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    values = []
    for _ in range(BOOTSTRAP_REPLICATES):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        values.append(agreement_coefficients(first[i], second[i], weights[i], k))
    tail = 100 * (1 - confidence) / 2
    low, high = np.nanpercentile(np.array(values), [tail, 100 - tail], axis=0)
    return [(float(low[j]), float(high[j])) for j in range(2)]


# ---------------------------------------------------------------- masterlist helpers
def included_mask(df: pd.DataFrame, include_label: str) -> pd.Series:
    return df.apply(lambda r: effective_value(r, "Screening_Decision").strip() == include_label, axis=1)


def ensure_columns(df: pd.DataFrame, columns=(STRATUM_COLUMN, EVIDENCE_COLUMN, SAMPLE_COLUMN, REVIEW_COLUMN)) -> None:
    for col in columns:
        if col not in df.columns:
            df[col] = ""


def pdf_dir_of(run: Run, given: str | None) -> Path:
    if given:
        return Path(given)
    configured = (run.config.fulltext.pdf_dir or "").strip().strip('"')
    return run.resolve(configured) if configured else run.root / "pdfs"


def repository_hosts(text: str) -> list[str]:
    """The repository hosts linked in a full text (whitespace removed first: PDF text breaks URLs)."""
    compact = re.sub(r"\s+", "", text)
    return sorted({m.group(0).lower() for m in HOST_RE.finditer(compact)})


# ---------------------------------------------------------------- steps
def stratify(df: pd.DataFrame, include_label: str, pdf_dir: Path) -> None:
    ensure_columns(df)
    inc = included_mask(df, include_label)
    before = df[STRATUM_COLUMN].copy()
    df.loc[~inc, [STRATUM_COLUMN, EVIDENCE_COLUMN]] = ""
    for i, row in df[inc].iterrows():
        name = str(row.get("Fulltext_File", "") or "").strip() or f"{str(row['EID']).strip()}.pdf"
        path = pdf_dir / name
        try:
            hosts = repository_hosts(extract_text(path)) if path.exists() else None
        except Exception:  # noqa: BLE001 - an unreadable PDF is reported, not fatal
            hosts = None
        if hosts is None:
            df.at[i, STRATUM_COLUMN], df.at[i, EVIDENCE_COLUMN] = NO_TEXT, ""
        else:
            df.at[i, STRATUM_COLUMN] = LINKED if hosts else UNLINKED
            df.at[i, EVIDENCE_COLUMN] = "; ".join(hosts)
    counts = df.loc[inc, STRATUM_COLUMN].value_counts()
    print(f"Included papers: {int(inc.sum())}. " + ", ".join(f"{s}: {int(counts.get(s, 0))}" for s in (*STRATA, NO_TEXT)))
    if counts.get(NO_TEXT, 0):
        print(f"  {NO_TEXT} papers stay out of the population; add their full text to {pdf_dir} and stratify again.")
    changed = (df[SAMPLE_COLUMN] == SAMPLED) & (before != df[STRATUM_COLUMN]) & (before != "")
    if changed.any():
        print(f"  {int(changed.sum())} sampled papers changed stratum since the draw; consider `draw --reset`.")


def draw(df: pd.DataFrame, include_label: str, a) -> bool:
    ensure_columns(df)
    if a.reset:
        df[SAMPLE_COLUMN] = ""
        df[REVIEW_COLUMN] = ""
        for col in (SECOND_SAMPLE_COLUMN, SECOND_REVIEW_COLUMN):
            if col in df.columns:
                df[col] = ""
    pop = df[included_mask(df, include_label) & df[STRATUM_COLUMN].isin(STRATA)]
    if pop.empty:
        raise SystemExit("No stratified included papers; run `stratify` first.")
    per_stratum = a.n_per_stratum or N_PER_STRATUM
    seed = SEED if a.seed is None else a.seed
    sizes = {LINKED: a.n_linked or per_stratum, UNLINKED: a.n_unlinked or per_stratum}
    for s in STRATA:
        N, n = int((pop[STRATUM_COLUMN] == s).sum()), min(sizes[s], int((pop[STRATUM_COLUMN] == s).sum()))
        sizes[s] = n
        print(f"{s}: population {N}, sample {n}, expected margin ±{margin(n, N, a.confidence):.1%} "
              f"({a.confidence:.0%}, worst case p = 0.5)")
    if (df[SAMPLE_COLUMN] == SAMPLED).any():
        print(f"A sample of {int((df[SAMPLE_COLUMN] == SAMPLED).sum())} papers is already drawn; keeping it "
              "(use --reset to draw again).")
        return a.reset
    if a.dry_run:
        return False
    for s in STRATA:
        stratum = pop[pop[STRATUM_COLUMN] == s]
        df.loc[stratum.sample(n=sizes[s], random_state=seed).index, SAMPLE_COLUMN] = SAMPLED
    print(f"Drew {sum(sizes.values())} papers (seed {seed}). Write each paper's status in {REVIEW_COLUMN}, "
          "without looking at the pipeline's verdict.")
    return True


def draw_second(df: pd.DataFrame, include_label: str, a) -> bool:
    ensure_columns(df)
    ensure_columns(df, (SECOND_SAMPLE_COLUMN, SECOND_REVIEW_COLUMN))
    if a.reset:
        df[SECOND_SAMPLE_COLUMN] = ""
        df[SECOND_REVIEW_COLUMN] = ""
    pop = df[included_mask(df, include_label) & df[STRATUM_COLUMN].isin(STRATA)]
    first = pop[pop[SAMPLE_COLUMN] == SAMPLED]
    if first.empty:
        raise SystemExit("No sample drawn yet; run `draw` first.")
    if (df[SECOND_SAMPLE_COLUMN] == SAMPLED).any():
        print(f"A second sample of {int((df[SECOND_SAMPLE_COLUMN] == SAMPLED).sum())} papers is already drawn; "
              "keeping it (use --reset to draw again).")
        return False
    per_stratum = a.n_per_stratum or N_SECOND_PER_STRATUM
    seed = SECOND_SEED if a.seed is None else a.seed
    sizes = {LINKED: a.n_linked or per_stratum, UNLINKED: a.n_unlinked or per_stratum}
    for s in STRATA:
        N = int((pop[STRATUM_COLUMN] == s).sum())
        available = int((first[STRATUM_COLUMN] == s).sum())
        sizes[s] = n = min(sizes[s], available)
        if n:
            print(f"{s}: first sample {available}, second sample {n}, expected margin of the agreement "
                  f"±{margin(n, N, a.confidence, EXPECTED_AGREEMENT):.1%} if it is {EXPECTED_AGREEMENT:.0%}, "
                  f"±{margin(n, N, a.confidence):.1%} worst case ({a.confidence:.0%}, population {N})")
    if a.dry_run:
        return False
    for s in STRATA:
        # sorted by EID, so the draw does not depend on the row order of the masterlist
        stratum = first[first[STRATUM_COLUMN] == s].sort_values("EID")
        df.loc[stratum.sample(n=sizes[s], random_state=seed).index, SECOND_SAMPLE_COLUMN] = SAMPLED
    print(f"Drew {sum(sizes.values())} papers for the second review (seed {seed}). Write each paper's status in "
          f"{SECOND_REVIEW_COLUMN}, without looking at {REVIEW_COLUMN} or the pipeline's verdict.")
    return True


def print_confusion(rows: pd.Series, cols: pd.Series, labels: list[str]) -> None:
    width = max(len(lab) for lab in labels) + 2
    print("  " + "".join(f"{lab:>{width}}" for lab in ["", *labels]))
    for r in labels:
        print("  " + f"{r:>{width}}" + "".join(f"{int(((rows == r) & (cols == c)).sum()):>{width}}" for c in labels))


def reviewer_report(pop: pd.DataFrame, labels: list[str], confidence: float) -> None:
    """Agreement between the two reviewers on the second sample, estimated for the whole population."""
    sample = pop[(pop[SAMPLE_COLUMN] == SAMPLED) & (pop[SECOND_SAMPLE_COLUMN] == SAMPLED)].copy()
    if sample.empty:
        return
    sample["first"] = sample[REVIEW_COLUMN].str.strip().str.upper()
    sample["second"] = sample[SECOND_REVIEW_COLUMN].str.strip().str.upper()
    bad = sample[(sample["second"] != "") & ~sample["second"].isin(labels)]
    if len(bad):
        print(f"{len(bad)} rows have an unrecognised {SECOND_REVIEW_COLUMN} (expected one of {', '.join(labels)}).")
    done = sample[sample["first"].isin(labels) & sample["second"].isin(labels)].copy()
    print(f"Reviewer agreement: {len(done)} of {len(sample)} second-sample papers have both statuses.")
    if done.empty:
        return

    parts, complete = [], True
    done["weight"] = 0.0
    for s in STRATA:
        N = int((pop[STRATUM_COLUMN] == s).sum())
        d = done[done[STRATUM_COLUMN] == s]
        agreed = int((d["first"] == d["second"]).sum())
        parts.append((agreed, len(d), N))
        complete &= N == 0 or len(d) > 1
        if len(d):
            done.loc[d.index, "weight"] = N / len(pop) / len(d)
            _, low, high = wilson_interval_fpc(agreed, len(d), N, confidence)
            print(f"{s}: agreement {agreed}/{len(d)} = {agreed / len(d):.1%}; Wilson {confidence:.0%} CI (FPC) "
                  f"{low:.1%} - {high:.1%} (population {N})")
    if complete:
        p, low, high = stratified_estimate(parts, confidence)
        print(f"Population (weighted by stratum size): agreement {p:.1%}; {confidence:.0%} CI {low:.1%} - {high:.1%}")
        code = {lab: j for j, lab in enumerate(labels)}
        first, second = done["first"].map(code).to_numpy(), done["second"].map(code).to_numpy()
        weights, strata = done["weight"].to_numpy(), done[STRATUM_COLUMN].to_numpy(dtype=str)
        estimates = agreement_coefficients(first, second, weights, len(labels))
        intervals = bootstrap_intervals(first, second, weights, strata, len(labels), confidence)
        for name, value, (low, high) in zip(("Cohen's kappa", "Gwet's AC1"), estimates, intervals):
            print(f"  {name}: {value:.2f}; bootstrap {confidence:.0%} CI {low:.2f} - {high:.2f}")
        if (done["first"] == done["second"]).all():
            print("  No disagreements: the weighted and bootstrap intervals have zero width and understate the "
                  "uncertainty; quote the per-stratum Wilson intervals.")
    else:
        print("Weighted estimates need at least two papers with both statuses in every stratum.")

    print("Confusion matrix (rows: first reviewer, columns: second reviewer; sample counts, not weighted):")
    print_confusion(done["first"], done["second"], labels)
    for _, r in done[done["first"] != done["second"]].iterrows():
        print(f"  DISAGREED [{r[STRATUM_COLUMN]}] {r['EID']}: first {r['first']}, second {r['second']}  "
              f"{str(r['Title'])[:70]}")


def report(df: pd.DataFrame, include_label: str, labels: list[str], against: pd.DataFrame | None,
           confidence: float) -> None:
    ensure_columns(df)
    pop = df[included_mask(df, include_label) & df[STRATUM_COLUMN].isin(STRATA)]
    sample = pop[pop[SAMPLE_COLUMN] == SAMPLED].copy()
    if sample.empty:
        print("No sample drawn yet.")
        return
    if SECOND_SAMPLE_COLUMN in df.columns and (pop[SECOND_SAMPLE_COLUMN] == SAMPLED).any():
        ensure_columns(df, (SECOND_REVIEW_COLUMN,))
        reviewer_report(df.loc[pop.index], labels, confidence)
        print("\nPipeline agreement with the first reviewer:")
    sample["truth"] = sample[REVIEW_COLUMN].str.strip().str.upper()
    source = against if against is not None else df
    verdicts = {str(r["EID"]).strip(): effective_value(r, "Reproducibility_Status").strip().upper()
                for _, r in source.iterrows()}
    sample["pipeline"] = sample["EID"].astype(str).str.strip().map(verdicts).fillna("")
    bad = sample[(sample["truth"] != "") & ~sample["truth"].isin(labels)]
    if len(bad):
        print(f"{len(bad)} rows have an unrecognised {REVIEW_COLUMN} (expected one of {', '.join(labels)}).")
    done = sample[sample["truth"].isin(labels)]
    print(f"Reviewed {len(done)} of {len(sample)} sampled papers; "
          f"{int((done['pipeline'] == '').sum())} of them have no pipeline verdict yet.")
    done = done[done["pipeline"] != ""]
    if done.empty:
        return

    parts, shares = [], {lab: [] for lab in labels}
    for s in STRATA:
        N = int((pop[STRATUM_COLUMN] == s).sum())
        d = done[done[STRATUM_COLUMN] == s]
        agreed = int((d["truth"] == d["pipeline"]).sum())
        parts.append((agreed, len(d), N))
        for lab in labels:
            shares[lab].append((int((d["truth"] == lab).sum()), len(d), N))
        if len(d):
            _, low, high = wilson_interval_fpc(agreed, len(d), N, confidence)
            print(f"{s}: agreement {agreed}/{len(d)} = {agreed / len(d):.1%}; Wilson {confidence:.0%} CI (FPC) "
                  f"{low:.1%} - {high:.1%} (population {N})")
    p, low, high = stratified_estimate(parts, confidence)
    print(f"Population (weighted by stratum size): agreement {p:.1%}; {confidence:.0%} CI {low:.1%} - {high:.1%}")
    print("Estimated share of each status in the population (reviewer's labels, weighted):")
    for lab in labels:
        sp, sl, sh = stratified_estimate(shares[lab], confidence)
        print(f"  {lab}: {sp:.1%} ({sl:.1%} - {sh:.1%})")

    print("Confusion matrix (rows: reviewer, columns: pipeline; sample counts, not weighted):")
    print_confusion(done["truth"], done["pipeline"], labels)
    for _, r in done[done["truth"] != done["pipeline"]].iterrows():
        print(f"  DISAGREED [{r[STRATUM_COLUMN]}] {r['EID']}: reviewer {r['truth']}, pipeline {r['pipeline']}  "
              f"{str(r['Title'])[:70]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["stratify", "draw", "draw-second", "report"])
    p.add_argument("run", help="run directory (or run name under the runs directory)")
    p.add_argument("--pdf-dir", help="stratify: directory with the full texts (default: the run's)")
    p.add_argument("--n-per-stratum", type=int,
                   help=f"draw / draw-second: sample size per stratum (default {N_PER_STRATUM} / {N_SECOND_PER_STRATUM})")
    p.add_argument("--n-linked", type=int,
                   help="draw / draw-second: sample size of the LINKED stratum (overrides --n-per-stratum)")
    p.add_argument("--n-unlinked", type=int,
                   help="draw / draw-second: sample size of the UNLINKED stratum (overrides --n-per-stratum)")
    p.add_argument("--seed", type=int, help=f"draw / draw-second: random seed (default {SEED} / {SECOND_SEED})")
    p.add_argument("--confidence", type=float, default=0.95, choices=sorted(Z_SCORES))
    p.add_argument("--reset", action="store_true",
                   help="draw: clear both samples and their reviews, then draw again; "
                        "draw-second: the same for the second sample only")
    p.add_argument("--dry-run", action="store_true",
                   help="draw / draw-second: print the sizes and margins without writing")
    p.add_argument("--against", help="report: run whose masterlist holds the pipeline's verdicts (default: this run)")
    a = p.parse_args()

    run = Run.open(a.run)
    defs = load_definitions(run.definitions_path)
    include_label = defs.labels("ScreeningResult.decision")[0]
    df = read_masterlist(run.scopus_csv)
    if "Screening_Decision" not in df.columns:
        raise SystemExit(f"{run.scopus_csv.name} has no Screening_Decision column; run the screening first.")

    if a.step == "report":
        against = read_masterlist(Run.open(a.against).scopus_csv) if a.against else None
        report(df, include_label, defs.labels("ReproducibilityVerdict.status"), against, a.confidence)
        return
    if run.is_busy():
        raise SystemExit("The run is busy (a step is running); try again when it has stopped.")
    if a.step == "stratify":
        stratify(df, include_label, pdf_dir_of(run, a.pdf_dir))
        write = True
    else:
        write = (draw if a.step == "draw" else draw_second)(df, include_label, a)
    if write:
        write_masterlist(df, run.scopus_csv)
        print(f"Wrote {run.scopus_csv.name}")


if __name__ == "__main__":
    main()

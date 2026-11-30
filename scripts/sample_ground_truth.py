"""Draw a stratified random ground-truth sample of included papers, and report the pipeline's agreement with it.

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
  3. report    After the reviewer has labelled the sample (without seeing the pipeline's verdicts), the
               agreement is reported per stratum (Wilson interval with finite population correction) and
               for the whole population, weighted by stratum size (W_h = N_h / N), with the stratified
               variance. The weighted share of each status in the population is reported too.

Columns written to the masterlist:
    GT_Stratum            LINKED, UNLINKED or NO_TEXT (included papers only)
    GT_Stratum_Evidence   the repository hosts found in the text (empty for UNLINKED)
    GT_Sample             SAMPLED for the drawn papers
    GT_Reviewed_Status    left empty; the reviewer writes the status (a label of ReproducibilityVerdict.status)

The reviewer's status goes in its own column, not in User_Reproducibility_Status: that column overrides the
pipeline's verdict, which would hide the disagreements the sample is meant to measure.

Usage:
    uv run python scripts/sample_ground_truth.py stratify runs/<run> [--pdf-dir publications]
    uv run python scripts/sample_ground_truth.py draw runs/<run> [--n-per-stratum 37] [--seed 42] [--dry-run] [--reset]
    uv run python scripts/sample_ground_truth.py report runs/<run> [--against runs/<assessed run>]

`--against` reads the pipeline's verdicts from another run's masterlist (matched by EID), e.g. a run made
of the sampled papers only. Running `draw` again without --reset keeps the existing sample, so the draw
stays reproducible.
"""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd

from reprochecker.definitions import load_definitions
from reprochecker.masterlist import effective_value, read_masterlist, write_masterlist
from reprochecker.runs import Run
from reprochecker.stages.fulltext import extract_text

STRATUM_COLUMN = "GT_Stratum"
EVIDENCE_COLUMN = "GT_Stratum_Evidence"
SAMPLE_COLUMN = "GT_Sample"
REVIEW_COLUMN = "GT_Reviewed_Status"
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


# ---------------------------------------------------------------- masterlist helpers
def included_mask(df: pd.DataFrame, include_label: str) -> pd.Series:
    return df.apply(lambda r: effective_value(r, "Screening_Decision").strip() == include_label, axis=1)


def ensure_columns(df: pd.DataFrame) -> None:
    for col in (STRATUM_COLUMN, EVIDENCE_COLUMN, SAMPLE_COLUMN, REVIEW_COLUMN):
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
    pop = df[included_mask(df, include_label) & df[STRATUM_COLUMN].isin(STRATA)]
    if pop.empty:
        raise SystemExit("No stratified included papers; run `stratify` first.")
    sizes = {LINKED: a.n_linked or a.n_per_stratum, UNLINKED: a.n_unlinked or a.n_per_stratum}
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
        df.loc[stratum.sample(n=sizes[s], random_state=a.seed).index, SAMPLE_COLUMN] = SAMPLED
    print(f"Drew {sum(sizes.values())} papers (seed {a.seed}). Write each paper's status in {REVIEW_COLUMN}, "
          "without looking at the pipeline's verdict.")
    return True


def report(df: pd.DataFrame, include_label: str, labels: list[str], against: pd.DataFrame | None,
           confidence: float) -> None:
    ensure_columns(df)
    pop = df[included_mask(df, include_label) & df[STRATUM_COLUMN].isin(STRATA)]
    sample = pop[pop[SAMPLE_COLUMN] == SAMPLED].copy()
    if sample.empty:
        print("No sample drawn yet.")
        return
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
    print("  " + "".join(f"{lab:>10}" for lab in ["", *labels]))
    for t in labels:
        print("  " + f"{t:>10}" + "".join(f"{int(((done['truth'] == t) & (done['pipeline'] == q)).sum()):>10}"
                                         for q in labels))
    for _, r in done[done["truth"] != done["pipeline"]].iterrows():
        print(f"  DISAGREED [{r[STRATUM_COLUMN]}] {r['EID']}: reviewer {r['truth']}, pipeline {r['pipeline']}  "
              f"{str(r['Title'])[:70]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["stratify", "draw", "report"])
    p.add_argument("run", help="run directory (or run name under the runs directory)")
    p.add_argument("--pdf-dir", help="stratify: directory with the full texts (default: the run's)")
    p.add_argument("--n-per-stratum", type=int, default=N_PER_STRATUM)
    p.add_argument("--n-linked", type=int, help="draw: sample size of the LINKED stratum (overrides --n-per-stratum)")
    p.add_argument("--n-unlinked", type=int, help="draw: sample size of the UNLINKED stratum (overrides --n-per-stratum)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--confidence", type=float, default=0.95, choices=sorted(Z_SCORES))
    p.add_argument("--reset", action="store_true", help="draw: clear the existing sample and reviews, then draw again")
    p.add_argument("--dry-run", action="store_true", help="draw: print the sizes and margins without writing")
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
        write = draw(df, include_label, a)
    if write:
        write_masterlist(df, run.scopus_csv)
        print(f"Wrote {run.scopus_csv.name}")


if __name__ == "__main__":
    main()

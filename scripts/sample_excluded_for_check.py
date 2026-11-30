"""Flag a random sample of screened-out papers for a manual check, and report the result.

Works on a run's masterlist (`scopus_search.csv`). The sample size follows
Cochran's formula with finite population correction, so the agreement rate
measured on the sample generalises to all excluded papers.

Columns written to the masterlist:
    Screening_Check         RANDOMLY_CHECKED for the sampled papers
    Screening_Check_Review  left empty; the reviewer writes AGREED or DISAGREED

When the reviewer disagrees, they also set `User_Screening_Decision` to the
include label, which the pipeline then uses instead of its own decision.

Usage:
    uv run python scripts/sample_excluded_for_check.py runs/<run>             # draw and flag the sample
    uv run python scripts/sample_excluded_for_check.py runs/<run> --dry-run   # only print the sample size
    uv run python scripts/sample_excluded_for_check.py runs/<run> --report    # agreement rate with Wilson CI
    Options: --confidence 0.95 --margin-error 0.05 --proportion 0.5 --seed 42 --reset

Running it again without --reset keeps the existing sample, so the draw stays
reproducible. Use --reset after the screening has been rerun, to draw a new
sample from the new set of excluded papers.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from reprochecker.definitions import load_definitions
from reprochecker.masterlist import effective_value, read_masterlist, write_masterlist
from reprochecker.runs import Run

DECISION_COLUMN = "Screening_Decision"
FLAG_COLUMN = "Screening_Check"
FLAG_VALUE = "RANDOMLY_CHECKED"
REVIEW_COLUMN = "Screening_Check_Review"
AGREED, DISAGREED = "AGREED", "DISAGREED"

SEED = 42
Z_SCORES = {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}


def cochran_sample_size(population: int, confidence: float, margin_error: float, proportion: float) -> int:
    """Cochran's formula with finite population correction."""
    z = Z_SCORES[confidence]
    n0 = (z**2 * proportion * (1 - proportion)) / margin_error**2
    n = n0 / (1 + (n0 - 1) / population)
    return min(population, math.ceil(n))


def wilson_interval_fpc(successes: int, n: int, population: int, confidence: float) -> tuple[float, float, float]:
    """Wilson score interval for a proportion, half-width reduced by the finite population correction."""
    z = Z_SCORES[confidence]
    p_hat = successes / n
    denom = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denom
    half = (z * math.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2))) / denom
    half *= math.sqrt((population - n) / (population - 1)) if population > n else 0.0
    return center, max(0.0, center - half), min(1.0, center + half)


def excluded_mask(df: pd.DataFrame, include_label: str) -> pd.Series:
    decision = df.apply(lambda r: effective_value(r, DECISION_COLUMN).strip(), axis=1)
    return (decision != "") & (decision != include_label)


def pipeline_excluded_mask(df: pd.DataFrame, include_label: str) -> pd.Series:
    """Excluded by the screener itself, ignoring human overrides (the population that was sampled)."""
    decision = df[DECISION_COLUMN].str.strip()
    return (decision != "") & (decision != include_label)


def draw(df: pd.DataFrame, include_label: str, a) -> pd.DataFrame | None:
    for col in (FLAG_COLUMN, REVIEW_COLUMN):
        if col not in df.columns:
            df[col] = ""
    if a.reset:
        df[FLAG_COLUMN] = ""
        df[REVIEW_COLUMN] = ""

    excluded = df[pipeline_excluded_mask(df, include_label)]
    n = cochran_sample_size(len(excluded), a.confidence, a.margin_error, a.proportion)
    print(f"Excluded by the screener: {len(excluded)} of {len(df)}; sample size {n} "
          f"(confidence {a.confidence}, margin of error {a.margin_error}, p {a.proportion})")

    flagged = df[FLAG_COLUMN] == FLAG_VALUE
    if flagged.any():
        stale = flagged & ~pipeline_excluded_mask(df, include_label)
        print(f"A sample of {int(flagged.sum())} papers is already flagged; keeping it (use --reset to redraw).")
        if stale.any():
            print(f"  {int(stale.sum())} flagged papers are no longer excluded by the screener; "
                  "the screening has changed since the draw, consider --reset.")
        return None
    if a.dry_run:
        return None

    sampled = excluded.sample(n=n, random_state=a.seed).index
    df.loc[sampled, FLAG_COLUMN] = FLAG_VALUE
    print(f"Flagged {n} papers as {FLAG_COLUMN}={FLAG_VALUE}. Write {AGREED} or {DISAGREED} in {REVIEW_COLUMN}; "
          f"for {DISAGREED}, also set User_{DECISION_COLUMN}={include_label}.")
    return df


def report(df: pd.DataFrame, include_label: str, confidence: float) -> None:
    if FLAG_COLUMN not in df.columns or not (df[FLAG_COLUMN] == FLAG_VALUE).any():
        print("No sample flagged yet.")
        return
    flagged = df[df[FLAG_COLUMN] == FLAG_VALUE]
    review = flagged[REVIEW_COLUMN].str.strip().str.upper()
    done = review.isin([AGREED, DISAGREED])
    other = flagged[(review != "") & ~done]
    population = int(pipeline_excluded_mask(df, include_label).sum())
    print(f"Reviewed {int(done.sum())} of {len(flagged)} flagged papers (population {population}).")
    if len(other):
        print(f"  {len(other)} rows have an unrecognised {REVIEW_COLUMN} value (expected {AGREED}/{DISAGREED}).")
    if not done.any():
        return
    agreed = int((review == AGREED).sum())
    n = int(done.sum())
    center, low, high = wilson_interval_fpc(agreed, n, population, confidence)
    print(f"Agreement {agreed}/{n} = {agreed / n:.1%}; Wilson {confidence:.0%} CI (FPC) {low:.1%} - {high:.1%}")
    miss = population * (1 - agreed / n)
    print(f"Estimated in-scope papers among all excluded: about {miss:.0f} "
          f"({population * (1 - high):.0f} - {population * (1 - low):.0f})")
    for _, r in flagged[review == DISAGREED].iterrows():
        print(f"  DISAGREED: {r['EID']}  {r['Title'][:90]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", help="run directory (or run name under the runs directory)")
    p.add_argument("--confidence", type=float, default=0.95, choices=sorted(Z_SCORES))
    p.add_argument("--margin-error", type=float, default=0.05)
    p.add_argument("--proportion", type=float, default=0.5, help="expected proportion; 0.5 gives the largest sample")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--reset", action="store_true", help="clear the existing sample and reviews, then draw again")
    p.add_argument("--dry-run", action="store_true", help="print the sample size without writing")
    p.add_argument("--report", action="store_true", help="report the agreement on the reviewed sample")
    a = p.parse_args()

    run = Run.open(a.run)
    include_label = load_definitions(run.definitions_path).labels("ScreeningResult.decision")[0]
    df = read_masterlist(run.scopus_csv)
    if DECISION_COLUMN not in df.columns:
        raise SystemExit(f"{run.scopus_csv.name} has no {DECISION_COLUMN} column; run the screening first.")

    if a.report:
        report(df, include_label, a.confidence)
        return
    if run.is_busy():
        raise SystemExit("The run is busy (a step is running); try again when it has stopped.")
    out = draw(df, include_label, a)
    if out is not None or (a.reset and not a.dry_run):
        write_masterlist(df, run.scopus_csv)
        print(f"Wrote {run.scopus_csv.name}")


if __name__ == "__main__":
    main()

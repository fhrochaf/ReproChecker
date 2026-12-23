"""Stages 3-8. They work on the masterlist (`scopus_search.csv`) and add columns to it.

Columns written (a user correction goes in `User_<column>`, which wins):
    screen_abstracts   Screening_Decision, Screening_Reason
    acquire_fulltext   Fulltext_File (<EID>.pdf or <EID>.txt in the publications directory), Fulltext_Source
    analyze_papers     Datasets (JSON list), Methods (JSON list), Analysis_Notes
                       (each pass's own output: analysis_passes.jsonl at the run root)
    check_links        Landing_Page (JSON), Paper_Links (JSON list: the links to code and data the text gives), Link_Checks
                       (JSON list: every checked link, once; each dataset's links and the paper's other links
                       are read from it by `link_views`)
    research_datasets  Dataset_Access (JSON list, by dataset name) (and dataset_access_reference.json at the run root)
    assess_description   Dataset_Obtainability, Method_Workflow (JSON lists, by name)
    assess_papers      Reproducibility_Status, Reproducibility_Justification
    export             (summary.json at the run root)

Labels: the first label of `ScreeningResult.decision` means "include", the first label
of `Dataset.provenance` means "produced for this study" (see definitions.yaml).
"""

from __future__ import annotations

import json
import threading
from collections import Counter

import pandas as pd

from ..masterlist import USER_PREFIX, read_masterlist, row_fingerprint, set_values, write_masterlist
from ..report import write_reports
from ..runs import Run
from ..stages import analysis as an
from ..stages.fulltext import acquire, extract_text, pdf_links
from ..tools import read_page
from ..stages.papers import process, select
from .state import RunState


def _feedback(state: RunState, stage: str) -> tuple[bool, str, dict[str, str]]:
    fb = dict(state.get("feedback") or {})
    rerun = stage in fb
    return rerun, fb.pop(stage, "") or "", fb


def _eff(df: pd.DataFrame, col: str) -> pd.Series:
    """Column values with human corrections applied."""
    base = df[col] if col in df.columns else pd.Series("", index=df.index)
    human = USER_PREFIX + col
    if human in df.columns:
        return df[human].where(df[human].str.strip() != "", base)
    return base


def _filled(df: pd.DataFrame, col: str) -> pd.Series:
    return (df[col].str.strip() != "") if col in df.columns else pd.Series(False, index=df.index)


def _cells(df: pd.DataFrame, mask: pd.Series, col: str) -> list[str]:
    """Non-empty values of `col` in the rows selected by `mask` (none if the column does not exist yet)."""
    return list(df.loc[mask & _filled(df, col), col]) if col in df.columns else []


def _included(df: pd.DataFrame, run: Run) -> pd.Series:
    include = run.definitions().labels("ScreeningResult.decision")[0]
    return _eff(df, "Screening_Decision").str.strip() == include


def _current(df: pd.DataFrame, eligible: pd.Series, todo: list[str], finished: set[str]) -> pd.Series:
    """Rows whose result belongs to this pass so far: kept unchanged, or already processed again."""
    eids = df["EID"].str.strip()
    return eligible & (~eids.isin(set(todo)) | eids.isin(finished))


def _start(run: Run, stage: str) -> pd.DataFrame:
    run.stage_started(stage)
    return read_masterlist(run.scopus_csv)


def _finish(run: Run, stage: str, stats, **counts) -> dict:
    extra = {"processed": stats.done, "skipped_unchanged": stats.skipped, "failed": len(stats.failed), **counts}
    run.stage_finished(stage, [run.scopus_csv], **extra)
    return extra


# ---------------------------------------------------------------- 3. abstract screening
def screen_abstracts(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, feedback, remaining = _feedback(state, "screen_abstracts")
    df = _start(run, "screen_abstracts")
    agent = run.agents()["abstract_screener"]

    def work(row: pd.Series) -> dict[str, str]:
        r = agent.invoke({"title": row.get("Title", ""), "abstract": row.get("Abstract", "") or "(no abstract)",
                          "feedback": feedback}, metadata={"eid": row["EID"]})
        return {"Screening_Decision": r.decision, "Screening_Reason": r.reason}

    eligible = df["EID"].str.strip() != ""
    todo, fps, skipped = select(df, run, "screen_abstracts", eligible, ["Title", "Abstract"], "Screening_Decision", rerun)

    def counts(frame: pd.DataFrame, finished: set[str]) -> dict:
        done = _current(frame, eligible, todo, finished) & _filled(frame, "Screening_Decision")
        inc = int((done & _included(frame, run)).sum())
        return {"screened": int(done.sum()), "included": inc, "excluded": int(done.sum()) - inc}

    stats = process(run, "screen_abstracts", df, todo, fps, work, counts=counts, kept=skipped)
    inc = _included(df, run)
    screened = int(_filled(df, "Screening_Decision").sum())
    _finish(run, "screen_abstracts", stats, screened=screened, included=int(inc.sum()),
            excluded=screened - int(inc.sum()))
    return {"feedback": remaining}


# ---------------------------------------------------------------- 4. full texts
def acquire_fulltext(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, _, remaining = _feedback(state, "acquire_fulltext")
    df = _start(run, "acquire_fulltext")
    cfg, pdf_dir = run.config, run.pdf_dir

    def work(row: pd.Series) -> dict[str, str]:
        path, source = acquire(row["EID"].strip(), row.get("DOI", ""), pdf_dir, cfg)
        return {"Fulltext_File": path, "Fulltext_Source": source}

    eligible = _included(df, run)
    # Papers without a PDF are always tried again (a PDF may have been added by hand).
    todo, fps, skipped = select(df, run, "acquire_fulltext", eligible, ["DOI"], "Fulltext_File", rerun)

    def counts(frame: pd.DataFrame, finished: set[str]) -> dict:
        done = _current(frame, eligible, todo, finished)
        got = int((done & _filled(frame, "Fulltext_File")).sum())
        return {"retrieved": got, "not_retrieved": int(done.sum()) - got}

    stats = process(run, "acquire_fulltext", df, todo, fps, work, counts=counts, kept=skipped)
    retrieved = int((eligible & _filled(df, "Fulltext_File")).sum())
    _finish(run, "acquire_fulltext", stats, sought=int(eligible.sum()), retrieved=retrieved,
            not_retrieved=int(eligible.sum()) - retrieved)
    return {"feedback": remaining}


# ---------------------------------------------------------------- 5. paper analysis
def analyze_papers(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, feedback, remaining = _feedback(state, "analyze_papers")
    df = _start(run, "analyze_papers")
    cfg = run.config
    agents = run.agents()
    pdf_dir = run.pdf_dir
    passes_lock = threading.Lock()

    def work(row: pd.Series) -> dict[str, str]:
        eid = row["EID"].strip()
        text = extract_text(pdf_dir / row["Fulltext_File"])
        if len(text.strip()) < 500:
            raise ValueError("No extractable text in the PDF (scanned document?)")
        paper = an.PaperText(text, pdf_links(pdf_dir / row["Fulltext_File"]))
        passes, notes = [], []
        for i in range(cfg.papers.multi_run_count):
            fb = feedback
            for _ in range(cfg.papers.verbatim_max_retries + 1):
                reflection: list[dict] = []
                result = agents["paper_analyzer"].invoke(
                    {"paper_text": text[: cfg.papers.max_text_chars], "feedback": fb},
                    metadata={"eid": eid, "pass": i + 1}, rounds=reflection).model_dump()
                an.clean_links(result["datasets"] + result["methods"], paper)
                problems = an.verbatim_problems(result, paper)
                if not problems:
                    break
                fb = (feedback + "\n\n" if feedback else "") + "Fix these problems in your previous answer:\n- " + \
                    "\n- ".join(problems)
            else:
                notes.append(f"pass {i + 1}: {len(problems)} unverified link(s)")
            if reflection:
                result["reflection"] = reflection          # what each round decided, kept with the pass
            passes.append(result)
        # Kept apart from the masterlist, to see how the passes differ before they are merged.
        # A paper analysed again gets a new line; the last line of an EID is its current one.
        with passes_lock, run.analysis_passes_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"eid": eid, "passes": passes}, ensure_ascii=False) + "\n")
        datasets, methods = an.merge_analyses(passes, cfg.papers.min_votes, cfg.papers.method_merge)

        return {"Datasets": json.dumps(datasets, ensure_ascii=False), "Methods": json.dumps(methods, ensure_ascii=False),
                "Analysis_Notes": "; ".join(notes)}

    eligible = _included(df, run) & _filled(df, "Fulltext_File")
    todo, fps, skipped = select(df, run, "analyze_papers", eligible, ["Fulltext_File", "DOI"], "Methods", rerun)
    stats = process(run, "analyze_papers", df, todo, fps, work, kept=skipped)
    _finish(run, "analyze_papers", stats, analyzed=int((eligible & _filled(df, "Methods")).sum()))
    return {"feedback": remaining}


# ---------------------------------------------------------------- 5b. landing pages and links
def link_views(row: pd.Series) -> tuple[list[dict], list[dict]]:
    """(the checks of each dataset's links as `[{name, link_assessment}]`, the checks of the paper's other links).

    Both are read from `Link_Checks`, the one stored record: a link belongs to a dataset when it is the dataset's
    link or provides it, and the other links are those no dataset alone accounts for (see `attach_link_checks`).
    """
    datasets = _json_list(row, "Datasets")
    landing = json.loads(row["Landing_Page"]) if (row.get("Landing_Page") or "").strip() else None
    checks = an.all_link_checks(datasets, _json_list(row, "Link_Checks"))
    plain = [{k: v for k, v in d.items() if k != "link_assessment"} for d in datasets]
    return an.split_link_checks(plain, _json_list(row, "Methods"), landing, checks, _json_list(row, "Paper_Links"))


def check_links(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, _, remaining = _feedback(state, "check_links")
    df = _start(run, "check_links")
    cfg = run.config
    agents = run.agents()
    pdf_dir = run.pdf_dir

    def work(row: pd.Series) -> dict[str, str]:
        eid, doi = row["EID"].strip(), (row.get("DOI") or "").strip()
        datasets = [{k: v for k, v in d.items() if k != "link_assessment"} for d in _json_list(row, "Datasets")]
        methods = _json_list(row, "Methods")
        text, targets = "", []
        if (row.get("Fulltext_File") or "").strip():
            try:
                text = extract_text(pdf_dir / row["Fulltext_File"])
                targets = pdf_links(pdf_dir / row["Fulltext_File"])
            except Exception:  # noqa: BLE001 - a paper without readable text is checked from its other links
                text, targets = "", []
        paper = an.PaperText(text, targets)
        # The links the paper gives to its code and data, found in the text itself and not through the
        # datasets and methods: a repository may hold the code that rebuilds a method without being its link.
        paper_links: list[dict] = []
        if text.strip():
            found = agents["link_finder"].invoke(
                {"paper_text": text[: cfg.papers.max_text_chars], "pdf_links": "\n".join(targets) or "(none)"},
                metadata={"eid": eid}).model_dump()
            an.clean_links(found["links"], paper)
            paper_links, _ = an.printed_links(found["links"], paper)

        landing = None
        if doi:
            doi_url = f"https://doi.org/{doi}"
            try:
                # The full page goes into the prompt, so availability sections near the end are not lost.
                page = read_page(doi_url, max_chars=cfg.papers.max_text_chars)
                landing = agents["availability_web_checker"].invoke(
                    {"doi_url": doi_url, "page_text": page}, metadata={"eid": eid}).model_dump()
                an.clean_links(landing.get("links") or [], paper)
            except Exception as e:  # noqa: BLE001 - the landing page is optional evidence
                landing = {"error": f"{type(e).__name__}: {e}"[:300]}
        checks = []
        summary = "; ".join(m.get("summary") or m.get("name", "") for m in methods)
        findings = {"title": row.get("Title", ""), "authors": row.get("Authors", ""), "doi": doi,
                    "abstract": row.get("Abstract", ""), "method_summary": summary,
                    "datasets": json.dumps(datasets, ensure_ascii=False, indent=1),
                    "methods": json.dumps(methods, ensure_ascii=False, indent=1)}
        queue = [(u, None) for u in an.collect_links(datasets, methods, landing, cfg.links.max_links_per_paper, paper_links)]
        followed = set(an.norm_urls(u for u, _ in queue))
        extra = cfg.links.max_followed_links_per_paper
        while queue:
            url, parent = queue.pop(0)
            check = an.resolve(url, cfg.links.timeout_s).model_dump()
            # Every link is labelled: the checker judges access from the resolution result.
            a = agents["link_checker"].invoke(
                {**findings, "url": url,
                 "name": an.name_of(url, datasets, methods, landing, paper_links) if parent is None else "",
                 "resolution": json.dumps(check, ensure_ascii=False),
                 "cited_by": (an.cited_by(url, datasets, methods, landing, paper_links) if parent is None
                              else f"- printed on the page {parent}, which the publication links")},
                metadata={"eid": eid}).model_dump()
            check.update({k: v for k, v in a.items() if k not in ("url", "link")})
            check["found_on"] = parent   # the checked page that printed it; None for the publication's own links
            checks.append(check)
            # One step further: links an accessible page of the publication prints for its data or code.
            if parent is None:
                for u in an.new_links(check.get("found_links"), followed)[:extra]:
                    queue.append((u, url))
                    followed.add(an.norm_url(u))
                    extra -= 1
        return {"Landing_Page": json.dumps(landing, ensure_ascii=False) if landing else "",
                "Paper_Links": json.dumps(paper_links, ensure_ascii=False),
                "Link_Checks": json.dumps(checks, ensure_ascii=False)}

    eligible = _included(df, run) & _filled(df, "Methods")
    cols = ["Datasets", "Methods", "DOI"]
    adopted = 0
    if not rerun and not run.fingerprints("check_links"):
        # A run made before this stage existed: links already checked with the analysis stand.
        # They are checked again with `restart --from check_links --all`, or for a paper whose cells are emptied.
        done = eligible & _filled(df, "Link_Checks")
        run.save_fingerprints("check_links", {str(r["EID"]).strip(): row_fingerprint(r, cols)
                                              for _, r in df[done].iterrows()})
        adopted = int(done.sum())
    todo, fps, skipped = select(df, run, "check_links", eligible, cols, "Link_Checks", rerun)
    stats = process(run, "check_links", df, todo, fps, work, kept=skipped)
    _finish(run, "check_links", stats, checked=int((eligible & _filled(df, "Link_Checks")).sum()),
            adopted_from_analysis=adopted)
    return {"feedback": remaining}


# ---------------------------------------------------------------- 6. dataset access research
def research_datasets(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, _, remaining = _feedback(state, "research_datasets")
    df = _start(run, "research_datasets")
    agent = run.agents()["dataset_availability_checker"]
    path = run.dataset_reference_path
    reference: dict[str, dict] = {}
    if rerun and not run.redo_open("research_datasets"):  # a new redo pass: start from an empty reference
        run.backup(path)
        path.write_text("{}", encoding="utf-8")
        run.open_redo("research_datasets")
    if path.exists():
        reference = json.loads(path.read_text(encoding="utf-8"))

    # Every dataset published by others under its own name is looked up, whatever its links:
    # a link may fail, time out or lead to a portal, and the reference is then the route.
    # Data produced for the study (first label of Dataset.provenance) can only come from
    # the paper's own links; the catalogue is checked for the sources it was prepared from.
    study_label = run.definitions().labels("Dataset.provenance")[0]
    names: dict[str, str] = {}
    items: dict[str, dict] = {}   # what the paper says of each: its source and the fullest description among papers
    inc = _included(df, run) & _filled(df, "Datasets")
    for _, row in df[inc].iterrows():
        for d in json.loads(row["Datasets"]):
            if d.get("provenance") == study_label:
                continue
            k = an.dataset_key(d.get("name", ""))
            names.setdefault(k, d.get("name", ""))
            if k not in items or len(d.get("description") or "") > len(items[k].get("description") or ""):
                items[k] = {"name": d.get("name", ""), "source": d.get("source"), "description": d.get("description")}
    missing = [n for k, n in names.items() if k and an.match_reference(n, reference) is None]
    batches = [missing[i:i + 10] for i in range(0, len(missing), 10)]
    failed = 0
    kept = sum(bool(k) for k in names) - len(missing)  # already in the reference
    run.stage_progress("research_datasets", 0, len(missing), unit="datasets", kept=kept)
    for b, batch in enumerate(batches):
        todo = list(batch)
        for attempt in range(run.config.papers.max_retries_per_paper + 1):
            covered = "\n".join(f"- {e.get('name')}" for e in reference.values()) or "(none)"
            try:
                res = agent.invoke({"missing_datasets": "\n".join(an.research_block(items[an.dataset_key(n)]) for n in todo),
                                    "covered_datasets": covered})
                for e in res.model_dump()["entries"]:
                    reference[an.dataset_key(e["name"])] = e
            except Exception as e:  # noqa: BLE001
                run.tracer.event("warning", stage="research_datasets", message=f"batch failed: {e!r}"[:300])
            # A name the agent left out is asked again; after the last attempt it counts as failed.
            todo = [n for n in todo if an.match_reference(n, reference) is None]
            if not todo:
                break
        if todo:
            failed += len(todo)
            run.tracer.event("warning", stage="research_datasets", message=f"no entry for: {todo}"[:300])
        path.write_text(json.dumps(reference, indent=2, ensure_ascii=False), encoding="utf-8")
        run.stage_progress("research_datasets", min(len(missing), (b + 1) * 10), len(missing), failed=failed,
                           unit="datasets", kept=kept)
        run.check_cancel()
        if b + 1 < len(batches):
            run.check_pause()
    if not path.exists():
        path.write_text("{}", encoding="utf-8")
    # Each paper's own datasets, with the entry of the reference they match (by the paper's name for them).
    access_order = run.definitions().labels("reference_access")
    for _, row in df[inc].iterrows():
        access = []
        for d in json.loads(row["Datasets"]):
            if d.get("provenance") != study_label:
                e = an.match_reference(d.get("name", ""), reference)
                e = {**e, "name": d.get("name", "")} if e else None
            else:  # prepared by the authors: the route to its sources, when the catalogue holds them
                e = an.source_access(d.get("name", ""), d.get("derived_from"), reference, access_order)
            if e:
                access.append(e)
        set_values(df, row["EID"].strip(), {"Dataset_Access": json.dumps(access, ensure_ascii=False)})
    write_masterlist(df, run.scopus_csv)
    run.stage_finished("research_datasets", [path, run.scopus_csv], researched=len(missing) - failed, failed=failed,
                       reference_entries=len(reference))
    return {"feedback": remaining}


# ---------------------------------------------------------------- 7. description of the datasets and methods
def _json_list(row: pd.Series, column: str) -> list[dict]:
    return json.loads(row.get(column) or "[]")


def assess_description(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, _, remaining = _feedback(state, "assess_description")
    df = _start(run, "assess_description")
    cfg = run.config
    agent = run.agents()["description_assessor"]
    pdf_dir = run.pdf_dir

    def work(row: pd.Series) -> dict[str, str]:
        datasets, methods = _json_list(row, "Datasets"), _json_list(row, "Methods")
        text = extract_text(pdf_dir / row["Fulltext_File"])
        dataset_links, pool = link_views(row)
        composed = an.compose_datasets(datasets, _json_list(row, "Dataset_Access"), links=dataset_links)
        r = agent.invoke({"datasets": json.dumps(composed, ensure_ascii=False, indent=1),
                          "methods": json.dumps(methods, ensure_ascii=False, indent=1),
                          "link_checks": json.dumps(pool, ensure_ascii=False),
                          "paper_text": text[: cfg.papers.max_text_chars]},
                         metadata={"eid": row["EID"]}).model_dump()
        values = {}
        for column, key, items in (("Dataset_Obtainability", "datasets", datasets), ("Method_Workflow", "methods", methods)):
            entries = {e["name"]: e for e in r[key]}
            missing = [i.get("name", "") for i in items if i.get("name", "") not in entries]
            if missing:
                raise ValueError(f"No assessment for: {missing}")
            values[column] = json.dumps([entries[i.get("name", "")] for i in items], ensure_ascii=False)
        return values

    eligible = _included(df, run) & _filled(df, "Methods") & _filled(df, "Fulltext_File")
    cols = ["Datasets", "Methods", "Dataset_Access", "Link_Checks", "Paper_Links", "Fulltext_File"]
    todo, fps, skipped = select(df, run, "assess_description", eligible, cols, "Method_Workflow", rerun)
    stats = process(run, "assess_description", df, todo, fps, work, kept=skipped)
    _finish(run, "assess_description", stats, assessed=int((eligible & _filled(df, "Method_Workflow")).sum()))
    return {"feedback": remaining}


# ---------------------------------------------------------------- 8. assessment
def assess_papers(state: RunState) -> dict:
    run = Run(state["run_dir"])
    rerun, _, remaining = _feedback(state, "assess_papers")
    df = _start(run, "assess_papers")
    agent = run.agents()["report_elaborator"]

    def work(row: pd.Series) -> dict[str, str]:
        dataset_links, pool = link_views(row)
        datasets = an.compose_datasets(_json_list(row, "Datasets"), _json_list(row, "Dataset_Access"),
                                       _json_list(row, "Dataset_Obtainability"), links=dataset_links)
        workflow = {w.get("name", ""): {k: v for k, v in w.items() if k != "name"}
                    for w in _json_list(row, "Method_Workflow")}
        methods = [{**m, "workflow_assessment": workflow.get(m.get("name", ""))} for m in _json_list(row, "Methods")]
        r = agent.invoke({"datasets": json.dumps(datasets, ensure_ascii=False, indent=1),
                          "methods": json.dumps(methods, ensure_ascii=False, indent=1),
                          "landing_page": row.get("Landing_Page") or "(not available)",
                          "link_checks": json.dumps(pool, ensure_ascii=False)},
                         metadata={"eid": row["EID"]})
        return {"Reproducibility_Status": r.status, "Reproducibility_Justification": r.justification,
                "Assessment_Report": r.model_dump_json()}

    eligible = _included(df, run) & _filled(df, "Methods")
    cols = ["Datasets", "Dataset_Access", "Dataset_Obtainability", "Methods", "Method_Workflow", "Landing_Page",
            "Link_Checks", "Paper_Links"]
    todo, fps, skipped = select(df, run, "assess_papers", eligible, cols, "Reproducibility_Status", rerun)

    def counts(frame: pd.DataFrame, finished: set[str]) -> dict:
        done = _current(frame, eligible, todo, finished) & _filled(frame, "Reproducibility_Status")
        status = _eff(frame, "Reproducibility_Status")[done].str.strip()
        return {"assessed": int(done.sum()), "by_status": dict(Counter(status))}

    stats = process(run, "assess_papers", df, todo, fps, work, counts=counts, kept=skipped)
    status = _eff(df, "Reproducibility_Status")[eligible & _filled(df, "Reproducibility_Status")]
    _finish(run, "assess_papers", stats, assessed=int(len(status)), by_status=dict(Counter(status.str.strip())))
    return {"feedback": remaining}


# ---------------------------------------------------------------- 9. export
def export(state: RunState) -> dict:
    run = Run(state["run_dir"])
    _, _, remaining = _feedback(state, "export")
    df = _start(run, "export")
    inc = _included(df, run)
    status = _eff(df, "Reproducibility_Status")[inc & _filled(df, "Reproducibility_Status")]
    failed = df[df["RC_Status"] == "FAILED"] if "RC_Status" in df.columns else df.iloc[0:0]
    # The report shows each dataset's links with the dataset and the other links apart; both are read from
    # Link_Checks (`link_views`), not stored.
    view = df.copy()
    views = [link_views(r) if (r.get("Methods") or "").strip() else None for _, r in df.iterrows()]
    view["Dataset_Link_Checks"] = [json.dumps(v[0], ensure_ascii=False) if v else "" for v in views]
    view["Link_Checks"] = [json.dumps(v[1], ensure_ascii=False) if v else "" for v in views]
    written, invalid = write_reports(run.root, view, run.definitions(), inc)
    summary = {
        "records": len(df),
        "screened": int(_filled(df, "Screening_Decision").sum()),
        "included": int(inc.sum()),
        "full_texts": int((inc & _filled(df, "Fulltext_File")).sum()),
        "analyzed": int((inc & _filled(df, "Methods")).sum()),
        "assessed": int(len(status)),
        "by_status": dict(Counter(status.str.strip())),
        "reports_written": written,
        "reports_invalid": invalid,
        "failed_by_stage":dict(Counter(failed.get("RC_Failed_Stage", pd.Series(dtype=str)))),
        "user_corrections": {c[len(USER_PREFIX):]: int((df[c].str.strip() != "").sum())
                              for c in df.columns if c.startswith(USER_PREFIX)},
    }
    run.summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    write_masterlist(df, run.scopus_csv)
    run.stage_finished("export", [run.summary_path, run.scopus_csv], **{k: v for k, v in summary.items()
                                                                        if not isinstance(v, dict)})
    return {"feedback": remaining}

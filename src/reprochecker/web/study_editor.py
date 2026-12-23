"""Structured editing of the study files (definitions.yaml, agents.yaml).

The UI never shows YAML: files are turned into form models, edited, and
turned back into YAML. What the pipeline relies on is locked:
- schemas: their names, and the core fields the code reads
  (`definitions.CORE_FIELDS`: name, type and optional cannot change);
- label sets used by a schema field, and study texts used by a prompt,
  cannot be removed or renamed;
- `ScreeningResult.decision` and `Dataset.provenance` need at least two labels; their
  first label means "include" / "produced for this study". A field's own labels are set in
  definitions.yaml and shown here read-only;
- agents: their names, output model, tools and context files.
Everything else can be edited, and fields, labels, label sets and study texts
can be added. The file's leading comment block is kept on save.
"""

from __future__ import annotations

import re
from typing import Any

import yaml

from ..agents.registry import AGENT_INPUTS, DEF_RE
from ..definitions import CORE_FIELDS

SCALARS = ["str", "int", "float", "bool"]
ORDERED_CLASSES: dict[str, str] = {}   # shared label sets whose first label the code reads (none at present)
ORDERED_FIELDS = {"ScreeningResult.decision": "include", "Dataset.provenance": "produced for this study"}


# ---------------------------------------------------------------- YAML in/out
class _Flow(dict):
    """Dumped in flow style: {type: str, description: ...}."""


class _Dumper(yaml.SafeDumper):
    pass


def _str(dumper, s):
    style = "|" if "\n" in s else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", s, style=style)


_Dumper.add_representer(str, _str)
_Dumper.add_representer(_Flow, lambda d, v: d.represent_mapping("tag:yaml.org,2002:map", v, flow_style=True))


def header_comment(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            lines.append(line)
        else:
            break
    return "\n".join(lines).rstrip() + "\n\n" if any(l.startswith("#") for l in lines) else ""


def dump(data: dict, header: str) -> str:
    return header + yaml.dump(data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100)


def _clean(s: str | None) -> str:
    return (s or "").replace("\r\n", "\n").strip()


# ---------------------------------------------------------------- definitions
def prompt_study_refs(agents_text: str) -> set[str]:
    return {r.split(".", 1)[1] for r in DEF_RE.findall(agents_text) if r.startswith("study.")}


def prompt_class_refs(agents_text: str) -> set[str]:
    return {r.split(".", 1)[1] for r in DEF_RE.findall(agents_text) if r.startswith("classes.")}


def type_options(data: dict) -> list[str]:
    base = SCALARS + list(data.get("classes", {})) + list(data.get("schemas", {}))
    return base + [f"list[{t}]" for t in base]


def _field_model(name: str, d: dict, core: set[str]) -> dict[str, Any]:
    labels = d.get("labels")
    return {"name": name,
            "type": f"one of {len(labels)} labels" if labels is not None else d.get("type", "str"),
            "description": d.get("description", "") or "", "optional": bool(d.get("optional")),
            "core": name in core, "inline": labels is not None}


def definitions_model(data: dict, agents_text: str) -> dict[str, Any]:
    """What the definitions editor shows, with lock flags and reasons."""
    used_study = prompt_study_refs(agents_text)
    used_classes = prompt_class_refs(agents_text)
    field_types = {f.get("type", "") for s in data.get("schemas", {}).values() for f in s.get("fields", {}).values()}
    class_in_schema = {c for c in data.get("classes", {}) if any(t == c or t == f"list[{c}]" for t in field_types)}

    study = [{"key": k, "value": v, "locked": k in used_study} for k, v in (data.get("study") or {}).items()]
    classes = []
    for name, c in (data.get("classes") or {}).items():
        reason = ("used by an output schema" if name in class_in_schema else
                  "used in an agent prompt" if name in used_classes else "")
        classes.append({
            "name": name, "description": c.get("description", ""), "locked": bool(reason), "reason": reason,
            "first_label_means": ORDERED_CLASSES.get(name),
            "labels": [{"name": k, "definition": v} for k, v in (c.get("labels") or {}).items()],
        })
    schemas = []
    for name, s in (data.get("schemas") or {}).items():
        core = CORE_FIELDS.get(name, set())
        schemas.append({
            "name": name, "description": s.get("description", ""), "extends": s.get("extends") or "",
            "fields": [_field_model(f, d, core) for f, d in (s.get("fields") or {}).items()],
        })
    return {"study": study, "classes": classes, "schemas": schemas, "types": type_options(data)}


def _indices(form: dict, pattern: str) -> list[int]:
    rx = re.compile(pattern)
    return sorted({int(m[1]) for k in form if (m := rx.fullmatch(k))})


def definitions_from_form(form: dict, original: dict) -> dict:
    """Rebuild definitions from the posted editor; locked parts are taken from `original`."""
    data: dict[str, Any] = {"version": original.get("version", 1), "study": {}, "classes": {}, "schemas": {}}
    for i in _indices(form, r"study_key_(\d+)"):
        key = re.sub(r"\W+", "_", _clean(form.get(f"study_key_{i}")).lower()).strip("_")
        if key:
            data["study"][key] = _clean(form.get(f"study_val_{i}"))
    for i in _indices(form, r"class_name_(\d+)"):
        name = re.sub(r"\W+", "_", _clean(form.get(f"class_name_{i}")).lower()).strip("_")
        if not name:
            continue
        labels = {}
        for j in _indices(form, rf"class_{i}_label_(\d+)"):
            label = re.sub(r"\W+", "_", _clean(form.get(f"class_{i}_label_{j}")).upper()).strip("_")
            if label:
                labels[label] = _clean(form.get(f"class_{i}_def_{j}"))
        entry = {"description": _clean(form.get(f"class_desc_{i}"))} if _clean(form.get(f"class_desc_{i}")) else {}
        entry["labels"] = labels
        data["classes"][name] = entry
    orig_schemas = original.get("schemas") or {}
    for i in _indices(form, r"schema_name_(\d+)"):
        name = _clean(form.get(f"schema_name_{i}"))
        if name not in orig_schemas:           # schemas cannot be added or renamed in the editor
            continue
        core = CORE_FIELDS.get(name, set())
        orig_fields = orig_schemas[name].get("fields") or {}
        fields: dict[str, Any] = {}
        for j in _indices(form, rf"schema_{i}_field_(\d+)"):
            fname = re.sub(r"\W+", "_", _clean(form.get(f"schema_{i}_field_{j}")).lower()).strip("_")
            if not fname:
                continue
            d = _Flow(type=_clean(form.get(f"schema_{i}_type_{j}")) or "str")
            if form.get(f"schema_{i}_opt_{j}"):
                d["optional"] = True
            orig = orig_fields.get(fname) or {}
            if orig.get("labels") is not None:                 # a field's own labels are kept as they are
                d = _Flow(labels=orig["labels"])
                if orig.get("optional"):
                    d["optional"] = True
            elif fname in core and fname in orig_fields:        # core fields keep their type and optionality
                d = _Flow(type=orig.get("type", "str"))
                if orig.get("optional"):
                    d["optional"] = True
            desc = _clean(form.get(f"schema_{i}_desc_{j}"))
            if desc:
                d["description"] = desc
            fields[fname] = d
        for fname in core:                                   # a core field can never be dropped
            if fname not in fields and fname in orig_fields:
                fields[fname] = _Flow(orig_fields[fname])
        entry = {"description": _clean(form.get(f"schema_desc_{i}"))} if _clean(form.get(f"schema_desc_{i}")) else {}
        if orig_schemas[name].get("extends"):                 # inherited fields are not repeated here
            entry["extends"] = orig_schemas[name]["extends"]
        entry["fields"] = fields
        data["schemas"][name] = entry
    return data


def apply_definitions_action(data: dict, action: str) -> None:
    """add_study | del_study:<key> | add_class | del_class:<name> | add_label:<class> |
    del_label:<class>:<label> | add_field:<schema> | del_field:<schema>:<field>"""
    kind, _, arg = action.partition(":")
    if kind == "add_study":
        n = 1
        while f"new_text_{n}" in data["study"]:
            n += 1
        data["study"][f"new_text_{n}"] = ""
    elif kind == "del_study":
        data["study"].pop(arg, None)
    elif kind == "add_class":
        n = 1
        while f"new_labels_{n}" in data["classes"]:
            n += 1
        data["classes"][f"new_labels_{n}"] = {"description": "", "labels": {"LABEL_1": ""}}
    elif kind == "del_class":
        data["classes"].pop(arg, None)
    elif kind == "add_label":
        labels = data["classes"][arg].setdefault("labels", {})
        n = len(labels) + 1
        while f"LABEL_{n}" in labels:
            n += 1
        labels[f"LABEL_{n}"] = ""
    elif kind == "del_label":
        cls, _, label = arg.partition(":")
        data["classes"][cls]["labels"].pop(label, None)
    elif kind == "add_field":
        fields = data["schemas"][arg].setdefault("fields", {})
        n = 1
        while f"new_field_{n}" in fields:
            n += 1
        fields[f"new_field_{n}"] = _Flow(type="str", optional=True)
    elif kind == "del_field":
        schema, _, field = arg.partition(":")
        if field not in CORE_FIELDS.get(schema, set()):
            data["schemas"][schema]["fields"].pop(field, None)


def check_definitions(data: dict, agents_text: str) -> list[str]:
    """Rules the YAML loader cannot see; the loader then checks the rest."""
    problems = []
    for name, meaning in ORDERED_CLASSES.items():
        labels = (data.get("classes", {}).get(name) or {}).get("labels") or {}
        if name in data.get("classes", {}) and len(labels) < 2:
            problems.append(f"{name.replace('_', ' ')} needs at least two labels (the first means {meaning}).")
    for ref, meaning in ORDERED_FIELDS.items():
        schema, _, fname = ref.partition(".")
        field = ((data.get("schemas") or {}).get(schema, {}).get("fields") or {}).get(fname)
        labels = (field or {}).get("labels") or             ((data.get("classes") or {}).get(str((field or {}).get("type", "")).removeprefix("list[").rstrip("]")) or {}).get("labels") or {}
        if field is not None and len(labels) < 2:
            problems.append(f"{ref} needs at least two labels (the first means {meaning}).")
    for name, c in (data.get("classes") or {}).items():
        if not c.get("labels"):
            problems.append(f"Label set {name} has no labels.")
    missing = prompt_study_refs(agents_text) - set(data.get("study") or {})
    if missing:
        problems.append("Study texts used by the agent prompts are missing: " + ", ".join(sorted(missing)))
    return problems


# ---------------------------------------------------------------- agents
AGENT_LABELS = {
    "query_builder": "Query builder", "abstract_screener": "Abstract screener", "paper_analyzer": "Paper analyst",
    "link_finder": "Link finder", "availability_web_checker": "Landing page checker", "link_checker": "Link checker",
    "dataset_availability_checker": "Dataset access checker", "description_assessor": "Description assessor",
    "report_elaborator": "Report writer",
}


def agents_model(data: dict, definitions: dict) -> list[dict[str, Any]]:
    study = sorted((definitions.get("study") or {}))
    classes = sorted((definitions.get("classes") or {}))
    out = []
    for name, a in (data.get("agents") or {}).items():
        out.append({
            "name": name, "label": AGENT_LABELS.get(name, name.replace("_", " ").capitalize()),
            "model": a.get("model") or "", "temperature": "" if a.get("temperature") is None else a.get("temperature"),
            "domain_reference": bool(a.get("domain_reference")), "system_prompt": a.get("system_prompt", ""),
            "prompt": a.get("prompt", ""), "output_model": a.get("output_model", ""),
            "tools": a.get("tools") or [], "inputs": sorted(AGENT_INPUTS.get(name, [])),
            "study": study, "classes": classes,
        })
    return out


def agents_from_form(form: dict, original: dict) -> dict:
    data = {k: v for k, v in original.items() if k != "agents"}
    data["agents"] = {}
    for name, a in (original.get("agents") or {}).items():
        new = dict(a)                                   # locked keys (output_model, tools, ...) stay as they are
        new["system_prompt"] = _clean(form.get(f"{name}__system_prompt")) + "\n"
        new["prompt"] = _clean(form.get(f"{name}__prompt")) + "\n"
        model = _clean(form.get(f"{name}__model"))
        new.pop("model", None)
        if model:
            new["model"] = model
        temp = _clean(form.get(f"{name}__temperature"))
        new.pop("temperature", None)
        if temp:
            new["temperature"] = float(temp)
        if form.get(f"{name}__domain_reference"):
            new["domain_reference"] = True
        else:
            new.pop("domain_reference", None)
        order = ["model", "temperature", "domain_reference", "system_prompt", "context_files", "prompt",
                 "output_model", "tools"]
        data["agents"][name] = {k: new[k] for k in order if k in new} | {k: v for k, v in new.items() if k not in order}
    return data

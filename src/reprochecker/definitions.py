"""Load `definitions.yaml` and build the agents' output models from it.

    defs = load_definitions(run.root / "definitions.yaml")
    defs.models["Method"]                        # a Pydantic model class
    defs.labels("Method.implementation_origin")  # the labels of one field
    defs.labels("mention_status")                # the labels of a shared label set
    defs.render("PaperAnalysis")                 # a schema's fields and labels, as prompt text
    defs.render("study.topic")

A field either names a type (`str`, a shared label set, another schema,
`list[...]`) or carries its own `labels:`, which makes it a `Literal[...]`.
The JSON-schema description of a labelled field lists every label with its
definition, so the model sees the definitions whenever it has to choose a
label. Field sets are free, except the core fields the pipeline code depends
on (`CORE_FIELDS`), checked on load.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator


class DefinitionsError(ValueError):
    pass


class ClassDef(BaseModel):
    """A label set shared by several schemas (e.g. mention_status)."""

    model_config = ConfigDict(extra="forbid")
    description: str = ""
    labels: dict[str, str]


class FieldDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: str | None = None
    description: str | None = None
    optional: bool = False
    labels: dict[str, str] | None = None

    @model_validator(mode="after")
    def _type_or_labels(self):
        if self.labels is not None and self.type is not None:
            raise ValueError("a field takes either a type or its own labels, not both")
        if self.labels is None and self.type is None:
            raise ValueError("a field needs a type or its own labels")
        return self


class SchemaDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = ""
    extends: str | None = None   # another schema whose fields this one has too
    fields: dict[str, FieldDef]


class JoinDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str                 # field that matches items of the two lists
    source: str              # masterlist column holding the other list
    path: str | None = None  # key of that list inside the column's JSON; none when the column is the list
    into: str | None = None  # field the matched item is put in (without its key); none merges its fields
    model: str               # model that validates the other list's items


class SectionDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str              # masterlist column the section is read from
    model: str               # model (or list[model]) that validates it
    join: JoinDef | list[JoinDef] | None = None
    exclude: list[str] = Field(default_factory=list)
    rename: dict[str, str] = Field(default_factory=dict)
    spread: bool = False

    def joins(self) -> list[JoinDef]:
        return [] if self.join is None else self.join if isinstance(self.join, list) else [self.join]


class ReportDef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    directory: str           # folder under the run for the per-paper reports
    sections: dict[str, SectionDef]


class DefinitionsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: int = 1
    study: dict[str, str] = Field(default_factory=dict)
    classes: dict[str, ClassDef] = Field(default_factory=dict)
    schemas: dict[str, SchemaDef] = Field(default_factory=dict)
    report: ReportDef | None = None


# Fields the pipeline code reads (merging passes, link checks, export). A schema
# may add fields but must keep these.
CORE_FIELDS: dict[str, set[str]] = {
    "ScreeningResult": {"decision", "reason"},
    "Dataset": {"name", "source", "link", "provenance"},
    "Method": {"name", "implementation_origin", "source", "link"},
    "PaperAnalysis": {"datasets", "methods"},
    "LandingPageAvailability": {"access_status", "links"},
    "LinkAssessment": {"link", "relevance"},
    "DatasetAccess": {"name", "access"},
    "DatasetAccessResearch": {"entries"},
    "ObtainabilityAssessment": {"name", "likelihood"},
    "WorkflowAssessment": {"name", "likelihood"},
    "DescriptionAssessment": {"datasets", "methods"},
    "ReproducibilityVerdict": {"status", "justification"},
}

SCALARS: dict[str, type] = {"str": str, "int": int, "float": float, "bool": bool}
LIST_RE = re.compile(r"^list\[\s*([A-Za-z_][A-Za-z0-9_]*)\s*\]$")


def _expand_extends(schemas: dict[str, SchemaDef]) -> dict[str, SchemaDef]:
    """Each schema with the fields of the schema it extends first, then its own (own fields override)."""
    out: dict[str, SchemaDef] = {}

    def expand(name: str, stack: frozenset[str]) -> SchemaDef:
        if name in out:
            return out[name]
        if name in stack:
            raise DefinitionsError(f"schema '{name}' extends itself (cycle)")
        s = schemas[name]
        fields = dict(s.fields)
        if s.extends is not None:
            if s.extends not in schemas:
                raise DefinitionsError(f"schemas.{name}.extends: unknown schema '{s.extends}'")
            fields = {**expand(s.extends, stack | {name}).fields, **s.fields}
        out[name] = SchemaDef(description=s.description, fields=fields)
        return out[name]

    for n in schemas:
        expand(n, frozenset())
    return out


def _one_line(text: str | None) -> str:
    return " ".join((text or "").split())


def _labels_text(labels: dict[str, str]) -> str:
    return "; ".join(f"{label} = {_one_line(d)}" for label, d in labels.items())


def _base_type(type_str: str) -> str:
    m = LIST_RE.match(type_str.strip())
    return m[1] if m else type_str.strip()


@dataclass
class Definitions:
    study: dict[str, str]
    classes: dict[str, ClassDef]
    schemas: dict[str, SchemaDef]
    models: dict[str, type[BaseModel]] = field(default_factory=dict)
    sha256: str = ""
    report: ReportDef | None = None

    def field_labels(self, schema: str, fname: str) -> dict[str, str] | None:
        """The labels a field chooses from: its own, or those of its shared label set; None if none."""
        f = self.schemas[schema].fields[fname]
        if f.labels is not None:
            return f.labels
        base = _base_type(f.type or "")          # a shared label set, or a list of one
        if base in self.classes:
            return self.classes[base].labels
        return None

    def labels(self, ref: str) -> list[str]:
        """Labels by reference: `Schema.field` for a labelled field, or the name of a shared label set."""
        if "." in ref:
            schema, _, fname = ref.partition(".")
            found = self.field_labels(schema, fname)
            if found is None:
                raise KeyError(f"{ref} has no labels")
            return list(found)
        return list(self.classes[ref].labels)

    def schema_text(self, name: str) -> str:
        """A schema with its fields and their labels, as plain text for a prompt.

        Schemas used by the fields (e.g. Dataset inside PaperAnalysis) follow, once each.
        """
        order: list[str] = []

        def visit(n: str) -> None:
            if n in order:
                return
            order.append(n)
            for f in self.schemas[n].fields.values():
                base = _base_type(f.type or "")
                if base in self.schemas:
                    visit(base)

        visit(name)
        lines: list[str] = []
        for n in order:
            s = self.schemas[n]
            lines.append(f"{n}: {_one_line(s.description)}".rstrip(": "))
            for fname, f in s.fields.items():
                labels = self.field_labels(n, fname)
                many = (f.type or "").startswith("list[")
                kind = (f"{'one or more' if many else 'one'} of {', '.join(labels)}") if labels else f.type
                opt = ", optional" if f.optional else ""
                shared = self.classes.get(_base_type(f.type or "")) if f.labels is None else None
                desc = f.description or (shared.description if shared else "")
                lines.append(f"- {fname} ({kind}{opt}): {_one_line(desc)}".rstrip(": "))
                for label, d in (self.field_labels(n, fname) or {}).items():
                    lines.append(f"  - {label}: {_one_line(d)}")
            lines.append("")
        return "\n".join(lines).strip()

    def class_text(self, class_name: str) -> str:
        c = self.classes[class_name]
        lines = [_one_line(c.description)] if c.description else []
        lines += [f"- {label}: {_one_line(d)}" for label, d in c.labels.items()]
        return "\n".join(lines)

    def render(self, ref: str) -> str:
        """Text for a `{study.x}`, `{classes.x}` or `{Schema}` prompt reference. Raises KeyError if unknown."""
        section, _, key = ref.partition(".")
        if section == "study" and key:
            return _one_line(self.study[key])
        if section == "classes" and key:
            return self.class_text(key)
        if not key and section in self.schemas:
            return self.schema_text(section)
        raise KeyError(ref)


def _label_description(head: str | None, labels: dict[str, str]) -> str:
    return f"{(head or '').strip()} Labels: {_labels_text(labels)}".strip()


def _build_models(parsed: DefinitionsFile) -> dict[str, type[BaseModel]]:
    built: dict[str, type[BaseModel]] = {}
    building: set[str] = set()

    def resolve(type_str: str, where: str) -> Any:
        t = type_str.strip()
        m = LIST_RE.match(t)
        if m:
            inner = resolve(m[1], where)
            return list[inner]
        if t in SCALARS:
            return SCALARS[t]
        if t in parsed.classes:
            c = parsed.classes[t]
            if not c.labels:
                raise DefinitionsError(f"{where}: class '{t}' has no labels")
            return Literal[tuple(c.labels)]
        if t in parsed.schemas:
            return build(t)
        raise DefinitionsError(f"{where}: unknown type '{type_str}' (not a scalar, class or schema)")

    def build(name: str) -> type[BaseModel]:
        if name in built:
            return built[name]
        if name in building:
            raise DefinitionsError(f"schema '{name}' refers to itself (cycle)")
        building.add(name)
        s = parsed.schemas[name]
        fields: dict[str, Any] = {}
        for fname, fdef in s.fields.items():
            where = f"schemas.{name}.{fname}"
            if fdef.labels is not None:
                if not fdef.labels:
                    raise DefinitionsError(f"{where}: labels are empty")
                py_type = Literal[tuple(fdef.labels)]
                desc = _label_description(fdef.description, fdef.labels)
            else:
                py_type = resolve(fdef.type, where)
                shared = parsed.classes.get(_base_type(fdef.type or ""))
                desc = _label_description(fdef.description or shared.description, shared.labels) if shared \
                    else fdef.description
            if fdef.optional:
                fields[fname] = (Optional[py_type], Field(default=None, description=desc))
            else:
                fields[fname] = (py_type, Field(description=desc))
        model = create_model(name, __doc__=s.description or None, **fields)
        building.discard(name)
        built[name] = model
        return model

    for name in parsed.schemas:
        build(name)
    return built


def load_definitions(path: Path) -> Definitions:
    raw = Path(path).read_bytes()
    try:
        parsed = DefinitionsFile.model_validate(yaml.safe_load(raw.decode("utf-8")) or {})
    except Exception as e:
        raise DefinitionsError(f"{path}: {e}") from e

    parsed.schemas = _expand_extends(parsed.schemas)
    errors = []
    for name, required in CORE_FIELDS.items():
        if name in parsed.schemas:
            missing = required - set(parsed.schemas[name].fields)
            if missing:
                errors.append(f"schemas.{name} is missing core fields {sorted(missing)}")
    if errors:
        raise DefinitionsError(f"{path}:\n  - " + "\n  - ".join(errors))

    models = _build_models(parsed)
    if parsed.report:
        for name, sec in parsed.report.sections.items():
            refs = [(f"report.sections.{name}.model", sec.model)]
            for join in sec.joins():
                refs.append((f"report.sections.{name}.join.model", join.model))
            for where, ref in refs:
                m = LIST_RE.match(ref.strip())
                base = m.group(1) if m else ref.strip()
                if base not in models:
                    raise DefinitionsError(f"{path}: {where} names unknown model '{base}'")
    return Definitions(parsed.study, parsed.classes, parsed.schemas, models, hashlib.sha256(raw).hexdigest(),
                       report=parsed.report)

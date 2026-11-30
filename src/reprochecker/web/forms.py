"""HTML form <-> Pydantic model, generated from the model's fields.

New `RunConfig` fields appear in the Config tab without UI changes:
nested models become groups, `Literal` becomes a select, `bool` a checkbox,
numbers a number input, everything else a text input. Optional fields left
empty are stored as null.
"""

from __future__ import annotations

import types
from dataclasses import dataclass, field
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel


@dataclass
class FormField:
    key: str  # dotted path, e.g. "gates.build_query"
    label: str
    kind: str  # group | select | checkbox | number | text
    value: Any = None
    help: str | None = None
    options: list[str] = field(default_factory=list)
    optional: bool = False
    step: str = "1"
    children: list["FormField"] = field(default_factory=list)


def _unwrap_optional(ann) -> tuple[Any, bool]:
    if get_origin(ann) in (Union, types.UnionType):
        args = [a for a in get_args(ann) if a is not type(None)]
        if len(args) == 1 and len(get_args(ann)) == 2:
            return args[0], True
    return ann, False


def build_fields(model: BaseModel, prefix: str = "") -> list[FormField]:
    out = []
    for name, info in type(model).model_fields.items():
        key = f"{prefix}{name}"
        value = getattr(model, name)
        label = name.replace("_", " ")
        ann, optional = _unwrap_optional(info.annotation)
        if isinstance(value, BaseModel):
            out.append(FormField(key, label, "group", help=(type(value).__doc__ or "").strip() or None,
                                 children=build_fields(value, key + ".")))
        elif get_origin(ann) is Literal:
            out.append(FormField(key, label, "select", value, info.description,
                                 options=[str(a) for a in get_args(ann)], optional=optional))
        elif ann is bool:
            out.append(FormField(key, label, "checkbox", bool(value), info.description))
        elif get_origin(ann) is list:
            out.append(FormField(key, label, "list", "\n".join(map(str, value or [])), info.description))
        elif ann in (int, float):
            out.append(FormField(key, label, "number", value, info.description, optional=optional,
                                 step="any" if ann is float else "1"))
        else:
            out.append(FormField(key, label, "text", "" if value is None else str(value), info.description,
                                 optional=optional))
    return out


def parse_form(fields: list[FormField], form: dict[str, str]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for f in fields:
        name = f.key.rsplit(".", 1)[-1]
        if f.kind == "group":
            data[name] = parse_form(f.children, form)
        elif f.kind == "checkbox":
            data[name] = f.key in form
        elif f.kind == "list":
            data[name] = [line.strip() for line in (form.get(f.key) or "").splitlines() if line.strip()]
        else:
            raw = (form.get(f.key) or "").strip()
            data[name] = None if (raw == "" and f.optional) else raw
    return data

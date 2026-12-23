"""Load `agents.yaml` and turn each entry into a callable agent.

    agents = run.agents()          # or load_agents(path, config, definitions, domain_reference)
    result = agents["query_builder"].invoke({"request": ..., "feedback": ""})

Prompts can contain two kinds of placeholders:
- `{name}`: filled at call time by the pipeline (per paper, per stage);
- `{study.key}` / `{classes.name}`: filled once from `definitions.yaml`
  (study text, or a shared label list with definitions).
- `{Schema}`: filled once from `definitions.yaml` with the schema's fields and
  their labels (nested schemas included), e.g. `Labels: {PaperAnalysis}`.
Other braces (e.g. JSON examples) are left as they are.

`output_model` names a schema from `definitions.yaml` (or a fixed pipeline
model such as ScopusQuery). `domain_reference: true` appends the run's domain
reference file to the system prompt.

- No `tools`  -> one structured call: `model.with_structured_output(Model, include_raw=True)`,
                 re-asked with the validation error up to `llm.max_parse_retries` times.
                 The model writes a `task_strategy` first (the leading field of the schema it is
                 asked for), then the fields of `Model`; it is dropped from the result.
                 Then up to `reflect_rounds` reflection rounds (`llm.reflect_rounds`, or the agent's own):
                 the conversation continues with the answer and a request to compare it with the
                 original request; the model says whether to revise it (`revise`) and, if so, gives the
                 full revised answer. A "no" ends the rounds and the earlier answer stands.
- With `tools` -> `langchain.agents.create_agent(..., response_format=Model)`.
"""

from __future__ import annotations

import hashlib
import re
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, create_model

from ..config import RunConfig
from ..definitions import Definitions
from ..models import FIXED_OUTPUT_MODELS

INPUT_RE = re.compile(r"\{([a-z_][a-z0-9_]*)\}")
DEF_RE = re.compile(r"\{((?:study|classes)\.[a-z_][a-z0-9_]*|[A-Z][A-Za-z0-9]*)\}")

# Runtime placeholders each built-in agent's prompt may use (filled by the pipeline).
AGENT_INPUTS: dict[str, set[str]] = {
    "query_builder": {"request", "feedback"},
    "abstract_screener": {"title", "abstract", "feedback"},
    "paper_analyzer": {"paper_text", "feedback"},
    "link_finder": {"paper_text", "pdf_links"},
    "availability_web_checker": {"doi_url", "page_text"},
    "link_checker": {"url", "name", "resolution", "cited_by", "title", "authors", "doi", "abstract", "datasets", "methods",
                     "method_summary"},
    "dataset_availability_checker": {"missing_datasets", "covered_datasets"},
    "description_assessor": {"datasets", "methods", "link_checks", "paper_text"},
    "report_elaborator": {"datasets", "methods", "landing_page", "link_checks"},
}

# Tool name -> factory returning a LangChain tool. Filled in as stages are migrated.
def _tool(name: str) -> Callable[[], Any]:
    def factory():
        from ..tools import FACTORIES

        return FACTORIES[name]()
    return factory


TOOL_FACTORIES: dict[str, Callable[[], Any] | None] = {"fetch_url": _tool("fetch_url"), "web_search": _tool("web_search")}


STRATEGY_FIELD = "task_strategy"
STRATEGY_DESCRIPTION = (
    "Write this field first in at most 150 words. Describe in detail how you will perform "
    "the task for this input: what should you consider, what you will look at, in which order, in plain text."
)


REFLECT_PROMPT = (
    "Compare your previous answer with the original request. How do you judge it? Would you recommend different "
    "values, or structure it in a different way? Set `revise` to true only if you would change it, and then give "
    "the complete revised answer in `revised`. Otherwise set `revise` to false and leave `revised` empty."
)


def reflection_model(model: type[BaseModel]) -> type[BaseModel]:
    """What the model returns in a reflection round: its judgement, whether to revise, and the revised answer."""
    return create_model(
        "Reflection",
        critique=(str, Field(description="Your judgement of the previous answer against the original request.")),
        revise=(bool, Field(description="True if you would change the previous answer; false to keep it as it is.")),
        revised=(Optional[model], Field(default=None, description="The complete revised answer. Empty if revise is false.")),
    )


def with_strategy(model: type[BaseModel]) -> type[BaseModel]:
    """`model` with a leading free-text `task_strategy` field, so the model plans before it answers."""
    fields: dict[str, Any] = {STRATEGY_FIELD: (str, Field(description=STRATEGY_DESCRIPTION))}
    fields.update({n: (f.annotation, f) for n, f in model.model_fields.items() if n != STRATEGY_FIELD})
    return create_model(model.__name__, __config__=model.model_config, __doc__=model.__doc__, **fields)


class AgentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_prompt: str
    prompt: str
    output_model: str
    model: str | None = None
    temperature: float | None = None
    model_kwargs: dict[str, Any] = Field(default_factory=dict)
    domain_reference: bool = False
    reflect_rounds: int | None = Field(default=None, ge=0)  # None: the run's `llm.reflect_rounds`
    context_files: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)


class AgentsFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    agents: dict[str, AgentSpec]


class AgentConfigError(ValueError):
    pass


def render(template: str, inputs: dict[str, Any]) -> str:
    """Substitute `{name}` only for names present in `inputs`; leave other braces untouched."""
    return INPUT_RE.sub(lambda m: str(inputs[m[1]]) if m[1] in inputs else m[0], template)


def render_definitions(template: str, defs: Definitions) -> str:
    return DEF_RE.sub(lambda m: defs.render(m[1]), template)


def _strip_frontmatter(text: str) -> str:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4 :].lstrip()
    return text


class Agent:
    def __init__(
        self,
        name: str,
        spec: AgentSpec,
        run_config: RunConfig,
        output_model: type[BaseModel],
        definitions: Definitions,
        base_dir: Path,
        domain_reference: Path | None,
    ):
        self.name = name
        self.spec = spec
        self.run_config = run_config
        self.output_model = output_model
        self.base_dir = base_dir
        self.domain_reference = domain_reference if spec.domain_reference else None
        self.prompt_template = render_definitions(spec.prompt, definitions)
        self._system_template = render_definitions(spec.system_prompt, definitions)

    @property
    def model_id(self) -> str:
        return self.spec.model or self.run_config.llm.default_model

    @cached_property
    def system_prompt(self) -> str:
        parts = [self._system_template.strip()]
        files = ([self.domain_reference] if self.domain_reference else []) + [
            self.base_dir / rel for rel in self.spec.context_files
        ]
        for f in files:
            parts.append(_strip_frontmatter(Path(f).read_text(encoding="utf-8")).strip())
        return "\n\n".join(parts)

    @cached_property
    def llm(self):
        from langchain.chat_models import init_chat_model

        kwargs = dict(self.spec.model_kwargs)
        temperature = self.spec.temperature if self.spec.temperature is not None else self.run_config.llm.temperature
        if temperature is not None:
            kwargs["temperature"] = temperature
        return init_chat_model(self.model_id, **kwargs)

    def render_prompt(self, inputs: dict[str, Any]) -> str:
        expected = set(INPUT_RE.findall(self.prompt_template)) & AGENT_INPUTS.get(self.name, set())
        missing = expected - inputs.keys()
        if missing:
            raise AgentConfigError(f"{self.name}: missing inputs {sorted(missing)}")
        return render(self.prompt_template, inputs)

    @property
    def reflect_rounds(self) -> int:
        own = self.spec.reflect_rounds
        return self.run_config.llm.reflect_rounds if own is None else own

    def invoke(self, inputs: dict[str, Any], *, metadata: dict[str, Any] | None = None,
               rounds: list[dict[str, Any]] | None = None) -> BaseModel:
        """The agent's answer. `rounds`, if given, is filled with what each reflection round decided."""
        run_config = {"metadata": {"agent": self.name, **(metadata or {})}, "run_name": self.name}
        messages = [SystemMessage(self.system_prompt), HumanMessage(self.render_prompt(inputs))]
        if self.spec.tools:
            return self._invoke_tool_agent(messages, run_config)
        answer = self._invoke_structured(messages, run_config)
        return self._reflect(messages, answer, run_config, rounds)

    def _reflect(self, messages: list, answer: BaseModel, run_config: dict, rounds: list[dict[str, Any]] | None) -> BaseModel:
        """Up to `reflect_rounds` rounds of 'compare the answer with the request; revise it or keep it'."""
        runnable = self.llm.with_structured_output(reflection_model(self.output_model), include_raw=False)
        for n in range(1, self.reflect_rounds + 1):
            messages = [*messages, AIMessage(answer.model_dump_json()), HumanMessage(REFLECT_PROMPT)]
            cfg = {**run_config, "metadata": {**run_config["metadata"], "reflection_round": n}}
            try:
                verdict = runnable.invoke(messages, config=cfg)
            except Exception as e:                  # a failed reflection never costs the answer already in hand
                if rounds is not None:
                    rounds.append({"round": n, "error": str(e)[:300]})
                break
            revised = verdict.revise and verdict.revised is not None
            if rounds is not None:
                rounds.append({"round": n, "critique": verdict.critique, "revised": revised})
            if not revised:
                break
            answer = verdict.revised
        return answer

    def _invoke_structured(self, messages: list, run_config: dict) -> BaseModel:
        planned = with_strategy(self.output_model)
        runnable = self.llm.with_structured_output(planned, include_raw=True)
        attempts = self.run_config.llm.max_parse_retries + 1
        last_error: Any = None
        for _ in range(attempts):
            result = runnable.invoke(messages, config=run_config)
            if result.get("parsed") is not None:
                answer = result["parsed"].model_dump(exclude={STRATEGY_FIELD})
                return self.output_model.model_validate(answer)
            last_error = result.get("parsing_error")
            raw = result.get("raw")
            messages = [
                *messages,
                raw if isinstance(raw, AIMessage) else AIMessage(str(raw)),
                HumanMessage(f"Your previous output did not validate: {last_error}. Return a corrected output."),
            ]
        raise ValueError(f"{self.name}: output failed validation after {attempts} attempts: {last_error}")

    def _invoke_tool_agent(self, messages: list, run_config: dict) -> BaseModel:
        from langchain.agents import create_agent

        tools = []
        for t in self.spec.tools:
            factory = TOOL_FACTORIES.get(t)
            if factory is None:
                raise NotImplementedError(f"Tool '{t}' is not implemented yet (agent {self.name}).")
            tools.append(factory())
        # checkpointer=False: without it the agent saves into the pipeline's checkpoint, and a resumed
        # stage gets the saved state of an earlier call back instead of an answer to this one.
        agent = create_agent(self.llm, tools, system_prompt=self.system_prompt, response_format=self.output_model,
                             checkpointer=False)
        result = agent.invoke({"messages": messages[1:]}, config=run_config)
        return result["structured_response"]


class Agents(dict[str, Agent]):
    sha256: str


def load_agents(
    path: Path,
    run_config: RunConfig,
    definitions: Definitions,
    domain_reference: Path | None = None,
) -> Agents:
    raw = Path(path).read_bytes()
    try:
        parsed = AgentsFile.model_validate(yaml.safe_load(raw.decode("utf-8")) or {})
    except Exception as e:  # pydantic.ValidationError, with field paths
        raise AgentConfigError(f"{path}: {e}") from e

    models = {**definitions.models, **FIXED_OUTPUT_MODELS}
    errors: list[str] = []
    for name, spec in parsed.agents.items():
        if spec.output_model not in models:
            errors.append(f"{name}: unknown output_model '{spec.output_model}' (known: {sorted(models)})")
        for t in spec.tools:
            if t not in TOOL_FACTORIES:
                errors.append(f"{name}: unknown tool '{t}' (known: {sorted(TOOL_FACTORIES)})")
        for rel in spec.context_files:
            if not (Path(path).parent / rel).exists():
                errors.append(f"{name}: context file not found: {rel}")
        if spec.domain_reference and domain_reference is not None and not Path(domain_reference).exists():
            errors.append(f"{name}: domain reference file not found: {domain_reference}")
        for text in (spec.system_prompt, spec.prompt):
            for ref in DEF_RE.findall(text):
                try:
                    definitions.render(ref)
                except KeyError:
                    errors.append(f"{name}: '{{{ref}}}' is not defined in definitions.yaml")
        if name in AGENT_INPUTS:
            unknown = set(INPUT_RE.findall(spec.prompt)) - AGENT_INPUTS[name]
            if unknown:
                errors.append(
                    f"{name}: prompt uses {sorted(unknown)} but the pipeline only provides {sorted(AGENT_INPUTS[name])}"
                )
    if errors:
        raise AgentConfigError(f"{path}:\n  - " + "\n  - ".join(errors))

    agents = Agents(
        {
            n: Agent(n, s, run_config, models[s.output_model], definitions, Path(path).parent, domain_reference)
            for n, s in parsed.agents.items()
        }
    )
    agents.sha256 = hashlib.sha256(raw).hexdigest()
    return agents

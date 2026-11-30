"""Where the UI finds runs.

Runs live in the default runs directory unless created elsewhere. Run
directories created in another location are remembered in
`<runs_dir>/.locations.json`, so the UI can list them and open them by name.
Paths are only used internally; pages show run names, never locations.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..runs import Run


class RunIndex:
    def __init__(self, runs_dir: Path):
        self.runs_dir = Path(runs_dir)
        self._file = self.runs_dir / ".locations.json"

    def _external(self) -> list[Path]:
        try:
            return [Path(p) for p in json.loads(self._file.read_text(encoding="utf-8"))]
        except (FileNotFoundError, ValueError):
            return []

    def remember(self, run_root: Path) -> None:
        root = Path(run_root).resolve()
        if root.parent == self.runs_dir.resolve():
            return
        paths = [p for p in self._external() if p.resolve() != root] + [root]
        self._file.write_text(json.dumps([str(p) for p in paths], indent=2), encoding="utf-8")

    def runs(self) -> list[tuple[Run, bool]]:
        """(run, is_external) for every reachable run; the first occurrence of a name wins."""
        seen: dict[str, tuple[Run, bool]] = {}
        for r in Run.list_runs(self.runs_dir):
            seen.setdefault(r.root.name, (r, False))
        for p in self._external():
            if (p / "manifest.json").exists():
                seen.setdefault(p.name, (Run(p), True))
        return sorted(seen.values(), key=lambda t: t[0].manifest["created_at"], reverse=True)

    def find(self, name: str) -> Run | None:
        default = self.runs_dir / name
        if (default / "manifest.json").exists():
            return Run(default)
        for p in self._external():
            if p.name == name and (p / "manifest.json").exists():
                return Run(p)
        return None

    def name_taken(self, name: str) -> bool:
        return self.find(name) is not None

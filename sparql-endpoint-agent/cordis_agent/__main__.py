"""CLI: python -m cordis_agent "question"   (no argument = interactive mode)"""
from __future__ import annotations

import argparse
import json

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from .agent import DEFAULT_MODEL, ask

console = Console()


def show(question: str, model: str, verbose: bool, as_json: bool) -> None:
    with console.status("thinking + querying CORDIS…"):
        ans, deps, result = ask(question, model=model)
    if as_json:
        print(json.dumps(ans.model_dump(), ensure_ascii=False, indent=2))
        return
    console.print(Panel(Markdown(ans.answer), title="Answer", border_style="green"))
    console.print(f"[dim]Interpretation:[/] {ans.interpretation}")
    if ans.rows:
        t = Table(*ans.columns, show_lines=False)
        for r in ans.rows[:25]:
            t.add_row(*[str(c)[:80] for c in r])
        console.print(t)
    for c in ans.caveats:
        console.print(f"[yellow]⚠ {c}[/]")
    console.print(Syntax(ans.sparql, "sparql", word_wrap=True))
    u = result.usage
    console.print(f"[dim]{deps.queries_run} queries · {u.input_tokens} in / {u.output_tokens} out tokens · {model}[/]")
    if verbose:
        for i, e in enumerate(deps.sparql.log, 1):
            status = e.get("error") or f"{e['rows']} rows, {e['seconds']}s"
            console.print(f"[dim]--- query {i}: {status}[/]")
            console.print(Syntax(e["query"], "sparql", word_wrap=True))


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask CORDIS in natural language.")
    ap.add_argument("question", nargs="*")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("-v", "--verbose", action="store_true", help="show every executed query")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.question:
        show(" ".join(a.question), a.model, a.verbose, a.json)
        return
    console.print("CORDIS assistant — empty line to quit.")
    while (q := console.input("[bold]> [/]").strip()):
        try:
            show(q, a.model, a.verbose, a.json)
        except Exception as e:  # keep the REPL alive
            console.print(f"[red]{type(e).__name__}: {e}[/]")


if __name__ == "__main__":
    main()

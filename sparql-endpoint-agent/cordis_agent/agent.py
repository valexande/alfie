"""pydantic-ai agent: natural-language question -> SPARQL over CORDIS -> answer."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from .endpoint import SparqlClient, SparqlError, contains_expr
from .schema import EXAMPLES, SCHEMA_GUIDE

DEFAULT_MODEL = os.environ.get("CORDIS_MODEL", "openai:gpt-5.4-mini")


@dataclass
class Deps:
    sparql: SparqlClient = field(default_factory=SparqlClient)
    max_queries: int = 12
    queries_run: int = 0
    executed_ok: list[str] = field(default_factory=list)  # raw text of queries that ran without error


class Answer(BaseModel):
    """Final answer to the user's question."""

    answer: str = Field(description="Clear answer in plain English (markdown allowed). Mention numbers explicitly.")
    interpretation: str = Field(description="One sentence: how the question was interpreted (concepts, filters, framework programme).")
    sparql: str = Field(description="The final SPARQL query whose results support the answer (exactly as executed).")
    columns: list[str] = Field(default_factory=list, description="Column names of the result table to show (may be empty).")
    rows: list[list[str]] = Field(default_factory=list, description="Up to 25 result rows to show the user (may be empty).")
    caveats: list[str] = Field(default_factory=list, description="Data-quality caveats or assumptions, e.g. missing dates, ambiguous names.")


INSTRUCTIONS = f"""You are a data analyst answering questions about EU research projects using the CORDIS
knowledge graph through SPARQL. You never guess numbers: every fact in your answer must come
from a query you executed with `run_sparql` in this conversation.

Workflow:
1. Interpret the question: identify entities (projects, organisations, countries, programmes,
   fields of science), filters, and the expected output (count, list, ranking, amount).
2. If the question names a specific entity (organisation, project acronym, topic, field of science),
   ground it first with `search_entities` to find exact labels/IRIs. Organisation names are stored in UPPER CASE.
3. Write SPARQL following the guide below. Prefer small, targeted queries. Use LIMIT.
4. If a query errors, times out or returns suspicious results (0 rows, inflated sums), fix it and retry.
   If you are unsure what properties a class has, call `describe_class`.
5. Return the final `Answer`. Put the query that produced the answer in `sparql`, and up to 25 rows of its results
   in `columns`/`rows`. State assumptions (e.g. "ongoing" = projectStatus SIGNED) in `caveats`.
If the question cannot be answered from CORDIS data, say so in the answer and explain what is missing.

{SCHEMA_GUIDE}

{EXAMPLES}
"""

SEARCH_TARGETS = {
    "project": ("?s a eurio:Project ; eurio:title ?label .", "OPTIONAL { ?s eurio:hasAcronym/eurio:shortForm ?extra }"),
    "organisation": ("?s a eurio:Organisation ; eurio:legalName ?label .",
                     "OPTIONAL { ?s eurio:hasSite/eurio:hasAddress/eurio:addressCountry ?extra }"),
    "funding_scheme": ("?s a eurio:FundingScheme ; eurio:title ?label .", "OPTIONAL { ?s eurio:identifier ?extra }"),
    "field_of_science": ("?s skosxl:prefLabel/skosxl:literalForm ?label . FILTER(lang(?label)='en')",
                         "OPTIONAL { ?s skos:broader/skosxl:prefLabel/skosxl:literalForm ?extra FILTER(lang(?extra)='en') }"),
}


def build_agent(model: str | None = None) -> Agent[Deps, Answer]:
    agent = Agent(
        model or DEFAULT_MODEL,
        deps_type=Deps,
        output_type=Answer,
        instructions=INSTRUCTIONS,
        retries=3,
    )

    @agent.tool
    def run_sparql(ctx: RunContext[Deps], query: str) -> str:
        """Execute a read-only SPARQL query against the CORDIS endpoint and return the results as a table.

        Prefixes eurio/rdfs/skos/skosxl/xsd are added automatically if missing. A LIMIT 200 is appended
        to SELECT queries without one. Only the first 50 rows are shown.
        """
        if ctx.deps.queries_run >= ctx.deps.max_queries:
            return "Query budget exhausted. Answer with the results you already have."
        ctx.deps.queries_run += 1
        try:
            res = ctx.deps.sparql.select(query)
        except SparqlError as e:
            # Returned (not ModelRetry) so slow queries don't exhaust pydantic-ai's retry limit;
            # the query budget above bounds the loop instead.
            return (f"SPARQL FAILED: {e}\nFix the query and try again. If it timed out: narrow the filters, "
                    f"aggregate in a sub-SELECT, or drop OPTIONAL joins.")
        ctx.deps.executed_ok.append(query)
        note = ""
        if not res.rows:
            note = "\nNOTE: 0 rows. Check literal spelling/case, language tags, country codes (EL, UK) and join paths."
        return f"{len(res.rows)} rows in {res.seconds:.1f}s\n{res.to_text()}{note}"

    @agent.tool
    def search_entities(ctx: RunContext[Deps], text: str, kind: str) -> str:
        """Full-text search for entities to ground names mentioned in the question.

        kind: one of "project" (title search), "organisation" (legal name), "funding_scheme"
        (programmes, topics, calls, action types) or "field_of_science" (EuroSciVoc, English).
        Returns IRI, label and an extra hint column (acronym / country / identifier / broader field).
        """
        if kind not in SEARCH_TARGETS:
            raise ModelRetry(f"kind must be one of {list(SEARCH_TARGETS)}")
        pattern, extra = SEARCH_TARGETS[kind]
        try:
            expr = contains_expr(text).replace("'", "\\'")
            q = f"""SELECT ?s ?label (SAMPLE(?extra) AS ?hint) WHERE {{
  {pattern}
  ?label bif:contains '{expr}' .
  {extra}
}} GROUP BY ?s ?label LIMIT 15"""
            res = ctx.deps.sparql.select(q)
        except SparqlError as e:
            return f"Search failed: {e}"
        return res.to_text(max_rows=15)

    @agent.tool
    def describe_class(ctx: RunContext[Deps], class_name: str) -> str:
        """List the properties actually used by instances of a EURIO class (sampled from 500 instances),
        with usage counts and an example value. class_name is the local name, e.g. "ProjectDeliverable"."""
        name = class_name.split("#")[-1].split(":")[-1]
        if not name.isidentifier():
            raise ModelRetry("class_name must be a EURIO local name such as 'Grant'.")
        q = f"""SELECT ?property (COUNT(*) AS ?uses) (SAMPLE(?o) AS ?example) WHERE {{
  {{ SELECT ?s WHERE {{ ?s a eurio:{name} }} LIMIT 500 }}
  ?s ?property ?o .
}} GROUP BY ?property ORDER BY DESC(?uses)"""
        try:
            return ctx.deps.sparql.select(q).to_text(max_cell=100)
        except SparqlError as e:
            return f"Failed: {e}"

    @agent.output_validator
    def sparql_was_executed(ctx: RunContext[Deps], output: Answer) -> Answer:
        """The query shown to the user must be one that actually ran (models sometimes 'retype' it slightly)."""
        norm = lambda q: re.sub(r"\s+", " ", q).strip()
        if ctx.deps.executed_ok and norm(output.sparql) not in {norm(q) for q in ctx.deps.executed_ok}:
            raise ModelRetry("The `sparql` field must be copied EXACTLY from a query you executed successfully with "
                             "run_sparql (character for character). Do not edit or retype it.")
        return output

    return agent


def ask(question: str, model: str | None = None, deps: Deps | None = None):
    """Run the agent once. Returns (Answer, Deps, run result)."""
    deps = deps or Deps()
    result = build_agent(model).run_sync(question, deps=deps)
    return result.output, deps, result

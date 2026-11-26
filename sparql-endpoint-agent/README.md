# CORDIS conversational agent: proof of concept

The agent takes a question in natural language. It works out which CORDIS concepts the question is about, writes SPARQL, runs it on the public CORDIS endpoint (`https://cordis.europa.eu/datalab/sparql`), fixes failing queries itself, and returns an answer with the query and a results table.

It is built on **pydantic-ai** with an OpenAI model (default `openai:gpt-5.4-mini`; set it with `--model` or `CORDIS_MODEL`).

## Run

```bash
nix-shell                                   # python 3.12 + uv (NixOS); elsewhere any Python ≥3.11
uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt
cp .env.example .env                        # then put your OpenAI key in it (git-ignored)

.venv/bin/python -m cordis_agent "Which Dutch universities coordinated the most Horizon Europe projects?"
.venv/bin/python -m cordis_agent -v "..."    # also print every query the agent ran
.venv/bin/python -m cordis_agent             # interactive mode
.venv/bin/python -m cordis_agent --json "..."  # structured output

.venv/bin/python eval/run_eval.py            # benchmark (16 questions, reference SPARQL)
.venv/bin/python eval/run_eval.py --model openai:gpt-5.5 --only q10 q13
```

## How it works

```
question ──► pydantic-ai Agent (instructions = curated EURIO guide + verified example queries)
               │  tools
               ├─ search_entities(text, kind)   ground names: project / organisation / funding_scheme / field_of_science
               ├─ describe_class(name)          live property profile of a EURIO class
               └─ run_sparql(query)             read-only, auto PREFIX + LIMIT, errors fed back via ModelRetry
             ──► Answer {answer, interpretation, sparql, columns, rows, caveats}   (typed pydantic output)
```

| File | Purpose |
|---|---|
| `cordis_agent/endpoint.py` | SPARQL client: rejects updates, adds prefixes and a default LIMIT, sets timeouts, logs queries |
| `cordis_agent/schema.py` | **Curated schema guide**: classes, join paths, value vocabularies, Virtuoso rules, data gaps, verified examples |
| `cordis_agent/agent.py` | pydantic-ai agent, tools, typed `Answer` output |
| `cordis_agent/__main__.py` | CLI |
| `eval/questions.yaml` | 16 questions at 3 difficulty levels, with reference SPARQL |
| `eval/run_eval.py` | Runs the agent, **re-executes its final query**, and compares the result with the reference |
| `docs/flow.md` | Technical flow diagrams (Mermaid) with real traces |
| `docs/demo/demo-output.txt` | CLI output for two demo questions |
| `cordis_agent/discover.py` | *Experimental, not used by the agent yet:* automatic schema discovery for any endpoint (next step: generic endpoint + VoID validation) |

The schema guide does most of the work. The ontology on the endpoint has class labels and comments, but nothing tells a model *how to reach* common concepts. A typical example is "which framework programme is this project in". The guide fills that gap. Every path and example in it was checked against live data.

## Endpoint and data findings (input to the enhancement work)

Found while probing the endpoint (Nov 2026):

1. **No framework-programme property.** FP7 / H2020 / Horizon Europe can only be told apart by the prefix of the topic identifier (`FP7_`, `H2020_`, `HORIZON_`). `hasFundingSchemeProgramme` is filled in mostly for Horizon Europe. 1,486 projects have no topic at all.
2. **Dangling organisation IRIs.** 1,021 organisation IRIs used by `eurio:isRoleOf` (16,180 roles) have no triples. This includes CEA, the 2nd-largest H2020 recipient (€662M). A naive "top organisations" query drops them without warning. The name survives only inside the role's `rdfs:label` string.
3. **Country codes are EU codes, not ISO.** `EL` for Greece and `UK` for the United Kingdom. `hasISOCountryCode` / `hasEUCountryCode` point to resources with no literal value.
4. **Multi-valued nodes inflate SUMs.** Projects can have several Acronym nodes, and labels are multilingual. A SUM over payments joined to acronyms gave 4× the real amount for GrapheneCore3. Aggregation has to happen in sub-queries.
5. **EuroSciVoc labels are SKOS-XL in many languages.** They need `skosxl:prefLabel/skosxl:literalForm` and `FILTER(lang(?l)="en")`.
6. **Validation noise in the data.** 12,230 `v:hasShaclError` triples are mixed into the instance data.
7. **Incomplete dates.** 962 projects have no `startDate`.
8. **What works well.** The endpoint answers typical analytical queries in about 1 s. Virtuoso `bif:contains` full-text search works on titles, abstracts and names, and is fast enough for interactive entity grounding.

Recommended endpoint enhancements follow from these: a framework-programme property, repairing the dangling organisations, literal ISO codes, a published query cookbook or VoID/SHACL shapes with join paths, and moving SHACL errors to a separate graph.

## Evaluation

16 questions at 3 levels (1 = lookup, 2 = joins/filters, 3 = multi-hop aggregation and name grounding). A question passes only if the agent's **final SPARQL, re-executed**, gives the reference answer.

| Run (24 Nov 2026) | Score | Notes |
|---|---|---|
| gpt-5.4-mini, first version | 13/16 | guide gaps: fan-out SUM, mixed-case cities, retry crash |
| gpt-5.4-mini, guide fixed | 15/16 | |
| gpt-5.5, guide fixed | 15/16 | |
| gpt-5.4-mini, final full run | **14/16** | q08 ambiguous wording (exact phrase vs both words); q10 dedup-by-value bug → guide rule fixed, q10 then passed 2/2 retests |

Levels 1–2 pass consistently; all misses are level 3. Results vary by one or two questions between identical runs (the model isn't deterministic), so treat ±1 as noise.
Final full run: about 164k input / 9k output tokens for 16 questions, 12 s and 1.2 SPARQL queries per question on average.

Safeguards added because of evaluation findings:
- **Output validator** (pydantic-ai `output_validator`): the SPARQL shown to the user must be exactly a query that ran successfully. Once, the model reported a re-typed query (`"_MSCA"` instead of `"MSCA"`) that returned nothing, even though its numbers were right.
- SPARQL errors are returned to the model as text, not raised as `ModelRetry`, so slow queries can't exhaust the retry limit. A 12-query budget bounds the loop.

Per-question answers, queries, timings and token counts are in `eval/results/*.json`. The log of the final run is in `eval/results/final-run.log`.

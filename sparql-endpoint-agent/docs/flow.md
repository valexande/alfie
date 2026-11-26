# CORDIS NL→SPARQL agent: technical flow

Stack: Python 3.12 · pydantic-ai 2.73 · OpenAI `gpt-5.4-mini` · CORDIS SPARQL endpoint (Virtuoso) `https://cordis.europa.eu/datalab/sparql`

## 1. Components

```mermaid
flowchart LR
    subgraph CLI["CLI  python -m cordis_agent"]
        Q[/"question (text)"/]
        OUT[/"answer + table + caveats + SPARQL"/]
    end

    subgraph AGENT["cordis_agent/agent.py  (pydantic-ai Agent)"]
        SYS["instructions<br/>= workflow rules<br/>+ schema guide (schema.py)<br/>+ 6 verified example queries"]
        LLM(("OpenAI<br/>gpt-5.4-mini"))
        T1["tool: search_entities(text, kind)<br/>kind = project | organisation |<br/>funding_scheme | field_of_science"]
        T2["tool: describe_class(name)<br/>live property profile"]
        T3["tool: run_sparql(query)"]
        ANS["output_type = Answer (pydantic)<br/>answer, interpretation, sparql,<br/>columns, rows, caveats"]
    end

    subgraph EP["cordis_agent/endpoint.py  SparqlClient"]
        PREP["prepare()<br/>1. reject INSERT/DELETE/DROP...<br/>2. add missing PREFIX lines<br/>3. append LIMIT 200 if missing"]
        HTTP["HTTP POST, 120 s timeout<br/>Accept: sparql-results+json"]
        LOG[("query log<br/>(shown with -v)")]
    end

    CORDIS[("CORDIS Virtuoso<br/>80k projects, 72k orgs,<br/>399k roles, 420k publications")]

    Q --> SYS --> LLM
    LLM <--> T1 & T2 & T3
    T1 & T2 & T3 --> PREP --> HTTP --> CORDIS
    HTTP --> LOG
    LLM --> ANS --> OUT
```

## 2. Example A: simple question, one query (real run, eval q06)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant C as CLI
    participant A as pydantic-ai Agent
    participant L as gpt-5.4-mini
    participant R as run_sparql tool
    participant S as SparqlClient
    participant V as CORDIS endpoint

    U->>C: How many Horizon Europe projects<br/>are coordinated by organisations in Greece?
    C->>A: agent.run_sync(question, deps=Deps())
    A->>L: system = rules + schema guide + examples<br/>user = question<br/>tools = search_entities, describe_class, run_sparql

    Note over L: Maps words to the graph using the guide<br/>Horizon Europe = topic id starts with HORIZON_<br/>coordinated = roleLabel coordinator<br/>Greece = addressCountry EL (EU code, not GR)

    L->>R: run_sparql(query)
    Note right of L: SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE {<br/>?p eurio:isFundedBy/eurio:hasFundingSchemeTopic/eurio:identifier ?topic .<br/>FILTER(STRSTARTS(?topic, "HORIZON_"))<br/>?role eurio:isInvolvedIn ?p .<br/>?role eurio:roleLabel "coordinator" .<br/>?role eurio:isRoleOf/eurio:hasSite/eurio:hasAddress/eurio:addressCountry "EL" }
    R->>S: select(query)
    S->>S: prepare(): read-only check OK,<br/>prepend PREFIX eurio, LIMIT not needed (aggregate)
    S->>V: POST /datalab/sparql
    V-->>S: JSON bindings n = 423  (1.0 s)
    S-->>R: QueryResult(columns=[n], rows=[[423]])
    R-->>L: "1 rows in 1.0s / n / 423"

    L-->>A: Answer(answer="There are 423 Horizon Europe projects...",<br/>interpretation, sparql, rows=[[423]], caveats)
    A->>A: pydantic validates Answer (retry if malformed)
    A-->>C: result.output
    C-->>U: Answer panel + table + caveats + SPARQL + query/token counts
```

## 3. Example B: entity grounding (eval q14)

The final query and the answer 300 come from a real run. The two search calls show the grounding step. Their results were checked directly against the endpoint: the English name finds nothing, and only the Dutch legal name matches. The eval log doesn't record which search terms the agent used in that run.

```mermaid
sequenceDiagram
    autonumber
    participant L as gpt-5.4-mini
    participant T as tools
    participant V as CORDIS endpoint

    Note over L: Q: In how many Horizon Europe projects has<br/>Delft University of Technology participated?<br/>Names are stored in UPPER CASE and often in Dutch,<br/>so exact match on the English name would return 0 rows

    L->>T: search_entities("Delft University Technology", "organisation")
    T->>V: SELECT ?s ?label ... WHERE {<br/>?s a eurio:Organisation . ?s eurio:legalName ?label .<br/>?label bif:contains '"Delft" AND "University" AND "Technology"' }
    Note over T,V: bif:contains = Virtuoso full-text index, ~1 s
    V-->>T: no hit for the English words
    L->>T: search_entities("Technische Universiteit Delft", "organisation")
    V-->>T: organisations/2c80a621-...  TECHNISCHE UNIVERSITEIT DELFT  NL
    T-->>L: IRI + label + country

    L->>T: run_sparql: COUNT(DISTINCT ?p) WHERE {<br/>VALUES ?org { organisations/2c80a621-... }<br/>?role eurio:isRoleOf ?org . ?role eurio:isInvolvedIn ?p .<br/>?p ...topic... FILTER(STRSTARTS(?topicId, "HORIZON_")) }
    V-->>T: 300
    T-->>L: n = 300
    Note over L: Answer: 300 Horizon Europe projects, any role
```

## 4. Example C: self-correction after a bad result (real run, eval q15)

```mermaid
sequenceDiagram
    autonumber
    participant L as gpt-5.4-mini
    participant T as run_sparql
    participant V as CORDIS endpoint

    Note over L: Q: Which 5 Italian cities host the most<br/>organisations participating in FP7 projects?

    L->>T: query 1: GROUP BY ?city (raw addressLocality)
    T->>V: execute
    V-->>T: Roma 142, ROMA 142, MILANO 125, Milano 99, Torino 64
    T-->>L: table

    Note over L: Same city appears twice with different case.<br/>Schema guide rule 11: city strings are<br/>inconsistently cased, group by UCASE(?city)

    L->>T: query 2: sub-SELECT DISTINCT ?org (UCASE(STR(?cityRaw)) AS ?city)<br/>then COUNT(DISTINCT ?org) GROUP BY ?city
    T->>V: execute
    V-->>T: ROMA 282, MILANO 225, TORINO 119, GENOVA 61, FIRENZE 55
    T-->>L: table
    Note over L: Answer + caveat "city names normalised to upper case"
```

## 5. Error path inside run_sparql

```mermaid
flowchart TD
    A["LLM calls run_sparql(query)"] --> B{queries_run >= 12?}
    B -- yes --> B1["return: Query budget exhausted,<br/>answer with what you have"]
    B -- no --> C["SparqlClient.prepare()"]
    C --> D{write operation?<br/>INSERT / DELETE / DROP ...}
    D -- yes --> E1["SparqlError: read-only"]
    D -- no --> F["add PREFIXes + LIMIT 200 → POST"]
    F --> G{response}
    G -- "HTTP 4xx/5xx<br/>(e.g. Virtuoso SP030 syntax error)" --> E2["SparqlError: HTTP 400 + message"]
    G -- "timeout > 120 s" --> E3["SparqlError: timed out, simplify"]
    G -- "200, 0 rows" --> H1["return table + hint:<br/>check case, lang tags,<br/>country codes EL / UK, join path"]
    G -- "200, rows" --> H2["return first 50 rows as text"]
    E1 & E2 & E3 --> R["returned to LLM as text:<br/>SPARQL FAILED + reason + how to fix"]
    R --> A2["LLM rewrites the query and calls again"]
    H1 --> A2
    H2 --> Z["LLM answers or refines"]
```

## 6. Evaluation harness (`eval/run_eval.py`)

```mermaid
flowchart LR
    Y[("eval/questions.yaml<br/>16 questions, levels 1-3<br/>each with reference SPARQL<br/>+ check type")]
    Y --> REF["run reference SPARQL<br/>e.g. q06 → 423"]
    Y --> AG["run agent on question"]
    AG --> FQ["take Answer.sparql<br/>and RE-EXECUTE it<br/>(model cannot fake numbers)"]
    REF --> CMP{"compare"}
    FQ --> CMP
    CMP -- "scalar: within 1%" --> P[PASS / FAIL]
    CMP -- "set: recall >= 0.8" --> P
    CMP -- "ranking: 4 of top 5" --> P
    P --> J[("eval/results/model-timestamp.json<br/>answer, sparql, queries, errors,<br/>tokens, seconds")]
```

Current results (24 Nov 2026): `gpt-5.4-mini` 15/16, `gpt-5.5` 15/16. Level 1 and 2 questions: all correct. Each model misses one level-3 question.

## 7. Planned (not built yet): generic endpoint + VoID validation

```mermaid
flowchart TD
    CFG[/"--endpoint URL  (required)<br/>--ontology file|URL  --void void.ttl<br/>--examples examples.ttl  --notes notes.md"/]
    CFG --> ON["rdflib: ontology labels + comments"]
    CFG --> VO["VoID (void-generator or profiler)<br/>Project --isFundedBy--> Grant ..."]
    CFG --> EX["SHACL examples + sh:prefix<br/>(sparql-llm loaders)"]
    ON & VO --> SH["sparql-llm: class shapes for the prompt"]
    VO --> VAL["sparql-llm validate_sparql_with_void()"]
    SH & EX --> PROMPT["agent instructions"]
    VAL --> RS["run_sparql: validate BEFORE executing<br/>e.g. OrganisationRole has no eurio:country<br/>→ error back to LLM, no endpoint call"]
```

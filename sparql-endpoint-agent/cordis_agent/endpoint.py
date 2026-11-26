"""Thin, read-only SPARQL client (works with any SPARQL 1.1 endpoint; Virtuoso extras detected)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import httpx

DEFAULT_ENDPOINT = "https://cordis.europa.eu/datalab/sparql"

WELL_KNOWN_PREFIXES = {
    "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
    "owl": "http://www.w3.org/2002/07/owl#",
    "xsd": "http://www.w3.org/2001/XMLSchema#",
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "skosxl": "http://www.w3.org/2008/05/skos-xl#",
    "dcterms": "http://purl.org/dc/terms/",
    "dc": "http://purl.org/dc/elements/1.1/",
    "foaf": "http://xmlns.com/foaf/0.1/",
    "schema": "http://schema.org/",
    "dcat": "http://www.w3.org/ns/dcat#",
    "prov": "http://www.w3.org/ns/prov#",
    "vcard": "http://www.w3.org/2006/vcard/ns#",
    "geo": "http://www.w3.org/2003/01/geo/wgs84_pos#",
    "org": "http://www.w3.org/ns/org#",
    "adms": "http://www.w3.org/ns/adms#",
    "euvoc": "http://publications.europa.eu/ontology/euvoc#",
    "eurio": "http://data.europa.eu/s66#",  # CORDIS (default endpoint)
}

_WRITE_OPS = re.compile(r"\b(INSERT|DELETE|LOAD|CLEAR|DROP|CREATE|COPY|MOVE|ADD)\b\s", re.I)
_HAS_LIMIT = re.compile(r"\bLIMIT\s+\d+\s*(OFFSET\s+\d+\s*)?$", re.I)
_STRINGS = re.compile(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|<[^>\s]*>')


class SparqlError(Exception):
    pass


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[str]]
    seconds: float

    def to_text(self, max_rows: int = 50, max_cell: int = 160) -> str:
        if not self.rows:
            return "(no rows)"
        out = [" | ".join(self.columns)]
        for r in self.rows[:max_rows]:
            out.append(" | ".join(c if len(c) <= max_cell else c[:max_cell] + "…" for c in r))
        if len(self.rows) > max_rows:
            out.append(f"... {len(self.rows) - max_rows} more rows not shown")
        return "\n".join(out)


@dataclass
class SparqlClient:
    endpoint: str = DEFAULT_ENDPOINT
    timeout: float = 120.0
    default_limit: int = 200
    prefixes: dict[str, str] = field(default_factory=lambda: dict(WELL_KNOWN_PREFIXES))
    log: list[dict] = field(default_factory=list)

    def prepare(self, query: str, add_limit: bool = True) -> str:
        q = query.strip().rstrip(";")
        bare = _STRINGS.sub("", q)
        if _WRITE_OPS.search(bare):
            raise SparqlError("Only read-only queries (SELECT/ASK/DESCRIBE/CONSTRUCT) are allowed.")
        declared = set(re.findall(r"PREFIX\s+([\w\-]*):", q, re.I))
        used = set(re.findall(r"(?<![\w:#\-])([A-Za-z][\w\-]*):(?!//)", bare)) - declared - {"bif", "sql", "http", "https"}
        missing = [f"PREFIX {p}: <{self.prefixes[p]}>" for p in sorted(used) if p in self.prefixes]
        if missing:
            q = "\n".join(missing) + "\n" + q
        if add_limit and re.search(r"\bSELECT\b", q, re.I) and not _HAS_LIMIT.search(q):
            q += f"\nLIMIT {self.default_limit}"
        return q

    def _post(self, q: str, accept: str) -> httpx.Response:
        try:
            resp = httpx.post(self.endpoint, data={"query": q}, headers={"Accept": accept}, timeout=self.timeout)
        except httpx.TimeoutException as e:
            self.log.append({"query": q, "error": "timeout"})
            raise SparqlError(f"Endpoint timed out after {self.timeout:.0f}s; simplify the query.") from e
        except httpx.HTTPError as e:
            self.log.append({"query": q, "error": str(e)})
            raise SparqlError(f"Connection error: {e}") from e
        if resp.status_code != 200:
            msg = re.sub(r"\s+", " ", resp.text)[:600]
            self.log.append({"query": q, "error": msg})
            raise SparqlError(f"HTTP {resp.status_code}: {msg}")
        return resp

    def select(self, query: str, add_limit: bool = True) -> QueryResult:
        q = self.prepare(query, add_limit)
        t0 = time.monotonic()
        data = self._post(q, "application/sparql-results+json").json()
        dt = time.monotonic() - t0
        if "boolean" in data:
            res = QueryResult(["ask"], [[str(data["boolean"]).lower()]], dt)
        else:
            cols = data["head"]["vars"]
            rows = [[b.get(c, {}).get("value", "") for c in cols] for b in data["results"]["bindings"]]
            res = QueryResult(cols, rows, dt)
        self.log.append({"query": q, "rows": len(res.rows), "seconds": round(dt, 2)})
        return res

    def construct(self, query: str) -> str:
        return self._post(self.prepare(query, add_limit=False), "text/turtle").text


def contains_expr(text: str) -> str:
    """Build a safe Virtuoso bif:contains expression: all words, AND-ed, quoted."""
    words = [w for w in re.findall(r"[\w\-]+", text, re.U) if len(w) > 1]
    if not words:
        raise SparqlError("Search text has no usable words.")
    return " AND ".join(f'"{w}"' for w in words[:6])

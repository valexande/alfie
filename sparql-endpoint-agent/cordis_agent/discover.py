"""Automatic schema discovery for any SPARQL endpoint.

Two sources, merged into one `Schema`:
  1. Ontology (TBox): classes/properties with labels, comments, domain/range, subclass links.
     Taken from an RDF file or URL, a separate ontology SPARQL endpoint, or the data endpoint.
  2. Data profile (ABox): for the most populated classes, sample instances and record which
     properties are really used, how often, what they point to (class of the object / datatype /
     language tags), an example value, and the value list of enum-like literal properties.

The result is cached as JSON in .cache/ and rendered as compact markdown for the agent prompt.
"""
from __future__ import annotations

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import rdflib
from rdflib.namespace import OWL, RDF, RDFS

from .endpoint import WELL_KNOWN_PREFIXES, SparqlClient, SparqlError

CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache"
VANN_PREFIX = rdflib.URIRef("http://purl.org/vocab/vann/preferredNamespacePrefix")
SKIP_NS = ("http://www.openlinksw.com/", "http://www.w3.org/2002/07/owl#", "http://www.w3.org/2000/01/rdf-schema#",
           "http://www.w3.org/1999/02/22-rdf-syntax-ns#", "http://www.w3.org/ns/sparql-service-description#",
           "http://rdfs.org/ns/void#")
ONTOLOGY_CONSTRUCT = """CONSTRUCT { ?s ?p ?o } WHERE {
  VALUES ?t { owl:Class rdfs:Class owl:ObjectProperty owl:DatatypeProperty rdf:Property owl:Ontology owl:AnnotationProperty }
  ?s a ?t ; ?p ?o .
  FILTER(?p IN (rdf:type, rdfs:label, rdfs:comment, rdfs:domain, rdfs:range, rdfs:subClassOf,
                owl:inverseOf, skos:definition, <http://purl.org/vocab/vann/preferredNamespacePrefix>))
} LIMIT 50000"""


@dataclass
class PropInfo:
    iri: str
    label: str = ""
    comment: str = ""
    domain: list[str] = field(default_factory=list)
    range: list[str] = field(default_factory=list)
    # data profile (per class)
    coverage: float | None = None          # share of sampled instances that have it
    targets: list[str] = field(default_factory=list)   # classes of IRI objects
    datatype: str = ""
    langs: int = 0
    example: str = ""
    values: list[str] = field(default_factory=list)    # enum-like literal values


@dataclass
class ClassInfo:
    iri: str
    label: str = ""
    comment: str = ""
    count: int | None = None
    parents: list[str] = field(default_factory=list)
    props: list[PropInfo] = field(default_factory=list)


@dataclass
class Schema:
    endpoint: str
    prefixes: dict[str, str]
    fulltext: str                     # "virtuoso" | "none"
    classes: list[ClassInfo]
    properties: dict[str, PropInfo]   # ontology-level property docs

    # ---------- serialisation ----------
    def save(self, path: Path) -> None:
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: Path) -> "Schema":
        d = json.loads(path.read_text())
        d["classes"] = [ClassInfo(**{**c, "props": [PropInfo(**p) for p in c["props"]]}) for c in d["classes"]]
        d["properties"] = {k: PropInfo(**v) for k, v in d["properties"].items()}
        return cls(**d)

    # ---------- helpers ----------
    def q(self, iri: str) -> str:
        """Compact an IRI with the known prefixes."""
        for p, ns in sorted(self.prefixes.items(), key=lambda kv: -len(kv[1])):
            if iri.startswith(ns) and re.fullmatch(r"[\w\-]+", iri[len(ns):] or "-"):
                return f"{p}:{iri[len(ns):]}"
        return f"<{iri}>"

    def find_class(self, name: str) -> ClassInfo | None:
        name = name.strip("<>")
        for c in self.classes:
            if name in (c.iri, self.q(c.iri)) or c.iri.rsplit("#", 1)[-1].rsplit("/", 1)[-1] == name:
                return c
        return None

    # ---------- rendering for the prompt ----------
    def render_class(self, c: ClassInfo, max_props: int = 30, full: bool = False) -> str:
        head = f"### {self.q(c.iri)}"
        if c.count is not None:
            head += f"  ({c.count:,} instances)"
        if c.parents:
            head += "  subClassOf " + ", ".join(self.q(p) for p in c.parents)
        lines = [head]
        if c.comment:
            lines.append(f"  {c.comment[: (400 if full else 160)]}")
        for p in c.props[:max_props]:
            doc = self.properties.get(p.iri)
            if p.targets:
                obj = "→ " + " | ".join(self.q(t) for t in p.targets[:3])
            elif p.datatype or p.example:
                obj = "literal " + (self.q(p.datatype) if p.datatype else "")
                if p.langs > 1:
                    obj += f" [{p.langs} languages: FILTER(lang(?x)='en')]"
            else:
                obj = "→ IRI (untyped)"
            cov = f"{p.coverage:.0%}" if p.coverage is not None else "?"
            line = f"  - {self.q(p.iri)} {obj} ({cov})"
            if p.values:
                line += " values: " + " | ".join(f'"{v}"' for v in p.values)
            elif p.example and not p.targets:
                ex = p.example if len(p.example) < 60 else p.example[:57] + "…"
                line += f' e.g. "{ex}"'
            if full and doc and doc.comment:
                line += f" — {doc.comment[:200]}"
            lines.append(line)
        return "\n".join(lines)

    def render(self, max_props: int = 25) -> str:
        pre = "\n".join(f"PREFIX {p}: <{ns}>" for p, ns in self.prefixes.items())
        body = "\n\n".join(self.render_class(c, max_props) for c in self.classes if c.props or c.count)
        ft = ("Virtuoso full-text available: ?lit bif:contains '\"word1\" AND \"word2\"' (fast; prefer over REGEX)."
              if self.fulltext == "virtuoso" else "No full-text index detected: use FILTER(CONTAINS(LCASE(STR(?x)), \"word\")) on narrowed sets.")
        return (f"Endpoint: {self.endpoint}\n{ft}\n\nPrefixes (added automatically when used):\n{pre}\n\n"
                f"Classes, by instance count. Each line: property, object type (→ class or literal datatype), "
                f"share of sampled instances having it, enum values or an example.\n\n{body}")


# ====================================================================================
def _load_ontology(client: SparqlClient, ontology: str | None, ontology_endpoint: str | None) -> rdflib.Graph:
    g = rdflib.Graph()
    if ontology:
        g.parse(ontology)  # file path or URL; format guessed from extension / content type
        return g
    src = SparqlClient(endpoint=ontology_endpoint, timeout=client.timeout) if ontology_endpoint else client
    try:
        g.parse(data=src.construct(ONTOLOGY_CONSTRUCT), format="turtle")
    except (SparqlError, Exception) as e:  # endpoint without ontology triples is fine
        print(f"[discover] no ontology from endpoint ({e.__class__.__name__}); using data profile only")
    return g


def _txt(g: rdflib.Graph, s, p) -> str:
    vals = list(g.objects(s, p))
    en = [v for v in vals if getattr(v, "language", None) in (None, "en")]
    return str((en or vals)[0]) if vals else ""


def _prefixes(g: rdflib.Graph, iris: list[str], extra: dict[str, str]) -> dict[str, str]:
    prefixes: dict[str, str] = {}
    # declared preferred prefixes (vann)
    for s, o in g.subject_objects(VANN_PREFIX):
        for ns in {i.rsplit("#", 1)[0] + "#" if "#" in i else i.rsplit("/", 1)[0] + "/" for i in iris}:
            if str(s).rstrip("#/") == ns.rstrip("#/") or ns.startswith(str(s).rstrip("#/")):
                prefixes[str(o)] = ns
    # well-known ones that are actually used
    for p, ns in WELL_KNOWN_PREFIXES.items():
        if any(i.startswith(ns) for i in iris):
            prefixes.setdefault(p, ns)
    # anything still frequent gets a generated prefix
    counts: dict[str, int] = {}
    for i in iris:
        ns = i.rsplit("#", 1)[0] + "#" if "#" in i else i.rsplit("/", 1)[0] + "/"
        counts[ns] = counts.get(ns, 0) + 1
    for ns, _ in sorted(counts.items(), key=lambda kv: -kv[1]):
        if ns in prefixes.values():
            continue
        base = re.sub(r"[^a-z0-9]", "", ns.rstrip("#/").rsplit("/", 1)[-1].lower())[:8] or "ns"
        if not base[0].isalpha():
            base = "ns" + base
        name, k = base, 1
        while name in prefixes:
            name, k = f"{base}{k}", k + 1
        prefixes[name] = ns
    prefixes.update(extra)
    return prefixes


def _profile_class(client: SparqlClient, c: ClassInfo, sample: int) -> None:
    samp = f"{{ SELECT ?s WHERE {{ ?s a <{c.iri}> }} LIMIT {sample} }}"
    base = client.select(f"""SELECT ?p (COUNT(DISTINCT ?s) AS ?subj) (COUNT(DISTINCT ?o) AS ?distinct)
  (SAMPLE(?o) AS ?ex) (SUM(IF(isLiteral(?o),1,0)) AS ?lits) (COUNT(*) AS ?n)
WHERE {{ {samp} ?s ?p ?o }} GROUP BY ?p ORDER BY DESC(?subj)""", add_limit=False)
    nsub = max((int(r[1]) for r in base.rows), default=0) or 1
    # number of sampled subjects = subjects having rdf:type (all of them)
    for r in base.rows:
        if r[0] == str(RDF.type):
            nsub = int(r[1])
    props = {r[0]: PropInfo(iri=r[0], coverage=int(r[1]) / nsub, example=r[3]) for r in base.rows
             if r[0] != str(RDF.type) and not r[0].startswith(SKIP_NS[0])}
    distinct = {r[0]: int(r[2]) for r in base.rows}
    literal = {r[0] for r in base.rows if int(r[4]) > 0}

    tgt = client.select(f"""SELECT ?p ?t (COUNT(*) AS ?n) WHERE {{ {samp} ?s ?p ?o FILTER(isIRI(?o))
  ?o a ?t }} GROUP BY ?p ?t ORDER BY ?p DESC(?n)""", add_limit=False)
    for p, t, _ in tgt.rows:
        if p in props and len(props[p].targets) < 3 and not t.startswith(SKIP_NS):
            props[p].targets.append(t)

    if literal:
        lit = client.select(f"""SELECT ?p (SAMPLE(DATATYPE(?o)) AS ?dt) (COUNT(DISTINCT LANG(?o)) AS ?langs)
WHERE {{ {samp} ?s ?p ?o FILTER(isLiteral(?o)) }} GROUP BY ?p""", add_limit=False)
        for p, dt, langs in lit.rows:
            if p in props:
                props[p].datatype, props[p].langs = dt, int(langs or 0)
    # enum-like literals: few distinct values in the sample → fetch the value list over the whole class
    for p in props.values():
        if p.iri in literal and distinct[p.iri] <= 12 and p.langs <= 1 and not p.datatype.endswith(("date", "dateTime")):
            try:
                vals = client.select(f"SELECT ?v (COUNT(*) AS ?n) WHERE {{ ?s a <{c.iri}> ; <{p.iri}> ?v }} "
                                     f"GROUP BY ?v ORDER BY DESC(?n) LIMIT 16", add_limit=False)
                if len(vals.rows) <= 15:
                    p.values = [v for v, _ in vals.rows]
            except SparqlError:
                pass
    c.props = sorted(props.values(), key=lambda p: -(p.coverage or 0))


def discover(endpoint: str, ontology: str | None = None, ontology_endpoint: str | None = None,
             max_classes: int = 40, sample: int = 300, extra_prefixes: dict[str, str] | None = None,
             refresh: bool = False, verbose: bool = True) -> Schema:
    key = hashlib.sha1(json.dumps([endpoint, ontology, ontology_endpoint, max_classes, sample]).encode()).hexdigest()[:12]
    cache = CACHE_DIR / f"schema-{key}.json"
    if cache.exists() and not refresh:
        s = Schema.load(cache)
        s.prefixes.update(extra_prefixes or {})
        return s
    log = print if verbose else (lambda *a, **k: None)
    client = SparqlClient(endpoint=endpoint, timeout=180)

    log(f"[discover] ontology from {ontology or ontology_endpoint or endpoint}")
    g = _load_ontology(client, ontology, ontology_endpoint)
    onto_classes = {str(c) for t in (OWL.Class, RDFS.Class) for c in g.subjects(RDF.type, t) if isinstance(c, rdflib.URIRef)}
    onto_props: dict[str, PropInfo] = {}
    for t in (OWL.ObjectProperty, OWL.DatatypeProperty, RDF.Property, OWL.AnnotationProperty):
        for p in g.subjects(RDF.type, t):
            if isinstance(p, rdflib.URIRef):
                onto_props[str(p)] = PropInfo(
                    iri=str(p), label=_txt(g, p, RDFS.label), comment=_txt(g, p, RDFS.comment),
                    domain=[str(d) for d in g.objects(p, RDFS.domain) if isinstance(d, rdflib.URIRef)],
                    range=[str(r) for r in g.objects(p, RDFS.range) if isinstance(r, rdflib.URIRef)])
    log(f"[discover] ontology: {len(onto_classes)} classes, {len(onto_props)} properties")

    log("[discover] counting instances per class")
    counts: dict[str, int] = {}
    try:
        res = client.select("SELECT ?c (COUNT(?s) AS ?n) WHERE { ?s a ?c } GROUP BY ?c ORDER BY DESC(?n)", add_limit=False)
        counts = {c: int(n) for c, n in res.rows if not c.startswith(SKIP_NS)}
    except SparqlError as e:
        log(f"[discover] class count failed ({e}); falling back to ontology classes")
        counts = {c: 0 for c in onto_classes}
    chosen = sorted(counts, key=lambda c: -counts[c])[:max_classes]
    classes = []
    for iri in chosen:
        u = rdflib.URIRef(iri)
        classes.append(ClassInfo(iri=iri, label=_txt(g, u, RDFS.label), comment=_txt(g, u, RDFS.comment),
                                 count=counts.get(iri) or None,
                                 parents=[str(p) for p in g.objects(u, RDFS.subClassOf) if isinstance(p, rdflib.URIRef)]))

    log(f"[discover] profiling {len(classes)} classes (sample {sample} instances each)")
    def work(c: ClassInfo):
        try:
            _profile_class(client, c, sample)
        except SparqlError as e:
            log(f"[discover]   {c.iri}: profiling failed ({str(e)[:80]})")
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(work, classes))

    try:
        client.select("SELECT ?s WHERE { ?s ?p ?o . ?o bif:contains '\"test\"' } LIMIT 1", add_limit=False)
        fulltext = "virtuoso"
    except SparqlError:
        fulltext = "none"

    iris = [c.iri for c in classes] + [p.iri for c in classes for p in c.props] + \
           [t for c in classes for p in c.props for t in p.targets] + list(onto_props)
    schema = Schema(endpoint=endpoint, prefixes=_prefixes(g, iris, extra_prefixes or {}),
                    fulltext=fulltext, classes=classes, properties=onto_props)
    schema.save(cache)
    log(f"[discover] done → {cache}")
    return schema

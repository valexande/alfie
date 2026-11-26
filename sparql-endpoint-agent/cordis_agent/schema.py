"""Curated EURIO / CORDIS schema guide given to the agent.

Built by probing https://cordis.europa.eu/datalab/sparql (Nov 2026). The
ontology published on the endpoint has class labels/comments but no
domain/range or join-path guidance, so this file supplies it. Everything
here was checked against live data.
"""

SCHEMA_GUIDE = r"""
# CORDIS knowledge graph (EURIO ontology) — query guide

Endpoint: Virtuoso. Namespace prefix `eurio:` = <http://data.europa.eu/s66#>.
Resource IRIs look like http://data.europa.eu/s66/resource/projects/{uuid}.

## Classes (approx. instance counts)
Project 80k · Grant 80k · Organisation 72k · OrganisationRole 399k · GrantPayment 422k
MonetaryAmount 581k · Result 696k (superclass of everything below)
ProjectPublication 420k (subclasses JournalPaper 283k, ProceedingsPaper 92k, Book, BookChapter, ThesisDissertation)
ProjectDeliverable 211k · ProjectReportSummary 59k · FundingScheme 13k · Site 73k · PostalAddress 73k
Country 227 · AdministrativeArea 2k · skos:Concept 208k (EuroSciVoc fields of science)
Organisation subtypes: SME, ForProfitOrganisation, ResearchOrganisation, HigherOrSecondaryEducation, PublicBody.

## Project  (?p a eurio:Project)
eurio:title, rdfs:label            project title
eurio:identifier                   grant agreement number as STRING, e.g. "881603"
eurio:hasAcronym/eurio:shortForm   acronym, e.g. "GrapheneCore3" (a project can have >1 Acronym node!)
eurio:abstract                     objective text
eurio:startDate, eurio:endDate, eurio:signatureDate   xsd:date (missing on ~15% of projects)
eurio:duration                     months (integer)
eurio:projectStatus                "SIGNED" (ongoing) | "CLOSED" | "TERMINATED"
eurio:keyword                      free-text keywords (multi-valued)
eurio:doi                          project DOI, e.g. "10.3030/101225997"
eurio:hasTotalCost/eurio:value     total project cost in EUR (MonetaryAmount node, use /eurio:value)
eurio:isFundedBy ?grant            → eurio:Grant
eurio:hasInvolvedParty ?role       → eurio:OrganisationRole
eurio:hasEuroSciVocClassification ?c  → skos:Concept (field of science)
eurio:hasResult ?r                 → publications, deliverables, report summaries

## Grant  (?g a eurio:Grant)  — funding side of a project
eurio:funds ?project               (inverse of eurio:isFundedBy)
eurio:hasFundingAmount/eurio:value   EU contribution (max grant amount, EUR) for the whole project
eurio:startDate, eurio:endDate, eurio:duration
eurio:hasFundingSchemeTopic ?t     topic; ?t eurio:identifier like "H2020_MSCA-IF-2018", "HORIZON_HORIZON-CL5-...", "FP7_ICT-2011-7"
eurio:hasFundingSchemeProgramme ?pr  programme part; ?pr eurio:identifier like "HORIZON.1.2", eurio:title "Marie Skłodowska-Curie Actions (MSCA)"
eurio:hasFundingSchemeType ?ty     type of action; ?ty eurio:code like "ERC-STG","RIA","IA","CSA","MSCA-IF"; ?ty eurio:title "Research and Innovation action"
eurio:hasFundingSchemeCall ?call   call (eurio:identifier)
eurio:hasBeneficiary ?role, eurio:hasPayment ?payment, eurio:isDisbursedBy ?agency

### FRAMEWORK PROGRAMME (FP7 / H2020 / Horizon Europe) — IMPORTANT
There is no direct "framework" property. Use the TOPIC identifier prefix:
  ?p eurio:isFundedBy/eurio:hasFundingSchemeTopic/eurio:identifier ?topicId .
  FILTER(STRSTARTS(?topicId, "H2020_"))      # Horizon 2020   (~35k projects)
  FILTER(STRSTARTS(?topicId, "HORIZON_"))    # Horizon Europe (~17.6k projects)
  FILTER(STRSTARTS(?topicId, "FP7_"))        # FP7            (~15.6k projects)
ERC: topic contains "_ERC" (e.g. "H2020_ERC-2016-STG"); MSCA: "_MSCA"; EIC: "_EIC".

## OrganisationRole  (participation of one organisation in one project)
eurio:isRoleOf ?org                → eurio:Organisation
eurio:isInvolvedIn ?project        → eurio:Project
eurio:roleLabel                    "coordinator" | "participant" | "partner" | "associatedPartner" | "thirdParty" | "internationalPartner"
eurio:isRecipientOf ?payment       → GrantPayment; ?payment eurio:hasPaymentAmount/eurio:value = THIS organisation's EU contribution
eurio:order                        position in consortium list
Pattern:  ?role eurio:isRoleOf ?org ; eurio:isInvolvedIn ?p ; eurio:roleLabel "coordinator" .

## Organisation
eurio:legalName, rdfs:label        name in UPPER CASE usually, e.g. "TECHNISCHE UNIVERSITEIT DELFT"
eurio:hasAcronym/eurio:shortForm   acronym (optional)
eurio:vatNumber, eurio:identifier (PIC-like id), eurio:url
eurio:hasRole ?role                (inverse of isRoleOf)
eurio:hasSite ?site                → eurio:Site
Country of an organisation — two options:
  (a) ISO-2 code (fast, recommended):  ?org eurio:hasSite/eurio:hasAddress/eurio:addressCountry "DE"
      NOTE: CORDIS uses EU codes: Greece = "EL" (not GR), United Kingdom = "UK" (not GB).
  (b) Name: ?org eurio:hasSite/eurio:hasGeographicalLocation ?c . ?c a eurio:Country ; eurio:name "Germany"
City: ?org eurio:hasSite/eurio:hasAddress/eurio:addressLocality "Delft"  (case varies: use LCASE/UCASE or bif:contains)

## Results
?r eurio:isResultOf ?project   (inverse: ?project eurio:hasResult ?r)
ProjectPublication (+ JournalPaper/ProceedingsPaper/Book/...): eurio:title, eurio:author (ONE comma-separated string),
  eurio:publishedYear (int), eurio:doi (lower case), eurio:journalTitle, eurio:publisher, eurio:issn, eurio:isbn, eurio:language ("en")
ProjectDeliverable: eurio:title, eurio:description, eurio:url, eurio:hasResultType
ProjectReportSummary: eurio:title ("Periodic Reporting for period 2 - ACRONYM (...)"), eurio:workPerformed,
  eurio:finalResults, eurio:periodFrom, eurio:periodTo, eurio:periodNumber

## EuroSciVoc (fields of science, SKOS-XL)
?p eurio:hasEuroSciVocClassification ?c .
?c skosxl:prefLabel/skosxl:literalForm ?label . FILTER(lang(?label) = "en")
Labels exist in many languages — ALWAYS filter lang "en". Hierarchy: ?c skos:broader ?parent.
Example English labels: "proteins", "ecosystems", "software", "sensors", "oncology", "artificial intelligence".

## Performance and correctness rules (Virtuoso)
1. Free-text search: use Virtuoso full-text, NOT REGEX on large classes:
     ?p eurio:title ?t . ?t bif:contains '"quantum" AND "sensing"' .
   Quote each word; use AND/OR. Wildcards need >=4 chars: '"graphen*"'. bif:contains works on any literal (title, abstract, legalName, keyword).
   For exact acronyms/ids use equality: ?p eurio:hasAcronym/eurio:shortForm "GrapheneCore3".
2. Always add LIMIT to non-aggregate queries; ORDER BY + LIMIT for rankings.
3. COUNT(DISTINCT ?x) whenever joins can fan out (acronyms, multiple roles, multiple sites, keywords).
4. Fan-out trap for SUM/AVG: a grant can have SEVERAL topics, a project several acronyms, keywords and
   EuroSciVoc concepts. A direct SUM over such joins double counts. ALWAYS deduplicate first:
     SELECT (SUM(?eu) AS ?total) WHERE { { SELECT DISTINCT ?p ?eu WHERE { ...filters...
         ?p eurio:isFundedBy/eurio:hasFundingAmount/eurio:value ?eu } } }
   Same for AVG(?duration): SELECT DISTINCT ?p ?d in a sub-query first.
   Deduplicate by the NODE that carries the amount, never by the amount alone:
     payments → SELECT DISTINCT ?org ?payment ?v   (DISTINCT ?org ?v would merge different payments
     that happen to have the same value and under-count). Grants → DISTINCT ?p ?eu is fine (one amount per project).
   Never use more than one sub-SELECT level for rankings; fetch names (rule 10) OUTSIDE the aggregation.
11. Free-text address fields are inconsistently cased ("Roma" and "ROMA", "Milano" and "MILANO"):
   group by UCASE(?city) (BIND(UCASE(?c) AS ?city)) and say so in caveats.
5. Money: amounts are MonetaryAmount nodes — always go through /eurio:value (xsd:decimal, EUR).
6. Dates are xsd:date: FILTER(?start >= "2020-01-01"^^xsd:date) or YEAR(?start) = 2021.
7. Grant numbers and organisation identifiers are strings: eurio:identifier "101070546".
10. DATA GAP: ~1,000 organisation IRIs referenced by eurio:isRoleOf (16k roles, incl. major ones like CEA)
   have NO triples at all (no legalName, type or site). Their name only survives in the role label
   "Org: NAME/ Role: participant/ Project: 12345". For organisation rankings/lists, get the name with:
     OPTIONAL { ?org eurio:legalName ?ln }
     OPTIONAL { ?anyRole eurio:isRoleOf ?org ; rdfs:label ?rl }
     BIND(COALESCE(?ln, STRBEFORE(STRAFTER(?rl, "Org: "), "/ Role:")) AS ?name)
   and SAMPLE(?name) after GROUP BY ?org. Country/type filters will silently miss these organisations.
8. Ignore the property <http://data.europa.eu/s66/v#hasShaclError> (internal validation notes).
9. Queries scanning all 400k roles or payments with several joins can time out (~120s): narrow first
   (by country, framework, topic) or use sub-SELECTs.
"""

EXAMPLES = r"""
# Example queries (all verified)

## Number of Horizon Europe projects coordinated from Greece
SELECT (COUNT(DISTINCT ?p) AS ?n) WHERE {
  ?p a eurio:Project ; eurio:isFundedBy/eurio:hasFundingSchemeTopic/eurio:identifier ?topic .
  FILTER(STRSTARTS(?topic, "HORIZON_"))
  ?role eurio:isInvolvedIn ?p ; eurio:roleLabel "coordinator" ;
        eurio:isRoleOf/eurio:hasSite/eurio:hasAddress/eurio:addressCountry "EL" .
}

## Top 10 organisations by EU contribution received in H2020
SELECT ?org (SAMPLE(?nm) AS ?name) (SAMPLE(?total) AS ?eu_total) WHERE {
  { SELECT ?org (SUM(?v) AS ?total) WHERE {
      ?p eurio:isFundedBy/eurio:hasFundingSchemeTopic/eurio:identifier ?topic . FILTER(STRSTARTS(?topic, "H2020_"))
      ?role eurio:isInvolvedIn ?p ; eurio:isRoleOf ?org ; eurio:isRecipientOf/eurio:hasPaymentAmount/eurio:value ?v .
    } GROUP BY ?org ORDER BY DESC(?total) LIMIT 10 }
  OPTIONAL { ?org eurio:legalName ?ln }
  OPTIONAL { ?r2 eurio:isRoleOf ?org ; rdfs:label ?rl }      # fallback for dangling organisation IRIs (rule 10)
  BIND(COALESCE(?ln, STRBEFORE(STRAFTER(?rl, "Org: "), "/ Role:")) AS ?nm)
} GROUP BY ?org ORDER BY DESC(?eu_total)

## Projects about quantum sensing, with acronym, dates and EU contribution
SELECT DISTINCT ?p ?acr ?title ?start ?eu WHERE {
  ?p a eurio:Project ; eurio:title ?title .
  ?title bif:contains '"quantum" AND "sensing"' .
  OPTIONAL { ?p eurio:hasAcronym/eurio:shortForm ?acr }
  OPTIONAL { ?p eurio:startDate ?start }
  OPTIONAL { ?p eurio:isFundedBy/eurio:hasFundingAmount/eurio:value ?eu }
} ORDER BY DESC(?start) LIMIT 20

## Partners (with role and country) of a given project acronym
SELECT ?name ?roleLabel ?cc WHERE {
  ?p eurio:hasAcronym/eurio:shortForm "GrapheneCore3" .
  ?role eurio:isInvolvedIn ?p ; eurio:roleLabel ?roleLabel ; eurio:isRoleOf ?org .
  ?org eurio:legalName ?name .
  OPTIONAL { ?org eurio:hasSite/eurio:hasAddress/eurio:addressCountry ?cc }
} ORDER BY ?roleLabel ?name

## Most frequent fields of science (EuroSciVoc) among ERC projects
SELECT ?label (COUNT(DISTINCT ?p) AS ?n) WHERE {
  ?p eurio:isFundedBy/eurio:hasFundingSchemeTopic/eurio:identifier ?topic . FILTER(CONTAINS(?topic, "_ERC"))
  ?p eurio:hasEuroSciVocClassification/skosxl:prefLabel/skosxl:literalForm ?label . FILTER(lang(?label) = "en")
} GROUP BY ?label ORDER BY DESC(?n) LIMIT 10

## Journal publications per year for one project
SELECT ?year (COUNT(DISTINCT ?pub) AS ?n) WHERE {
  ?p eurio:identifier "881603" .
  ?pub eurio:isResultOf ?p ; a eurio:JournalPaper ; eurio:publishedYear ?year .
} GROUP BY ?year ORDER BY ?year
"""

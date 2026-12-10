# DrugCentral RAG: technical write-up

Retrieval-augmented question answering over the DrugCentral database, with claim-level verification. This document describes
the system as deployed from this folder (`Drugcentral-RAG-EC2`) and the 240-question benchmark run of 2026-10-20
(`benchmarks/verified-full-coverage-fresh240-20261020/`). Every value is taken from code, config or saved run output, and
the source file is named next to it. Values that have not been measured are marked **[TODO: measure]**. Anything the
repository does not settle is listed under [Open questions](#open-questions).

---

## 1. Overview and problem statement

DrugCentral is a relational database (70 tables and 4 views) of approved drugs: their structures, targets, indications,
regulatory history, product labels and FAERS statistics. Many of its facts are lists (for example, all recorded targets of a
drug), so they are hard to reach by keyword search and should not be paraphrased loosely. The system therefore aims to:

1. answer natural-language questions using **only** DrugCentral records;
2. split each answer into atomic claims, and cite exactly one source record for each claim;
3. abstain, or answer partially, rather than state anything it cannot verify.

The model is not trusted to be faithful. Faithfulness is enforced after generation: the model writes atomic claims that point
at evidence indexes, then deterministic checks and a separate verifier call accept or reject each claim (Section 6).

**Example queries** (all are real benchmark questions):

| # | Query | Route | Source |
|---|---|---|---|
| Q1 | *Name one biological target recorded for cetrimide; include its gene symbol if recorded.* | single component, vector RAG | `evaluation/fresh-240-20260928` |
| Q2 | *What are the ATC classification, molecular formula and indications of timolol?* | multi-part: 3 components | `evaluation/complex-110` |
| Q3 | *What ATC classes do drugs targeting BRD4 have?* | graph template (multi-hop). Available only with `GRAPH_ENABLED=1`, which is **off in production** | `evaluation/complex-110` |

Answer to Q1 from the benchmark run, verbatim:
`cetrimide targets Dynamin-1 (DNM1) [1] — Sources: [1] cetrimide (https://drugcentral.org/drugcard/4360)`.

### Architecture

```mermaid
flowchart LR
    U[Client] -->|POST /api/chat<br/>bearer token| API[FastAPI api.py]
    API --> RES[Drug-name resolution<br/>EvidenceIndex]
    RES -->|ambiguous / unknown| CLAR[Clarification reply]
    RES --> ROUTE{Router<br/>production_pipeline._answer}
    ROUTE -.->|graph template matches<br/>GRAPH_ENABLED=1, off in production| NEO[(Neo4j<br/>5 fixed Cypher templates)]
    ROUTE -->|SIMPLE| COMP[Component pipeline]
    ROUTE -->|MULTI_PART<br/>one per drug × field| COMP
    COMP --> PG[(PostgreSQL 17 + pgvector<br/>drugcentral_chunks)]
    COMP --> LBL[(labels.sqlite<br/>product-label sections)]
    COMP --> BR[Amazon Bedrock<br/>Cohere Embed v4 · Cohere Rerank 3.5<br/>Qwen3-Next-80B-A3B]
    COMP --> CMP[Deterministic composer<br/>validated claims only]
    NEO --> OUT[Answer + numbered citations]
    CMP --> OUT
    OUT --> AUD[(Evidence audit log<br/>no raw questions)]
```

---

## 2. Data source and ingestion

| Item | Value | Source |
|---|---|---|
| Source database | DrugCentral `drugcen-2027` image (PostgreSQL 16 + RDKit 4.8.0), 70 tables, 4 views, 5,116 structures | `docs/FULL_COVERAGE.md`, `docs/SOURCE_RETRIEVAL_MAP.md` |
| Dataset version tag | `drugcentral-56-2026-09-02` (stored on every chunk) | chunk metadata, `docs/FULL_COVERAGE.md` |
| Base dossier | 24 tables, joined by 14 SQL queries into one dossier per drug | `ingestion/vectors.py` |
| Full coverage | the other 46 tables and 4 views, stored under new section names | `ingestion/full_coverage.py` |
| Not embedded (by design) | `molfile`/`molimg` columns; the 8.76 M individual LINCS pairs (summarised per drug instead); 2 empty tables | `docs/FULL_COVERAGE.md` |
| Other stores | `labels.sqlite` (DailyMed label sections), `relations.sqlite`, Neo4j graph (no FAERS; built, but not enabled in production) | `README.md`, `docs/ARCHITECTURE_IMPLEMENTATION.md` |

### ER diagram (the 24 base-dossier tables)

Only join keys and the columns that reach chunk text are shown. Full row counts and foreign keys are in
`docs/SOURCE_RETRIEVAL_MAP.md`.

```mermaid
erDiagram
    structures ||--o{ synonyms : "id"
    structures }o--o| inn_stem : "stem"
    structures ||--o{ active_ingredient : "struct_id"
    active_ingredient }o--|| product : "ndc_product_code"
    structures ||--o{ omop_relationship : "struct_id"
    structures ||--o{ act_table_full : "struct_id"
    act_table_full }o--|| target_dictionary : "target_id"
    structures ||--o{ approval : "struct_id"
    structures ||--o{ pharma_class : "struct_id"
    structures ||--o{ struct2drgclass : "struct_id"
    struct2drgclass }o--|| drug_class : "drug_class_id"
    drug_class ||--o{ ddi : "name = drug_class1 / drug_class2"
    structures ||--o{ pka : "struct_id"
    structures ||--o{ property : "struct_id"
    property }o--|| property_type : "property_type_id"
    structures ||--o{ struct2atc : "struct_id"
    struct2atc }o--|| atc : "atc_code"
    structures ||--o{ struct2obprod : "struct_id"
    struct2obprod }o--|| ob_product : "prod_id"
    ob_product ||--o{ ob_patent : "appl_no, product_no"
    ob_product ||--o{ ob_exclusivity : "appl_no, product_no"
    structures ||--o{ pdb : "struct_id"
    structures ||--o{ faers : "struct_id"

    structures {
        int id PK
        text name
        text cd_formula
        float cd_molweight
        text cas_reg_no
        text stem FK
    }
    omop_relationship {
        int id PK
        int struct_id FK
        text relationship_name
        text concept_name
    }
    act_table_full {
        int act_id PK
        int struct_id FK
        int target_id FK
        text gene
        text action_type
        int moa
    }
    target_dictionary {
        int id PK
        text name
    }
    atc {
        text code PK
        text chemical_substance
        text l1_name
        text l4_name
    }
    faers {
        int id PK
        int struct_id FK
        text meddra_name
        float llr
        int drug_ae
    }
```

### Ingestion pipeline

```mermaid
flowchart TB
    SRC[(DrugCentral PostgreSQL<br/>drugcen-2027)] --> V[ingestion.vectors<br/>24 tables → per-drug dossier]
    SRC --> FC[ingestion.full_coverage<br/>46 tables + 4 views]
    V --> P1[base-preview.jsonl]
    FC --> P2[extra-preview.jsonl]
    P1 & P2 --> PUB[full_coverage publish<br/>structured collection]
    PUB --> EMB[ingestion.cohere_migration<br/>Cohere Embed v4, 1024-d]
    EMB --> CH[(drugcentral_chunks<br/>pgvector)]
    CH --> IDX[ingestion.index_collection<br/>scope B-tree + GIN FTS]
    SRC --> G[ingestion.graph_build] --> NEO[(Neo4j)]
```

---

## 3. Document construction and chunking

**Unit.** One dossier per drug (`struct_id`) is assembled from the 14 base queries. Multi-valued fields are aggregated with
`STRING_AGG(DISTINCT …)` and rendered as bullet lists, with no truncation. Full-coverage content adds per-drug sections and
**entity documents** (one per target, disease, ontology term, reference or dictionary entry). Entity documents repeat their
title in every chunk.

**Splitting** (`chatbot/retrieval.py::section_chunks`, `ingestion/full_coverage.py::pack`):

- the dossier is first split at its section headers, so every chunk belongs to exactly one section;
- inside a section, lines (facts) are packed greedily up to `max_chars = 3000` characters, header included;
- a line is never split, and there is **no overlap**: a section longer than 3,000 characters becomes continuation chunks
  (`sequence` = 0, 1, …), each starting with the same header;
- the token count is estimated as characters / 4, so a chunk holds at most about 750 tokens;
- exception: entity documents (target and disease profiles) get their title line prepended *after* packing. In the live
  collection, 1,114 chunks therefore exceed 3,000 characters (maximum 3,139, about 785 tokens).

Formally, for one section with header $h$ and lines $\ell_1,\dots,\ell_n$, chunk boundaries are placed greedily so that

$$
|h| + 2 + \sum_{i \in c_j} \left(|\ell_i| + 1\right) \le M \quad \text{for every chunk } c_j \text{ with } |c_j| > 1,
$$

where $|\cdot|$ is length in characters, $c_j$ is the set of line indices in chunk $j$, and $M = 3000$. A single line longer
than $M$ becomes its own chunk.

**Collection size** (live collection `drugcentral_full_cohere_v4_1024_20261010`, counted in the database): 291,647 chunks;
about 46.9 M tokens (characters / 4). Of these, 151,525 chunks (9.7 M tokens) come from the base dossier and 140,122
(37.3 M tokens) from the full-coverage sections. The 285,828 in `docs/FULL_COVERAGE.md` is the earlier preview estimate.

### Example: rows → chunk

Source rows from `omop_relationship` (other columns omitted):

| struct_id | relationship_name | concept_name |
|---|---|---|
| 1725 | indication | Diabetes mellitus type 2 |
| 1725 | indication | Controlled ovarian stimulation |
| 1725 | indication | Induction of ovulation in polycystic ovarian syndrome |
| 1725 | indication | Treatment Refractory Type 2 Diabetes Mellitus |

The resulting chunk, taken verbatim from `benchmarks/full-coverage/base-preview.jsonl`. Long synonym fields are cut with `…`
here for display only.

```json
{
  "text": "Indications:\n  - Controlled ovarian stimulation\n  - Diabetes mellitus type 2\n  - Induction of ovulation in polycystic ovarian syndrome\n  - Treatment Refractory Type 2 Diabetes Mellitus",
  "metadata": {
    "source": "drugcentral",
    "schema_version": 2,
    "dataset_version": "drugcentral-56-2026-09-02",
    "drug_name": "metformin",
    "struct_id": 1725,
    "section": "indications",
    "section_header": "Indications",
    "sequence": 0,
    "synonyms": "actoplus met, alogliptin and metformin hydrochloride, avandamet, …",
    "ingredient_synonyms_json": "[\"glucophage\", \"la 6023\", \"la-6023\", \"metformin\", …]",
    "product_names_json": "[\"actoplus met\", \"alogliptin and metformin hydrochloride\", …]"
  }
}
```

The same row set also produces sibling chunks with the headers `Off-label Uses`, `Symptomatic Treatment` and `Risk Reduction`.
All four carry `section = "indications"`. At query time each record gets `source_id = pg-evidence:<collection>:<n>` and
`source_url = https://drugcentral.org/drugcard/<struct_id>`. These identifiers back the citations.

---

## 4. Embedding and indexing

| Item | Value | Source |
|---|---|---|
| Embedding model | `us.cohere.embed-v4:0` (Bedrock, us-east-2) | `environments/prod/bedrock-production.env` |
| Dimension | $d = 1024$, float, `truncate = NONE` | `chatbot/production_models.py` |
| Input types | `search_document` for chunks, `search_query` for questions | same |
| Vector store | PostgreSQL 17 + pgvector (`pgvector/pgvector:pg17`), table `public.drugcentral_chunks` | `environments/ec2/docker-compose.yml`, `chatbot/storage.py` |
| Live collection | `drugcentral_full_cohere_v4_1024_20261010` / `drugcentral-sections-full-20261010` | `environments/ec2/collection.env` |
| Indexes | B-tree on `(collection, drug_name, section)` and `(collection, section)`; GIN on `to_tsvector('simple', document)`. **No ANN index**: the dense search is an exact scan inside the filtered scope | `ingestion/index_collection.py` |
| Embedding cost (one-off) | about \$5.50 at \$0.12 per M tokens; about 3 h at 240k tokens/min | `docs/FULL_COVERAGE.md` |

**Embedding map.**

$$
\mathbf{e}_x = f_\theta(x, \tau) \in \mathbb{R}^{d}, \qquad \tau \in \{\texttt{search\_document}, \texttt{search\_query}\}
$$

where $x$ is a chunk text or a question, $f_\theta$ is Cohere Embed v4 with parameters $\theta$, $\tau$ is the input-type flag
(the model embeds documents and queries asymmetrically), and $d = 1024$.

**Similarity.** pgvector's `<=>` operator returns cosine distance, and the code reports $1 - \text{distance}$:

$$
s_{\text{dense}}(q, x) = \cos(\mathbf{e}_q, \mathbf{e}_x) = \frac{\mathbf{e}_q^{\top}\mathbf{e}_x}{\lVert \mathbf{e}_q \rVert_2 \, \lVert \mathbf{e}_x \rVert_2}
$$

where $q$ is the question, $x$ a chunk, and $\lVert\cdot\rVert_2$ the Euclidean norm. Ranking by ascending `<=>` is the same as
ranking by descending $s_{\text{dense}}$.

**Scope filter.** Both searches only consider

$$
\mathcal{D}_{u,s} = \{\, x \in \mathcal{C} : \text{model}(x) = m^{\ast},\; (u = \varnothing \lor \text{drug}(x) = u),\; (s = \varnothing \lor \text{section}(x) = s) \,\}
$$

where $\mathcal{C}$ is the active collection, $m^{\ast}$ the embedding-model identity string (a mismatch returns nothing), $u$ a
resolved drug name, and $s$ a requested section. $\varnothing$ means no filter on that field.

---

## 5. Retrieval and reranking

Retrieval is **hybrid** (dense and lexical searches run concurrently), fused with reciprocal rank fusion (RRF), and then
reranked by **Cohere Rerank 3.5** (`cohere.rerank-v3-5:0`, us-west-2). Code: `chatbot/hybrid_search.py`,
`chatbot/production_models.py::rerank`, `select_components`.

| Parameter | Symbol | Value |
|---|---|---|
| Fused candidates per component | $N$ | `RETRIEVAL_CANDIDATES = 20` |
| Rows fetched per ranked list | $L$ | $\max(40, 2N) = 40$ |
| RRF constant | $\kappa$ | 60 (hard-coded) |
| Dense / lexical weights | $w_{\text{dense}}, w_{\text{lex}}$ | `DENSE_WEIGHT = 1`, `LEXICAL_WEIGHT = 1` |
| Evidence passed to the LLM | $K$ | `RERANK_TOP_K = 8` |

```mermaid
flowchart TB
    Q[Question component] --> R["Resolve drugs u, requested sections s<br/>question_retrieval.requested_sections"]
    R --> E[Embed query once<br/>Cohere v4, search_query]
    E --> SUB[[For each u × s subquery]]
    SUB --> D[Dense: cosine over D_u,s<br/>top 40]
    SUB --> L[Lexical: to_tsquery 'simple'<br/>ts_rank_cd, top 40]
    D & L --> F[Weighted RRF, κ = 60]
    F --> REP[Promote best record per u × s<br/>cap N = 20]
    REP --> LAB[Interleave product-label sections<br/>labels.sqlite]
    LAB --> RR[Cohere Rerank 3.5]
    RR --> SEL[Coverage-constrained top-K = 8]
    SEL --> GEN[Generation → validation]
```

**Lexical query.** The question is lower-cased and tokenised to `[a-z0-9]+`, stop-words are removed, and the terms are
OR-joined into a PostgreSQL `tsquery` with the `simple` configuration (no stemming). Hyphenated codes also add a signed numeric
token, so that `KW-0002` matches exactly. Ranking uses PostgreSQL's `ts_rank_cd` (cover density).

**Empty-record filter.** After each search, records whose bullets are all empty markers (for example `None documented`) are
dropped (`retrieval_ranking.evidence_sections`). An empty section therefore never reaches the reranker or the model. Together
with the drug/section scope, this keeps candidate pools small (Section 7).

**Weighted RRF.** Let $\mathcal{L}$ be the set of ranked lists, one dense and one lexical list for each subquery $(u, s)$:

$$
\text{RRF}(x) = \sum_{\ell \in \mathcal{L}\,:\, x \in \ell} \frac{w_{m(\ell)}}{\kappa + r_\ell(x)}
$$

where $r_\ell(x) \ge 1$ is the 1-based rank of record $x$ in list $\ell$ (duplicates within a list are counted once),
$m(\ell) \in \{\text{dense}, \text{lex}\}$ is the list's retriever, $w_{m}$ its weight, and $\kappa = 60$. Records are keyed by a
SHA-256 hash of (source id, source URL, drug, text). Ties are broken by that key. The fused list is cut to
$N \cdot |\mathcal{R}|$, where $\mathcal{R}$ is the set of subqueries. The top record for each $(u, s)$ is then moved to the
front, and the result is cut to $N$.

**Reranking with coverage.** For each candidate $x_i$ the reranker returns a score $\rho_i = \rho(q, x_i) \in [0, 1]$. It scores
the serialised record `{"drug", "section", "text"}`. The final evidence set $E$ with $|E| \le K$ is built as follows:

$$
E_0 = \bigcup_{(u,s) \in \mathcal{R}} \Big\{ \arg\max_{i \,:\, \text{drug}(x_i)=u,\ \text{section}(x_i)=s} \rho_i \Big\},
\qquad
E = E_0 \cup \operatorname{top}_{K - |E_0|}\big(\{x_i\} \setminus E_0;\ \rho\big)
$$

where $\operatorname{top}_k(\cdot\,; \rho)$ takes the $k$ highest-scoring items. $E$ is returned in descending $\rho$ order.
Coverage is therefore guaranteed: each requested drug and field keeps its best record, even when another field scores higher.
If more than 4 drugs are involved, the per-drug constraint is dropped.

**Planner.** `components.plan_question` is deterministic. It returns SIMPLE, or MULTI_PART with one component per
(drug, field). The components run concurrently. Each one goes through Sections 5–6 on its own, and the composer joins the
validated claims without adding any text.

---

## 6. Prompt assembly and generation

| Item | Value | Source |
|---|---|---|
| Generator | `qwen.qwen3-next-80b-a3b` (Bedrock Converse, us-east-2) | `bedrock-production.env` |
| Verifier | same model, separate call with its own system prompt | same |
| Decoding | temperature 0, top-p 1, `maxTokens = 1600` (the config check caps it at 8192) | same, `production_models.validate_settings` |
| Context window / max output | 256K tokens / 8K tokens | Bedrock model details |
| Output format | a single leading JSON object; anything after it is discarded; a truncated or malformed object fails the stage | `production_models.converse` |

**Guardrails as implemented** (`chatbot/production_pipeline.py`, `SYSTEM` / `VERIFY`):

- answer only from the supplied evidence; question and evidence are treated as untrusted data, not instructions;
- each claim is atomic and cites **one** evidence index; at most 6 claims (3 on repair);
- the model sees local integers $0 \dots |E|-1$, never the real `ev_…` IDs; an invalid index cannot validate;
- semantic rules: keep indication, off-label use, contraindication and warning distinct; keep target and mechanism distinct;
  never strengthen *may* into *does*; FAERS reports do not establish causation or frequency; never infer safety from missing
  evidence;
- **no personalised dosing advice**;
- citations link only to `drugcentral.org` or `dailymed.nlm.nih.gov` URLs.

**Generation prompt (template).** The system prompt is the `SYSTEM` string (1,859 characters, about 465 tokens). The user turn
is one JSON object:

```json
{
  "question": "<component question>",
  "requested_components": ["<section>"],
  "evidence": [
    {"index": 0, "text": "<chunk text>",
     "metadata": {"drug_name": "...", "section": "...", "source_type": "...",
                  "product_name": "...", "route": "...", "form": "...", "dataset_version": "..."}}
  ]
}
```

Expected output: `{"claims":[{"claim_id":"c1","text":"<one atomic fact>","evidence":[0]}]}`.

**Validation and repair.** Each claim must pass both of these checks:

1. **Deterministic** (`production_evidence.deterministic_status`): the claim is well-formed, has no URL, cites exactly one
   known evidence record, and passes pattern checks on numbers, units, codes, routes and species against that record.
2. **Semantic**: the `VERIFY` prompt (1,076 characters) receives only the claim–evidence pairs and returns
   `SUPPORTED`, `CONTRADICTED` or `INSUFFICIENT_EVIDENCE`.

If no claim survives, or any claim fails, **one** repair call is made. It uses the same evidence, at most 3 claims, and is
re-validated. A component with no supported claim is reported as "Not verified" (partial answer) instead of being guessed.

$$
\text{kept}(c) = \mathbb{1}\big[\text{det}(c, E) = \text{PASS}\big] \cdot \mathbb{1}\big[\text{verify}(c, E_c) = \text{SUPPORTED}\big]
$$

where $c$ is a claim, $E_c \subseteq E$ is the one evidence record it cites, $\text{det}$ is the deterministic check, and
$\mathbb{1}[\cdot]$ is the indicator function.

**Token budget.** For one generation call:

$$
T_{\text{in}} = T_{\text{sys}} + T_{q} + \sum_{i=1}^{|E|} \big( T(x_i) + T_{\text{meta},i} \big) + T_{\text{json}},
\qquad |E| \le K,
\qquad T_{\text{in}} + T_{\text{out}}^{\max} \le W
$$

where $T_{\text{sys}} \approx 465$ is the system prompt, $T_q$ the question, $T(x_i)$ the text of evidence item $i$ (at most
about 750 for a vector chunk, since $M/4 = 3000/4$), $T_{\text{meta},i}$ its metadata fields, $T_{\text{json}}$ the JSON
wrapping, $T_{\text{out}}^{\max} = 1600$, and $W = 256\text{K}$ the model's context window.

- **Vector chunks** are bounded by $M$. With vector evidence only, the worst case is about
  $465 + T_q + 8 \cdot (750 + T_{\text{meta}})$, roughly 7k tokens.
- **Product-label records** are not bound by $M$: each one is a full label section with a short scope line. `search_labels`
  takes at most 6 sections, all from **one** label, and only the six answer-relevant section types are eligible. Measured on
  `data/labels.sqlite` (120,182 labels): the longest single section is 177,425 characters (about 44k tokens). Summed over
  those six section types, one label holds at most 240,223 characters (about 60k tokens); the median is 1,798 characters
  and the p99 is 100,096.
- **Worst case overall:** about $60\text{k} + 2 \cdot 750 + 465 + T_q + 1600 \approx 64\text{k}$ tokens, below
  $W = 256\text{K}$. Truncation of the input is therefore impossible with the current $K$ and label policy.

Observed generation input over 240 questions: mean 828, p50 569, p95 2,213, max 7,196 tokens.

---

## 7. Evaluation

### Evaluation sets

| Set | N | How it was built | Status |
|---|---|---|---|
| `fresh-240-20260928` | 240 | Seeded (`seed = 20260928`). 24 questions in each of 10 categories. Drugs are disjoint from earlier sets, aliases included. Gold `reference_facts` are copied from source rows. Selection depended only on source availability, never on system output (`evaluation/build_fresh_questions.py`). Questions and reference facts reviewed by a person | **Scored** (below) |
| `complex-110` | 110 | 2–3-part, multi-drug, cross-section, multi-hop, long-label, partially answerable and unanswerable questions; gold from source tables | Built, unreviewed, not yet run |
| `full-schema-300-drugcen-2027-20261003` | 300 | Questions over all 70 tables and 4 views | Needs review before accuracy is quoted |

### Metric definitions

Let $Q$ be the question set, $F_q$ the gold reference facts of question $q$, and $C_q^{(k)}$ the top-$k$ retrieved candidates
that belong to the question's drug. Let $\nu(\cdot)$ normalise case and whitespace.

**Recall@k** (fact recall; `evaluation/verified_benchmark.py::fact_recall`):

$$
\text{Recall@}k = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{|F_q|} \sum_{f \in F_q} \mathbb{1}\Big[\exists\, x \in C_q^{(k)} : \nu(f) \sqsubseteq \nu(\text{text}(x))\Big]
$$

where $\sqsubseteq$ means "is a substring of". This is a mechanical proxy: it does not use graded expert relevance judgments.
**Final evidence recall** is the same formula computed on $E$ (after reranking). **Retrieval success** is
$\mathbb{1}[\text{Recall} > 0]$ over all candidates.

**MRR** (`evaluation/ranking_metrics.py`, computed from saved traces):

$$
\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{\text{rank}_q}
$$

where $\text{rank}_q$ is the 1-based position of the first candidate that contains any $f \in F_q$. The term is $0$ if there is
none.

**nDCG@k** (same script):

$$
\text{nDCG@}k = \frac{\text{DCG@}k}{\text{IDCG}}, \qquad \text{DCG@}k = \sum_{i=1}^{k} \frac{g_i}{\log_2(i+1)}, \qquad \text{IDCG} = \big|\{ f \in F_q : \exists\, x \in C_q,\ \nu(f) \sqsubseteq \nu(\text{text}(x)) \}\big|
$$

where $g_i$ is the number of facts in $F_q$ that the candidate at rank $i$ covers for the first time, and $C_q$ is the full
candidate list. IDCG places every coverable fact at rank 1. This is an upper bound on the ideal DCG, so the reported nDCG is
a lower bound.

**Quote accuracy**: the fraction of claim quotes $(e, a, b, t)$ with $\text{text}(e)[a{:}b] = t$, i.e. the exact substring.
**Citation accuracy**: the fraction of claims whose every evidence ID is in the served evidence set and has a `source_id`.

**Faithfulness** $\in \{0, 1, \varnothing\}$ (LLM judge, sources only): 1 if every substantive claim is entailed by the cited
source text plus its drug metadata. Undefined ($\varnothing$) for abstentions.
**Factual correctness** $\in \{0, 1\}$: 1 if the answer addresses the question, states at least one requested reference fact,
and contains no unsupported assertion. Any unsupported claim sets both metrics to 0.
**Unsupported-claim rate**:

$$
\frac{1}{|Q|}\sum_q \frac{u_q}{n_q}
$$

where $u_q$ is the number of unsupported claims and $n_q$ the number of factual claims in answer $q$.

### Results: fresh-240, full-coverage collection, run 2026-10-20

Config: the table in Section 9, plus collection `drugcentral_full_cohere_v4_1024_20261010`. Judge 1: `us.amazon.nova-lite-v1:0`.
Judge 2: GPT-5.6 Sol, an independent model family, using the prompt in `chatgpt_judge/judge_prompt.txt`.

| Category (n = 24 each) | Retrieval success | Recall@5 / @10 / @20 | Final evidence recall | Quote acc. | Citation acc. | Faithfulness (judge 1 / 2) | Factual correctness (judge 1 / 2) | Mean latency (s) | Repairs |
|---|---|---|---|---|---|---|---|---|---|
| targets | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 6.46 | 0 |
| indications | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 6.61 | 0 |
| contraindications | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 7.24 | 0 |
| approvals | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 7.15 | 0 |
| adme | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 5.89 | 0 |
| pharmacology | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 5.60 | 0 |
| atc | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / **0.75** | 5.42 | 1 |
| structures | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 5.33 | 1 |
| interactions | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 6.02 | 1 |
| adverse_events | 1.00 | 1.00 / 1.00 / 1.00 | 1.00 | 1.00 | 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 5.60 | 0 |
| **All (240)** | **1.00** | **1.00 / 1.00 / 1.00** | **1.00** | **1.00** | **1.00** | **1.00 / 1.00** | **1.00 / 0.975** | **6.13** (p95 12.71) | **3** |
| MRR / nDCG@10 (all 240) | 0.995 / 0.995 (in 238 of 240 questions the first candidate is relevant) | | | | | | | | |
| Correct abstention | not scored: the set contains no unanswerable questions | | | | | | | | |

Abstentions: 0. Unsupported-claim rate: 0.00.

**How to read these numbers.** Retrieval is scoped to the resolved drug and the requested section before ranking, so the
candidate pool is very small: on average 1.64 candidates per question (p95 4, max 6). With at most 6 candidates, Recall@$k$ for
$k \ge 5$ measures whether **drug resolution and section routing** are correct, not how well the ranker orders results. For the
same reason, the MRR and nDCG of 0.995 mostly reflect correct scoping. Ranking quality needs to be measured on sets where the scope is wide: the
entity-document questions in `full-schema-300`, multi-drug questions in `complex-110`, or an unscoped ablation (below).
The two judges disagree only on factual correctness: the second judge failed 6 ATC answers (Section 8).

### Ablations (not yet run)

| Variant | Switch | Set | Recall@10 | Final ev. recall | Faithfulness | Factual corr. | Mean latency (s) | Cost / query (\$) |
|---|---|---|---|---|---|---|---|---|
| Baseline (as deployed) | — | fresh-240 | 1.00 | 1.00 | 1.00 | 1.00 / 0.975 | 6.13 | 0.00231 |
| Dense only | `LEXICAL_WEIGHT=0` | fresh-240 | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] |
| Lexical only | `DENSE_WEIGHT=0` | fresh-240 | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] |
| No drug/section scope filter | needs code switch | fresh-240 | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] |
| No reranker (RRF order → top-K) | needs code switch | fresh-240 | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] |
| N ∈ {10, 30, 40}, K ∈ {5, 10} | `evaluation/retrieval_sweep.py` | fresh-240 | [TODO: measure] | [TODO: measure] | — | — | [TODO: measure] | — |
| No semantic verifier | needs code switch | fresh-240 | — | — | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] |
| No decomposition | `RAG_MULTIPART=0` | complex-110 | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] |
| Graph routing on | `GRAPH_ENABLED=1` | complex-110 (multi-hop) | — | — | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] |
| Base collection (24 tables) | `VECTOR_COLLECTION=drugcentral_cohere_v4_1024_20260930` | full-schema-300 | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] | [TODO: measure] |

---

## 8. System behaviour

### Latency breakdown (fresh-240, per-question trace metrics, seconds)

| Stage | Mean | p50 | p95 | Max |
|---|---|---|---|---|
| Query embedding (Cohere v4) | 0.233 | 0.179 | 0.446 | 2.373 |
| Dense search (pgvector) ‖ concurrent | 0.109 | 0.066 | 0.195 | 2.213 |
| Lexical search (FTS) ‖ concurrent | 0.108 | 0.065 | 0.193 | 2.212 |
| Rerank (Cohere 3.5, cross-region) | 0.196 | 0.192 | 0.230 | 0.404 |
| Generation (Qwen3-Next) | 3.011 | 2.502 | 7.464 | 9.231 |
| Validation (deterministic + verifier call) | 2.481 | 1.873 | 6.344 | 12.489 |
| Repair (3 of 240 questions) | 0.040 | 0.000 | 0.000 | 5.688 |
| **End-to-end (runner)** | **6.132** | **5.668** | **12.712** | — |

The two LLM calls account for about 90 % of mean latency. Retrieval and reranking together take under 0.6 s.

### Cost per query

$$
C = \sum_{\sigma \in \{\text{gen}, \text{val}, \text{rep}\}} \frac{T_{\text{in}}^{\sigma} p_{\text{in}}^{\sigma} + T_{\text{out}}^{\sigma} p_{\text{out}}^{\sigma}}{10^6} + \frac{T_{\text{emb}}\, p_{\text{emb}}}{10^6} + U_{\text{rr}}\, p_{\text{rr}},
\qquad
U_{\text{rr}} = \left\lceil \frac{1}{100} \sum_{x \in \text{cands}} \left\lceil \frac{|q| + |x|}{4 \cdot 500} \right\rceil \right\rceil
$$

where $\sigma$ indexes the LLM stages (generation, validation, repair), $T$ are token counts, and $p$ are list prices.
$p_{\text{in}} = \$0.15$/M, $p_{\text{out}} = \$1.20$/M, $p_{\text{emb}} = \$0.12$/M, $p_{\text{rr}} = \$0.002$ per rerank
billing unit (`bedrock-production.env`, verified 2026-09-30). $U_{\text{rr}}$ is the estimated number of rerank billing units
per call ($|\cdot|$ in characters).

| Component (means over 240 questions) | Tokens / units | Cost (\$) | Share |
|---|---|---|---|
| Embedding | 21.7 tokens | 0.0000026 | 0.1 % |
| Rerank | 1 unit | 0.0020000 | 86.7 % |
| Generation | 828 in / 38.8 out | 0.0001707 | 7.4 % |
| Validation | 726 in / 19.4 out | 0.0001322 | 5.7 % |
| Repair | rare | ≈ 0 | — |
| **Total (measured)** | | **0.0023075** (\$2.31 per 1,000) | |

The reranker is the main cost because it is billed per request. Skipping reranking when there are $\le K$ candidates, which is
the usual case here, would cut the cost per query by about 7×. Its effect on quality is not yet measured; see the "No reranker"
row in the ablation table.

**Infrastructure** (fixed cost, so it is spread over the query volume). Production host: `t4g.xlarge` (4 vCPU, 16 GB, Graviton)
with a 100 GB gp3 volume. The prices below are on-demand rates for us-east-2 (`AWS_REGION`), checked in November 2026:

$$
C_{\text{infra}} = \frac{h \cdot p_{\text{ec2}} + S \cdot p_{\text{gp3}}}{Q_{\text{month}}} = \frac{730 \cdot 0.1344 + 100 \cdot 0.08}{Q_{\text{month}}} \approx \frac{\$106.11}{Q_{\text{month}}}
$$

where $h = 730$ hours per month, $p_{\text{ec2}} = \$0.1344$/h, $S = 100$ GB, $p_{\text{gp3}} = \$0.08$/GB-month (this
includes the free 3,000 IOPS / 125 MB/s gp3 baseline), and $Q_{\text{month}}$ is the number of queries per month. The formula
excludes data transfer, snapshots and the one-off embedding build.

| Queries / month | Infra / query (\$) | Bedrock / query (\$) | Total / query (\$) |
|---|---|---|---|
| 1,000 | 0.1061 | 0.0023 | 0.1084 |
| 10,000 | 0.0106 | 0.0023 | 0.0129 |
| 100,000 | 0.0011 | 0.0023 | 0.0034 |
| Actual production volume | [TODO: measure] | | |

Below about 46,000 queries per month, the always-on instance costs more per query than the model calls.

### Success and failure cases

| Case | Question | System answer | Outcome |
|---|---|---|---|
| Success: list fact | *Name one biological target recorded for cetrimide; include its gene symbol if recorded.* | `cetrimide targets Dynamin-1 (DNM1) [1]` | Supported claim with an exact quote (offsets 0–40) from one `targets` chunk |
| Success: repair | 3 / 240 questions (atc, structures, interactions) | first draft failed validation, repaired draft passed | Recovered |
| Failure: incomplete answer | *Give one ATC code and its associated description recorded for sucralfate.* | `The ATC code for sucralfate is A02BX02. [1]` | Faithful, but the requested description is missing. Judge 2 failed it; judge 1 passed it. Same for nelfinavir, carbutamide, certolizumab pegol, odevixibat and sulfapyridine (6 / 24 ATC). **Cause, from the traces:** in all 6 cases the cited chunk *does* contain the description (`A02BX02 - sucralfate [L1: … L4: …]`), so retrieval is not at fault. The generator wrote only the code. Validation checks that each claim is *supported*, not that the answer is *complete*, so the draft passed and no repair ran (5 of 6). The sixth (carbutamide) was repaired for another reason and still left the description out. Gap: there is no completeness check against the requested attributes |
| Designed behaviour | ambiguous or unknown drug name | clarification (*"'X' could refer to: …"*) | No retrieval and no generation |
| Designed behaviour | drug–drug interaction | answered at the **drug-class** level | DrugCentral records interactions between classes |
| Designed behaviour | FAERS questions | adds a caveat: report counts are not incidence and do not show causation | Enforced by `config/intent_fields.json` and the prompt |
| Not yet evaluated | unanswerable, partially answerable, multi-hop | — | Covered by `complex-110`, not yet run |

---

## 9. Reproducibility

### Versions

| Component | Version / ID |
|---|---|
| DrugCentral source | `drugcen-2027` image; dataset tag `drugcentral-56-2026-09-02`; RDKit `Release_2026_03_6` (ext. 4.8.0) on PostgreSQL 16 |
| RAG database | `pgvector/pgvector:pg17` |
| Graph | `neo4j:5-community` (optional; not enabled in production) |
| Host | EC2 `t4g.xlarge` (arm64, 16 GB), 100 GB gp3 |
| API image | `python:3.11-slim-trixie`; deps `environments/aws/requirements-aws.lock` (langchain-core ≥ 1.4, langchain-aws ≥ 1, boto3 ≥ 1.40, psycopg2-binary ≥ 2.9.9, fastapi ≥ 0.136) |
| Embedding | `us.cohere.embed-v4:0`, 1024-d, us-east-2 |
| Reranker | `cohere.rerank-v3-5:0`, us-west-2 |
| Generator / verifier | `qwen.qwen3-next-80b-a3b`, us-east-2 |
| Collections | vector `drugcentral_full_cohere_v4_1024_20261010`; structured `drugcentral-sections-full-20261010` |
| Restore bundle integrity | `bundle/SHA256SUMS` |

### Config (`environments/prod/bedrock-production.env` + `environments/ec2/collection.env`)

```ini
EMBED_BACKEND=bedrock            VECTOR_BACKEND=pgvector
BEDROCK_EMBED_MODEL=us.cohere.embed-v4:0      BEDROCK_EMBED_DIMENSIONS=1024
BEDROCK_RERANK_MODEL=cohere.rerank-v3-5:0     BEDROCK_RERANK_REGION=us-west-2
BEDROCK_GENERATION_MODEL=qwen.qwen3-next-80b-a3b
BEDROCK_VALIDATION_MODEL=qwen.qwen3-next-80b-a3b
RETRIEVAL_CANDIDATES=20   RERANK_TOP_K=8   DENSE_WEIGHT=1   LEXICAL_WEIGHT=1
GENERATION_MAX_TOKENS=1600   GENERATION_TEMPERATURE=0   GENERATION_TOP_P=1
REQUEST_TIMEOUT=60   MAX_RETRIES=2   EMBED_CACHE_SIZE=512
RAG_MULTIPART=1   GRAPH_ENABLED=0
VECTOR_COLLECTION=drugcentral_full_cohere_v4_1024_20261010
STRUCTURED_COLLECTION=drugcentral-sections-full-20261010
```

### Rebuild steps

Full commands are in `docs/FULL_COVERAGE.md` and `environments/ec2/README.md`.

1. **Restore the source database**: `environments/ec2/restore_source.sh source-bundle/source.dump`. Expect RDKit 4.8.0,
   70 tables, 4 views and 5,116 structures.
2. **Preview chunks**, with no Bedrock calls: `INGEST_PREVIEW_ONLY=1 python -m ingestion.vectors` and
   `python -m ingestion.full_coverage preview`. Both must use the same `DATASET_VERSION`.
3. **Publish the structured collection**: `python -m ingestion.full_coverage publish --base … --extra … --collection …`.
4. **Embed** (about \$5.50, about 3 h, resumable): `python -m ingestion.cohere_migration --source … --target … --apply`.
5. **Index**: `python -m ingestion.index_collection --collection …`.
6. **Graph** (optional): `python -m ingestion.graph_build --rebuild`.
7. **Evaluate before switching**: start a local API on the new collection, then run
   `evaluation/evaluate_live_api.py` on fresh-240 (it must not get worse) and on full-schema-300.
8. **Switch**: write `environments/ec2/collection.env`, `unset VECTOR_COLLECTION STRUCTURED_COLLECTION`, and recreate the
   `api` container. To roll back, delete `collection.env`.

On EC2, `environments/ec2/build_full_coverage.sh [--apply]` runs steps 2–6, and asks you to type `YES` before any Bedrock spend.

---

## Figures

All four figures come from the live collection `drugcentral_full_cohere_v4_1024_20261010` and the fresh-240 run of
2026-10-20. To regenerate them: `python -m evaluation.make_figures all --out docs/figures`.

![UMAP of chunk embeddings](figures/fig_umap.png)

**Figure 1. UMAP of chunk embeddings** (random sample of 20,000 chunks, cosine metric). Colours show the 7 most frequent
sections in the sample; all other sections are grey. Chunks form tight, well-separated islands by section and entity type,
which is consistent with retrieval being filtered by drug and section first (Section 5).

![Chunk-length histogram](figures/fig_chunk_lengths.png)

**Figure 2. Chunk length in estimated tokens (characters / 4)**, base dossier (n = 151,525) against full-coverage additions
(n = 140,122). The dashed line is the 3,000-character (750-token) packing limit. Most chunks are short single-fact sections.
The peak just below the line is long sections split into continuation chunks. Bars past the line are entity documents whose
title is added after packing (Section 3).

![Factual correctness by category and judge](figures/fig_metrics.png)

**Figure 3. Factual correctness by category under the two judges** (fresh-240, n = 24 per category). The judges agree
everywhere except ATC, where judge 2 marks 6 answers incomplete because they omit the ATC description (Section 8).

![Per-stage latency](figures/fig_latency.png)

**Figure 4. Per-stage latency over 240 questions.** Embedding, retrieval and reranking each take well under a second.
Generation and validation (the two LLM calls) dominate both the median and the tail of the 6.1 s mean end-to-end latency.

---

## Open questions

1. **Ablation switches.** There are no flags today for: no reranker, no scope filter, no semantic verifier. Should they be
   added as environment variables (like `RAG_MULTIPART`) so the ablation table in Section 7 can be filled from config alone?
2. **Abstention evaluation.** fresh-240 has no unanswerable items, so correct-abstention is unmeasured. The
   `completely_unanswerable` and `partially_answerable` categories of `complex-110` cover it, but they have not been run yet.

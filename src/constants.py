"""
constants.py — Gate 1 vocabulary, patterns, and industry constants.

Core design principle:
    Titles are (seniority?) + (domain?) + ROLE_NOUN.
    The ROLE_NOUN is the subject: what this person IS.
    The domain modifier is the context: what field they work in.

    "ML Engineer"           → subject=Engineer, domain=ML        → PASS
    "Business Analyst"      → subject=Analyst, domain=Business    → BORDERLINE
    "Mechanical Engineer"   → subject=Engineer, domain=Mechanical → DISQUALIFY
    "Operations Manager"    → subject=Manager, domain=Operations  → DISQUALIFY

    The domain modifier changes the verdict for ambiguous role nouns.
    It never saves a hard-disqualify role noun.
"""

# ─────────────────────────────────────────────────────────────────
#  SENIORITY / POSITION PREFIXES  (strip before role classification)
# ─────────────────────────────────────────────────────────────────
SENIORITY_PREFIXES = {
    "junior", "mid", "mid-level", "senior", "sr", "lead", "staff",
    "principal", "distinguished", "associate", "apprentice", "intern",
    "founding", "head", "chief",
    "i", "ii", "iii", "iv", "1", "2", "3",
    "jr.", "sr.",
}

# ─────────────────────────────────────────────────────────────────
#  HARD-PASS ROLE PATTERNS  (normalised lowercase)
#  ANY title that matches one of these exactly or as substring
#  (for compound titles like "recommendation systems engineer")
#  → PASS immediately. Unambiguous tech/ML practitioner roles.
# ─────────────────────────────────────────────────────────────────
HARD_PASS_ROLE_PATTERNS = {
    # ── ML / AI practitioners ──────────────────────────────────────
    "machine learning engineer",
    "ml engineer",
    "ai engineer",
    "applied ml engineer",
    "applied scientist",
    "applied research scientist",
    "deep learning engineer",
    "nlp engineer",
    "nlp scientist",
    "computer vision engineer",
    "cv engineer",
    "recommendation systems engineer",
    "recommender systems engineer",
    "search engineer",
    "information retrieval engineer",
    "ranking engineer",
    "relevance engineer",
    "conversational ai engineer",
    "generative ai engineer",
    "llm engineer",
    "research scientist",
    "research engineer",
    "ai researcher",
    "ml researcher",
    # ── Data practitioners ──────────────────────────────────────────
    "data scientist",
    "data engineer",
    "analytics engineer",
    "ml platform engineer",
    "mlops engineer",
    "ml infrastructure engineer",
    "data platform engineer",
    # ── Software practitioners ──────────────────────────────────────
    "software engineer",
    "software developer",
    "full stack engineer",
    "full stack developer",
    "fullstack engineer",
    "fullstack developer",
    "backend engineer",
    "backend developer",
    "frontend engineer",
    "frontend developer",
    "platform engineer",
    "infrastructure engineer",
    "site reliability engineer",
    "sre",
    "devops engineer",
    "cloud engineer",
    "cloud architect",
    "solutions architect",
    "software architect",
    "systems engineer",
    "embedded engineer",
    "mobile developer",
    "mobile engineer",
    "android developer",
    "android engineer",
    "ios developer",
    "ios engineer",
    ".net developer",
    "java developer",
    "python developer",
    "qa engineer",
    "test engineer",
    "automation engineer",
    # ── Generic practitioner catch-alls ────────────────────────────
    # (only used for exact bare-title match; NOT for substring to
    #  avoid false-positives like "support engineer")
    "engineer",
    "developer",
    "programmer",
    "coder",
    "architect",
    "scientist",
    "researcher",
}

# ─────────────────────────────────────────────────────────────────
#  HARD-DISQUALIFY ROLE PATTERNS  (normalised lowercase)
#  These are clearly non-tech roles.
#  Physical-domain engineers (civil, mechanical, …) live here
#  because the DOMAIN makes them non-tech even though "engineer"
#  appears in their title.
# ─────────────────────────────────────────────────────────────────
HARD_DISQUALIFY_ROLE_PATTERNS = {
    # ── Physical / domain engineering ──────────────────────────────
    "civil engineer",
    "mechanical engineer",
    "structural engineer",
    "electrical engineer",
    "aerospace engineer",
    "chemical engineer",
    "materials engineer",
    "automotive engineer",
    "manufacturing engineer",
    "process engineer",
    "industrial engineer",
    # ── HR / People ────────────────────────────────────────────────
    "hr manager",
    "human resources manager",
    "human resources business partner",
    "hrbp",
    "recruiter",
    "talent acquisition",
    "talent manager",
    "people operations",
    "people manager",
    # ── Marketing ──────────────────────────────────────────────────
    "marketing manager",
    "digital marketing manager",
    "content marketer",
    "content writer",
    "copywriter",
    "seo specialist",
    "social media manager",
    "brand manager",
    "growth manager",
    "performance marketer",
    # ── Sales ──────────────────────────────────────────────────────
    "sales executive",
    "account executive",
    "sales manager",
    "business development manager",
    "bdm",
    "relationship manager",
    "customer success manager",
    "sales representative",
    # ── Finance / Accounting ────────────────────────────────────────
    "accountant",
    "financial analyst",
    "finance manager",
    "controller",
    "bookkeeper",
    "tax consultant",
    "auditor",
    "chartered accountant",
    "ca",
    # ── Operations (non-tech) ───────────────────────────────────────
    "operations manager",
    "office manager",
    "supply chain manager",
    "logistics manager",
    "warehouse manager",
    "procurement manager",
    # ── Customer support ───────────────────────────────────────────
    "customer support",
    "customer service",
    "support agent",
    "technical support",
    # ── Design (non-dev) ────────────────────────────────────────────
    "graphic designer",
    "visual designer",
    "art director",
    "creative director",
    "motion designer",
    # ── Other clearly non-tech ─────────────────────────────────────
    "administrative assistant",
    "executive assistant",
    "secretary",
    "legal counsel",
    "attorney",
    "lawyer",
}

# ─────────────────────────────────────────────────────────────────
#  BORDERLINE ROLE PATTERNS
#  These need career history scan + industry cross-check.
#  BORDERLINE (soft pass) if: ANY tech title in career history
#  OR current industry is tech.
#  DISQUALIFY otherwise.
# ─────────────────────────────────────────────────────────────────
BORDERLINE_ROLE_PATTERNS = {
    # Analyst titles — data/analytics (keep) vs business (disqualify)
    "business analyst",
    "data analyst",
    "bi analyst",
    "business intelligence analyst",
    "strategy analyst",
    "management consultant",
    "consultant",
    # Project / Program management
    "project manager",
    "program manager",
    "technical program manager",
    "tpm",
    "product manager",
    "delivery manager",
}

# ─────────────────────────────────────────────────────────────────
#  BASE ROLE NOUNS  (local to gate1; not exported)
#  When one of these appears in a title, we apply domain-modifier
#  logic instead of a flat pattern lookup.
# ─────────────────────────────────────────────────────────────────
BASE_ROLE_NOUNS = {
    "engineer", "developer", "architect",
    "scientist", "researcher", "programmer",
}

# ─────────────────────────────────────────────────────────────────
#  TECH DOMAIN MODIFIERS
#  Compound-before-role-noun: confirms a tech practitioner role.
# ─────────────────────────────────────────────────────────────────
TECH_DOMAIN_MODIFIERS = {
    "software", "ml", "machine learning", "ai", "artificial intelligence",
    "deep learning", "nlp", "natural language", "computer vision",
    "data", "cloud", "platform", "infrastructure", "backend", "frontend",
    "full stack", "fullstack", "mobile", "android", "ios", "web",
    "devops", "sre", "site reliability", "security", "network",
    "embedded", "firmware", "systems", "distributed", "applied",
    "research", "analytics", "mlops", "search", "recommendation",
    "information retrieval", "ranking", "relevance",
}

# ─────────────────────────────────────────────────────────────────
#  PHYSICAL / NON-TECH DOMAIN MODIFIERS
#  When these appear before "engineer", it's a physical role.
# ─────────────────────────────────────────────────────────────────
PHYSICAL_DOMAIN_MODIFIERS = {
    "civil", "mechanical", "structural", "electrical", "chemical",
    "aerospace", "automotive", "materials", "manufacturing", "process",
    "industrial", "environmental", "geotechnical", "petroleum",
    "marine", "nuclear", "biomedical",
}

# ─────────────────────────────────────────────────────────────────
#  INDUSTRY CLASSIFICATION
# ─────────────────────────────────────────────────────────────────
TECH_INDUSTRIES = {
    "software", "technology", "internet", "saas",
    # NOTE: "it services" / "it & services" / "information technology" are
    # deliberately EXCLUDED. In this dataset that tag is the employer's
    # sector (TCS/Wipro/Infosys/Cognizant/etc.), not the employee's
    # function — it shows up identically for HR Managers, Accountants,
    # Operations Managers, and Civil Engineers as it does for engineers.
    # The JD itself flags career-long IT-services/consulting-only profiles
    # as a red flag, not a positive tech signal, so this tag must not be
    # used to rescue an otherwise non-tech BORDERLINE title at Gate 1.
    "artificial intelligence", "machine learning", "ai/ml", "ai",
    "data science", "analytics",
    "fintech", "edtech", "healthtech", "hrtech", "proptech",
    "e-commerce", "ecommerce", "food delivery", "food tech",
    "ride sharing", "transportation technology",
    "cloud computing", "cybersecurity", "semiconductors",
    "consumer electronics", "telecommunications",
    "tech", "startup", "gaming",
}

# Consulting / staffing firms called out in the JD as a red flag when they
# represent someone's *entire* career with no product-company experience.
# Not used by Gate 1 directly (Gate 1 only needs to NOT treat these as a
# positive signal) — exposed here for downstream gates / scoring layer.
CONSULTING_FIRM_INDUSTRIES = {
    "it services", "it & services", "information technology",
}
CONSULTING_FIRM_NAMES = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini",
    "hcl", "tech mahindra", "mindtree", "mphasis",
}

NON_TECH_INDUSTRIES = {
    "manufacturing", "paper products", "retail", "construction",
    "real estate", "hospitality", "restaurant", "agriculture",
    "mining", "government", "non-profit", "nonprofit",
    "legal services", "accounting", "marketing services",
    "advertising", "public relations", "media", "publishing",
    "consumer goods", "fmcg", "automotive", "oil and gas", "energy",
    "insurance", "banking", "conglomerate",
}

RESEARCH_INDUSTRIES = {
    "research", "academia", "university", "academic",
    "national lab", "think tank", "r&d",
}

# ─────────────────────────────────────────────────────────────────
#  STRONG PRODUCTION SIGNALS — DEPRECATED, DO NOT USE
#  The second pattern uses an unbounded `.*` between the verb group
#  and the artifact group, which lets a verb in one sentence pair
#  with an unrelated noun several sentences later. Verified false
#  positive: a content-writer/SEO description containing the words
#  "AI" and "production" (in unrelated sentences) matched as ML
#  ownership evidence. Kept here only so old references don't crash;
#  every gate file built from gate1_title.py onward uses the bounded
#  OWNERSHIP_VERB_ALT / ML_ARTIFACT_ALT pair below instead.
# ─────────────────────────────────────────────────────────────────
PRODUCTION_SIGNAL_PHRASES = [
    r"(built|shipped|deployed|productionized|launched)\s+(ml|ai|ranking|retrieval|search|recommendation)",
    r"(ml|ai|ranking|retrieval|embedding).*(production|users|scale)",  # BUGGY — unbounded .*
    r"(end.to.end|e2e)\s+(ml|ranking|retrieval|recommendation|search)",
    r"(owns?|owned|led|leads?)\s+(ml|ranking|retrieval|search|recommendation)",
]

# ─────────────────────────────────────────────────────────────────
#  SVO PATTERN SET 1/4 — OWNERSHIP
#  Verb + artifact, bounded to a max word-gap by the caller (do not
#  join these with `.*` — see deprecation note above). Compile as:
#
#      gap = r"(?:\s+\S+){0,6}"
#      pattern = re.compile(
#          rf"\b{OWNERSHIP_VERB_ALT}\b{gap}\s+\b{ML_ARTIFACT_ALT}\b"
#          rf"|\b{ML_ARTIFACT_ALT}\b{gap}\s+\b{OWNERSHIP_VERB_ALT}\b",
#          re.IGNORECASE,
#      )
# ─────────────────────────────────────────────────────────────────
OWNERSHIP_VERB_ALT = (
    r"(?:built|build|trained|train|shipped|ship|deployed|deploy|launched|launch|"
    r"productionized|owns?|owned|led|leads?|designed|design|architected|architect|"
    r"fine[\s-]?tuned|developed|develop)"
)
ML_ARTIFACT_ALT = (
    r"(?:ranking model|recommendation system|recommendation model|retrieval system|"
    r"search system|ranking system|embedding pipeline|vector search|semantic search|"
    r"ml model|machine learning model|nlp model|language model|neural network|"
    r"rag (?:system|pipeline)|recommender|ranking|retrieval|embeddings?|relevance model|"
    r"classifier|llms?|rag"
    r")"
)
OWNERSHIP_EVIDENCE_WORD_GAP = r"(?:\s+\S+){0,6}"

# ─────────────────────────────────────────────────────────────────
#  SVO PATTERN SET 2/4 — ADJACENCY  (organizational proximity)
#  "worked closely with the ML team" — near the work, not doing it.
#  (unchanged from Gate 1)
# ─────────────────────────────────────────────────────────────────
ADJACENCY_PHRASE_MARKERS = [
    r"exposure\s+to",
    r"familiar\s+with",
    r"background\s+in\s+(ml|ai|machine\s+learning|deep\s+learning|nlp|data\s+science)",
    r"knowledge\s+of",
    r"worked\s+(closely\s+)?with\s+(the\s+)?(ml|ai|data\s+science|machine\s+learning)\s+team",
    r"collaborated\s+with\s+(the\s+)?(ml|ai|data|ds)\s+team",
    r"supported\s+(ml|ai|data\s+science)\s+(team|initiative|project|effort)",
    r"assisted\s+(ml|ai|data)",
    r"partnered\s+with\s+(the\s+)?(ml|data|ai)\s+team",
]

# ─────────────────────────────────────────────────────────────────
#  SVO PATTERN SET 3/4 — CONSUMER  (API / framework usage, the
#  "API enthusiast" pattern: ML-shaped sentences whose actual verb
#  is "used X" / "integrated Y", not an ownership verb on the
#  artifact itself)
# ─────────────────────────────────────────────────────────────────
CONSUMER_TOOL_PATTERNS = [
    r"(api|langchain|openai)\s+(integration|enthusiast|wrapper|user)",
    r"using\s+(langchain|openai\s+api|chatgpt\s+api|huggingface)\s+to\s+build",
    r"integrated\s+(openai|chatgpt|gemini|claude)\s+api",
    r"built\s+(with|using)\s+(langchain|openai\s+api|llamaindex)",
    r"(used|use|leveraging|leveraged)\s+(langchain|openai\s+api|chatgpt|llamaindex)",
    r"(played|playing)\s+with\s+(the\s+)?(openai|anthropic|chatgpt)\s+api",
    r"experiment(ed|ing)?\s+with\s+(langchain|chatgpt|openai|the\s+openai\s+api)",
]

# ─────────────────────────────────────────────────────────────────
#  SVO PATTERN SET 4/4 — STUFFER  (exploration / hobbyist / course-
#  taker language — the strongest negative signal: confirms ML
#  mentions are dabbling, not work)
# ─────────────────────────────────────────────────────────────────
STUFFER_LANGUAGE_PATTERNS = [
    r"(taking|taken|completed)\s+(an?\s+)?online\s+courses?",
    r"curious\s+about\s+how",
    r"exploring\s+how",
    r"self[\s-]?taught",
    r"self[\s-]?directed\s+(ml\s+)?projects?",
    r"side\s+project",
    r"hobby\s+project",
    r"personal\s+project",
    r"for\s+fun",
    r"as\s+a\s+hobby",
    r"kaggle\s+competitions?",
    r"interested\s+in\s+transitioning",
    r"lately\s+i.?ve\s+been\s+curious",
    r"open\s+to\s+roles\s+where\s+i\s+can\s+(either\s+)?deepen",
]

# ─────────────────────────────────────────────────────────────────
#  RESEARCH-ONLY DETECTION VOCABULARY  (Gate 2, CHECK 3)
# ─────────────────────────────────────────────────────────────────
RESEARCH_LANGUAGE_PATTERNS = [
    r"published",
    r"publication",
    r"\bpaper\b",
    r"peer.review",
    r"conference\s+(paper|proceedings|submission)",
    r"academic",
    r"hypothesis",
    r"conducted\s+(a|the)?\s*study",
    r"\bthesis\b",
    r"dissertation",
    r"research\s+lab",
    r"research\s+group",
    r"principal\s+investigator",
    r"co[\s-]?authored",
]

# ─────────────────────────────────────────────────────────────────
#  DEPLOYMENT LANGUAGE  (Gate 2, CHECK 3 negative-signal / CHECK 5
#  positive-signal — explicit confirmation work reached real users)
# ─────────────────────────────────────────────────────────────────
DEPLOYMENT_LANGUAGE_PATTERNS = [
    r"shipped\s+to\s+users",
    r"deployed\s+to\s+production",
    r"in\s+production",
    r"real\s+user\s+traffic",
    r"live\s+traffic",
    r"online\s+a\s?/\s?b\s+test",
    r"rolled\s+out\s+to",
    r"production\s+traffic",
    r"serving\s+(live\s+)?traffic",
    r"pushed\s+to\s+prod\b",
    r"general\s+availability",
    r"\bga\s+release\b",
]

# ─────────────────────────────────────────────────────────────────
#  SPECIFICITY MARKERS  (Gate 2, CHECK 4 — the "specificity boost":
#  named metrics, latency targets, failure modes. Presence of any of
#  these is strong evidence the person actually operated the system,
#  not just called an API once.)
# ─────────────────────────────────────────────────────────────────
SPECIFICITY_MARKER_PATTERNS = [
    r"ndcg",
    r"mrr@?\d*",
    r"precision@\d+",
    r"recall@\d+",
    r"\bauc\b",
    r"f1[\s-]?score",
    r"\blatency\b",
    r"\bp9[059]\b",
    r"click[\s-]?through\s+rate",
    r"\bctr\b",
    r"conversion\s+rate",
    r"\d+\s?%",
    r"\d+\s?ms\b",
    r"embedding\s+drift",
    r"model\s+drift",
    r"data\s+drift",
    r"cold\s+start",
    r"index\s+refresh",
    r"retrieval[\s-]?quality\s+regression",
    r"\bcanary\b",
    r"shadow\s+deployment",
    r"\brollback\b",
    r"a\s?/\s?b\s+test",
    r"offline.{0,3}online\s+correlation",
]

# ─────────────────────────────────────────────────────────────────
#  ML DOMAIN KEYWORDS  (Gate 2, CHECK 2 — broad-recall lexical
#  presence check, deliberately looser than the SVO ownership set;
#  this only asks "does ML vocabulary show up here at all", not
#  "is it framed as ownership")
# ─────────────────────────────────────────────────────────────────
ML_DOMAIN_KEYWORDS = [
    r"machine\s+learning", r"deep\s+learning", r"neural\s+network",
    r"\bnlp\b", r"natural\s+language\s+processing", r"computer\s+vision",
    r"\branking\b", r"\bretrieval\b", r"\brecommendation\b", r"\brecommender\b",
    r"embeddings?", r"\bllms?\b", r"large\s+language\s+model",
    r"\brag\b", r"transformer", r"\bbert\b", r"\bgpt\b",
    r"fine[\s-]?tun", r"reinforcement\s+learning",
    r"classification\s+model", r"regression\s+model", r"clustering",
    r"feature\s+engineering", r"model\s+training", r"\binference\b",
    r"vector\s+search", r"semantic\s+search",
    r"xgboost", r"lightgbm", r"pytorch", r"tensorflow", r"scikit-learn",
    r"hugging\s+face",
]

# ─────────────────────────────────────────────────────────────────
#  GATE 1 RESCUE — GENERAL TECH EVIDENCE  (BORDERLINE path only)
#
#  Root-cause fix for the CAND_0001046 class of false negative: a
#  "Data Analyst" / "Business Analyst" / "PM" whose current-role text
#  is dense with real backend/data-engineering substance but contains
#  ZERO ml-specific vocabulary. The existing OWNERSHIP_VERB_ALT +
#  ML_ARTIFACT_ALT pattern is scoped to ML artifacts on purpose (it's
#  reused verbatim by Gate 2 / Scoring Layer 1, where ML-narrowness is
#  correct) — so it will never fire for a person who owns a data
#  warehouse but has never touched ML.
#
#  Gate 1's actual question is "is this person in tech at all", not
#  "is this person doing ML". These two constants exist to answer
#  *that* question for BORDERLINE_ROLE_PATTERNS titles specifically.
#
#  Deliberately NOT wired into HARD_DISQUALIFY_ROLE_PATTERNS rescue:
#  validated against the full 100K set, marketing/HR/sales/accounting/
#  ops/civil/mech titles never exceed 1 incidental tool mention (vs.
#  a clean 5-8 mention cluster for genuine mistitled engineers in the
#  BORDERLINE set) — so there is nothing there to rescue, and the JD's
#  own stance ("a marketing manager cannot be your candidate no matter
#  what their skills section says") argues for keeping the higher
#  ML-specific bar for those titles regardless.
# ─────────────────────────────────────────────────────────────────
GENERAL_TECH_ARTIFACT_ALT = (
    r"(?:data pipeline|data warehouse|data infrastructure|backend system|"
    r"backend service|rest api|distributed system|microservices|"
    r"database schema|etl pipeline|orchestration layer|ci\/cd pipeline|"
    r"cloud infrastructure|kubernetes cluster|software architecture|"
    r"technical infrastructure|analytics infrastructure)"
)

# Unambiguous engineering tool/language/framework tokens. Deliberately
# excludes business-analytics tools with dual-use ambiguity (Excel,
# Tableau, Power BI, Salesforce, Google Analytics, HubSpot) — those
# show up identically in genuinely non-technical roles.
TECH_TOOL_TOKENS = [
    r"\bpython\b", r"\bjava\b", "sql", "spark", "pyspark", "airflow",
    "kafka", "kubernetes", "docker", "postgres", "postgresql", "mongodb",
    "redis", "snowflake", "dbt", "terraform", r"\baws\b", r"\bgcp\b",
    r"\bazure\b", "react", "angular", r"vue\.js", "django", "fastapi",
    "flask", "spring boot", "typescript", "javascript", r"\bgolang\b",
    r"\brust\b", "kotlin", "swift", "elasticsearch", "opensearch",
    "graphql", r"\bgrpc\b", r"ci\/cd", "jenkins", "bigquery", "hadoop",
    "hive", r"c\+\+", r"c#", r"\.net\b", "scala", "microservices",
    "rabbitmq", "celery", "nginx", "faiss", "pinecone", "weaviate",
    "qdrant", "milvus", "xgboost", "lightgbm", "pytorch", "tensorflow",
    "scikit-learn", "hugging face", "huggingface",
]

# Validated threshold: full-100K histogram shows {0,1} for non-signal
# and a clean jump to {5,6,7,8} for genuine mistitled-engineer cases —
# nothing in between. 2 is a safe cut with wide margin either side.
MIN_TOOL_HITS_FOR_RESCUE = 2

# ─────────────────────────────────────────────────────────────────
#  SCORING LAYER 1 — PARTICIPATION VERBS  (50% ownership credit tier)
#  Sits between OWNERSHIP_VERB_ALT (100% credit) and
#  ADJACENCY_PHRASE_MARKERS (20% credit).
# ─────────────────────────────────────────────────────────────────
PARTICIPATION_VERB_ALT = (
    r"(?:contributed to|helped build|helped design|helped develop|helped ship|"
    r"worked on|collaborated on|assisted with|co-built|co-developed|"
    r"was part of the team that|pair-programmed|worked alongside|"
    r"supported the development of)"
)

# ─────────────────────────────────────────────────────────────────
#  SCORING LAYER 1 — CORE SIGNAL ARTIFACTS (0-1 ML depth score)
#  Each maps to one of the five "core signals (high weight)" in the
#  architecture. Kept separate from ML_ARTIFACT_ALT (Gate 2's broad
#  ML-presence sweep) because Scoring Layer 1 needs each signal
#  scored independently, not pooled into one ownership check.
# ─────────────────────────────────────────────────────────────────
EMBEDDING_RETRIEVAL_ARTIFACT_ALT = (
    r"(?:sentence[\s-]?transformers?|\bbge\b|\be5\s+embeddings?|"
    r"openai\s+embeddings?|embedding[\s-]based\s+retrieval|"
    r"embedding\s+pipeline|dense\s+retrieval|semantic\s+search|"
    r"vector\s+embeddings?|text\s+embeddings?)"
)
VECTOR_DB_ARTIFACT_ALT = (
    r"(?:pinecone|weaviate|qdrant|milvus|faiss|elasticsearch|opensearch|"
    r"hybrid\s+search|vector\s+database|vector\s+store|vector\s+index)"
)
EVAL_FRAMEWORK_ARTIFACT_ALT = (
    r"(?:ndcg|mrr@?\d*|map@\d+|mean\s+average\s+precision|"
    r"a\s?/\s?b\s+test|offline.{0,3}online\s+correlation|"
    r"evaluation\s+framework|evaluation\s+pipeline|eval\s+framework)"
)
RANKING_SHIPPED_ARTIFACT_ALT = (
    r"(?:ranking\s+system|ranking\s+model|ranking\s+pipeline|"
    r"recommendation\s+system|recommender\s+system|search\s+ranking|"
    r"relevance\s+ranking|learning[\s-]to[\s-]rank)"
)
PYTHON_EVIDENCE_TOKEN_ALT = (
    r"(?:\bpython\b|pytorch|tensorflow|scikit-learn|\bsklearn\b|"
    r"\bpandas\b|\bnumpy\b|pyspark|fastapi|\bflask\b|\bdjango\b|jupyter)"
)

# ─────────────────────────────────────────────────────────────────
#  SCORING LAYER 1 — SPECIFICITY: NAMED DECISIONS WITH RATIONALE
#  SPECIFICITY_MARKER_PATTERNS (existing) already covers named metrics
#  and named failure modes. This third category catches causal/
#  trade-off language — evidence of a reasoned design decision rather
#  than a listed fact.
# ─────────────────────────────────────────────────────────────────
RATIONALE_MARKER_PATTERNS = [
    r"\bbecause\b",
    r"in\s+order\s+to",
    r"chose\s+\w+\s+over\s+\w+",
    r"opted\s+for",
    r"switched\s+from\s+.+?\s+to\s+",
    r"trade[\s-]?off",
    r"evaluated\s+\w+\s+(?:vs\.?|versus)\s+\w+",
    r"decided\s+to",
    r"instead\s+of",
]

# ─────────────────────────────────────────────────────────────────
#  TITLE TIER TAXONOMY  (Gate 1 filter — 4-tier classification used
#  as a downstream FEATURE, distinct from the PASS/BORDERLINE/
#  DISQUALIFY gate verdict. Subdivides HARD_PASS_ROLE_PATTERNS into
#  ML-specialized vs general-software practitioner roles.)
# ─────────────────────────────────────────────────────────────────
TECH_ML_ROLE_PATTERNS = {
    "machine learning engineer", "ml engineer", "ai engineer",
    "applied ml engineer", "applied scientist", "applied research scientist",
    "deep learning engineer", "nlp engineer", "nlp scientist",
    "computer vision engineer", "cv engineer",
    "recommendation systems engineer", "recommender systems engineer",
    "search engineer", "information retrieval engineer", "ranking engineer",
    "relevance engineer", "conversational ai engineer", "generative ai engineer",
    "llm engineer", "research scientist", "research engineer",
    "ai researcher", "ml researcher",
    "data scientist", "ml platform engineer", "mlops engineer",
    "ml infrastructure engineer",
}
# Everything else in HARD_PASS_ROLE_PATTERNS is "tech_general" by
# subtraction (computed in gate1_filter.py rather than duplicated here).
# ─────────────────────────────────────────────────────────────────
#  BONUS / PENALTY LAYER VOCABULARY  (bonus_penalty_layer.py)
#
#  ADDED WHEN PACKAGING THE PIPELINE (Dec 2026). bonus_penalty_layer.ipynb
#  imported these nine names, but they were never defined in this file,
#  so that layer could not run. The patterns below implement exactly what
#  the layer's own docstring specifies (LoRA/QLoRA/PEFT fine-tuning,
#  learning-to-rank, distributed systems / inference at scale, HR-tech or
#  recruiting-tech exposure, open source; CV/speech/robotics without any
#  NLP/IR signal; title seniority for the <18-month title-chasing check).
#  Treat them like the layer's bonus/penalty magnitudes: tunable.
# ─────────────────────────────────────────────────────────────────
LORA_QLORA_PEFT_PATTERNS = [
    r"\bq?lora\b",
    r"\bpeft\b",
    r"parameter[\s-]efficient\s+fine[\s-]?tun",
    r"\badapters?\s+(?:layers?|tuning)\b",
    r"fine[\s-]?tun\w*\s+(?:\w+\s+){0,4}(?:llama|mistral|llms?|gpt|bert|t5|qwen)\b",
]

LEARNING_TO_RANK_PATTERNS = [
    r"learning[\s-]to[\s-]rank",
    r"\bltr\b",
    r"lambda\s?mart",
    r"lambda\s?rank",
    r"xgb\s?ranker|lgbm\s?ranker|rank:(?:pairwise|ndcg|map)",
    r"pairwise\s+(?:ranking|loss)|listwise",
    r"neural\s+(?:ltr|ranker|ranking\s+model)",
]

DISTRIBUTED_SCALE_PATTERNS = [
    r"distributed\s+(?:training|systems?|inference|computing)",
    r"inference\s+at\s+scale",
    r"\b(?:spark|ray|dask|horovod|kubernetes|k8s)\b",
    r"\d[\d,.]*\s?(?:k|m|million|billion)?\+?\s+(?:qps|queries\s+per\s+second|requests\s+per\s+second)",
    r"(?:millions|billions)\s+of\s+(?:users|requests|queries|documents|items)",
    r"sharded|horizontal(?:ly)?\s+scal",
]

HR_RECRUITING_TECH_PATTERNS = [
    r"\b(?:hr|recruit(?:ing|ment)?|talent|hiring)[\s-]?(?:tech|platform|marketplace|product|software)",
    r"applicant\s+tracking",
    r"\bats\b",
    r"job\s+(?:matching|recommendations?|search|marketplace)",
    r"candidate\s+(?:matching|ranking|search|sourcing|discovery)",
    r"resume\s+(?:parsing|matching|screening)",
]

OPEN_SOURCE_PATTERNS = [
    r"open[\s-]source",
    r"\bmaintainer\b",
    r"contribut\w*\s+(?:\w+\s+){0,3}(?:to\s+)?(?:pytorch|tensorflow|scikit[\s-]?learn|hugging\s?face|transformers|langchain|faiss|lucene|elasticsearch|vespa)",
    r"pull\s+requests?\s+(?:merged|to)",
]

CV_SPEECH_ROBOTICS_PATTERNS = [
    r"computer\s+vision",
    r"image\s+(?:classification|segmentation|recognition|generation)",
    r"object\s+detection",
    r"\b(?:yolo|opencv)\b",
    r"\bspeech\b",
    r"\basr\b|\btts\b",
    r"robotics?",
    r"\bslam\b",
    r"autonomous\s+(?:driving|vehicles?|navigation)",
    r"lidar",
]

NLP_IR_PRESENCE_PATTERNS = [
    r"\bnlp\b",
    r"natural\s+language",
    r"information\s+retrieval",
    r"\bretriev\w*",
    r"\branking\b|\brankers?\b",
    r"\bsearch\b",
    r"recommend\w*",
    r"embeddings?",
    r"\bllms?\b|language\s+models?",
    r"semantic",
    r"\brag\b",
]

# Seniority rank of a title token; _title_seniority_rank() returns 2
# (implicit mid-level) when no token below is present.
TITLE_SENIORITY_RANK = {
    "intern": 0, "trainee": 0, "apprentice": 0,
    "junior": 1, "jr": 1, "associate": 1, "graduate": 1,
    "senior": 3, "sr": 3,
    "lead": 4, "staff": 4,
    "principal": 5, "architect": 5,
    "head": 6, "director": 6,
    "vp": 7, "chief": 8, "cto": 8,
}

# Title chasing: a role shorter than this followed by a more senior title.
TITLE_CHASING_MAX_DURATION_MONTHS = 18

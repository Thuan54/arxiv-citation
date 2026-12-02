import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

MONITOR_ENABLED = False

IDS_FILE = ROOT / "data/inputs/arxiv_ids.txt"
JSONL_FILE = ROOT / "data/metadata/papers.jsonl"
S2_REFERENCES_FILE = ROOT / "data/metadata/s2_references.jsonl"
PAPERS_TABLE_FILE = ROOT / "data/metadata/papers_table.jsonl"
REFERENCES_TABLE_FILE = ROOT / "data/metadata/references_table.jsonl"
FAILURES_FILE = ROOT / "data/metadata/failures.jsonl"
METRICS_FILE = ROOT / "data/metadata/metrics.json"
RAW_DIR = ROOT / "data/raw"
PROCESSED_DIR = ROOT / "data/processed"
ELEMENTS_FILE = PROCESSED_DIR / "elements.jsonl"
HIERARCHY_FILE = PROCESSED_DIR / "hierarchy.jsonl"
PARSED_VERSIONS_FILE = PROCESSED_DIR / "versions.jsonl"
PARSED_DIR = ROOT / "data/parsed"
BIBTEX_FILE = PARSED_DIR / "bibtex.jsonl"
BIBTEX_ENTRIES_FILE = PARSED_DIR / "bibtex_entries.jsonl"
BIBTEX_STATS_FILE = PARSED_DIR / "bibtex_stats.json"

BATCH_SIZE = 50

NUM_DOWNLOADERS = 2
NUM_EXTRACTORS = 2

DOWNLOAD_QUEUE_SIZE =  BATCH_SIZE * 4
EXTRACTION_QUEUE_SIZE = BATCH_SIZE * 4


API_INTERVAL = 3.0

SOURCE_BURST_SIZE = 4
SOURCE_BURST_PAUSE = 1.0


API_TIMEOUT = 10
DOWNLOAD_TIMEOUT = 15
USER_AGENT = "HCMUS-IntroDS-Crawler/1.0 (academic project)"

QUEUE_SIZE = BATCH_SIZE * 4

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".pdf",
    ".eps",
    ".gif",
    ".bmp",
    ".ps",
}


# --- Semantic Scholar (reference metadata) ---------------------------------
# Optional free API key: export S2_API_KEY=... before post-crawl enrichment.
S2_API_KEY = (
    os.environ.get("S2_API_KEY")
    or os.environ.get("SEMANTIC_SCHOLAR_API_KEY")
    or None
)
S2_TIMEOUT = 30
S2_MAX_ATTEMPTS = 5

# Spec limits: 1 request/s with a key; without one the shared pool is
# throttled (100 requests per 5 minutes ~ one request every 3 s).
S2_MIN_INTERVAL = 1.0 if S2_API_KEY else 3.1

# papers.venue comes from arXiv's journal_ref. If that is empty, use the
# venue Semantic Scholar reports (ignoring the generic "arXiv.org").
VENUE_FROM_S2_FALLBACK = True
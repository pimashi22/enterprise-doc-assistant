"""Shared configuration for document ingestion and the Streamlit app."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PERSIST_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "enterprise_docs"


def parse_demo_mode(value: str | None) -> bool:
    return (value or "").strip().lower() in {"true", "1", "yes"}


DEMO_MODE = parse_demo_mode(os.environ.get("DEMO_MODE"))
DEMO_MAX_QUESTIONS = 15


def demo_question_limit_reached(
    question_count: int,
    max_questions: int = DEMO_MAX_QUESTIONS,
) -> bool:
    return question_count >= max_questions


GROQ_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
LLM_TEMPERATURE = 0

DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 200
UPLOAD_CHUNK_SIZE = 800
UPLOAD_CHUNK_OVERLAP = 100

DEFAULT_RETRIEVAL_K = 10
DEFAULT_FETCH_K = 30
COMPANY_RETRIEVAL_K = 6
COMPANY_CANDIDATE_K = 15
UPLOAD_RETRIEVAL_K = 6

MAX_PROVIDER_ATTEMPTS = 3
RETRY_BACKOFF_BASE_SECONDS = 1

COMPANY_SOURCE_MAP = {
    "apple": "apple_10k_2024.pdf",
    "microsoft": "microsoft_10k_2024.pdf",
    "google": "google_10k_2023.pdf",
    "alphabet": "google_10k_2023.pdf",
}

EXPECTED_PDF_FILENAMES = (
    "apple_10k_2024.pdf",
    "microsoft_10k_2024.pdf",
    "google_10k_2023.pdf",
    "cbsl_executive_summary_2024.pdf",
    "cbsl_macroeconomic_developments_2024.pdf",
    "cbsl_central_bank_policies_2024.pdf",
)

INDEX_SETUP_MESSAGE = (
    f"No indexed documents were found. Add PDFs to {DATA_DIR} and run "
    "`python src/build_vectorstore.py`."
)

# Enterprise Document Intelligence Assistant

Ask grounded questions about selected public-company filings and Sri Lankan central-bank economic reports, or upload PDFs for a separate document chat.

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.38.0-FF4B4B?logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-0.3.7-1C3C3C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0.5.18-6A5ACD)
![Groq](https://img.shields.io/badge/Groq-API-F55036)
[![Tests](https://github.com/pimashi22/enterprise-doc-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/pimashi22/enterprise-doc-assistant/actions/workflows/tests.yml)

## Overview

This project is a local Streamlit retrieval-augmented generation (RAG) application for asking questions about a small collection of financial PDFs. It loads PDFs from `data/`, splits their text into chunks, embeds those chunks with BAAI BGE, and stores them in a persistent Chroma collection. For a question, it retrieves relevant passages and asks a Groq-hosted language model to answer from the supplied context.

The default knowledge base expects three SEC 10-K filings and three documents from the Central Bank of Sri Lanka (CBSL) Annual Economic Review 2024. Users can also upload PDFs in the UI; those uploads are processed in an isolated temporary vector store rather than added to the default index.

Python 3.11 is the version used by CI. Runtime dependency versions are pinned in `requirements.txt` to the project's tested set.

## Key Features

- Indexes local PDFs and persists their embeddings in ChromaDB.
- Rebuilds the default collection instead of adding duplicate chunks.
- Retrieves separately by source filing when a question names multiple supported companies, then deduplicates results by source and page.
- Rewrites follow-up questions before retrieval and displays retrieved source filenames and page numbers with answers.
- Uses a context-only prompt for the default index; the uploaded-document flow uses a separate prompt that labels any supplementary general knowledge.
- Supports multiple uploaded PDFs in an isolated temporary store and cleans up temporary files and stores when uploads are replaced or cleared.
- Shows the source filenames actually present in the default collection and provides example questions in the sidebar.
- Checks for a missing Groq API key and a missing or empty default index, and displays friendly provider errors with retries for transient failures.

## Architecture

```mermaid
flowchart TD
    subgraph Default["Default indexed documents"]
        PDFs["Six PDFs in data/"] --> Loader["PyPDFLoader<br/>load pages"]
        Loader --> Splitter["Recursive text chunking<br/>1200 chars, 200 overlap"]
        Splitter --> BGE["BGE small English embeddings"]
        BGE --> Chroma["Persistent ChromaDB<br/>chroma_db/"]
    end

    subgraph Uploads["Optional uploaded-document branch"]
        Upload["PDFs uploaded in Streamlit"] --> TempPDF["Temporary PDF files"]
        TempPDF --> UploadLoader["PyPDFLoader and upload chunking<br/>800 chars, 100 overlap"]
        UploadLoader --> UploadBGE["BGE small English embeddings"]
        UploadBGE --> TempChroma["Temporary isolated ChromaDB"]
    end

    Question["User question"] --> Route{"Which documents are active?"}
    Route -->|Default index| Followup["Rewrite follow-up question<br/>when chat history exists"]
    Followup --> Entity{"Multiple supported companies?"}
    Chroma --> Entity
    Entity -->|Yes| Filter["Per-company source filters"]
    Entity -->|No| DefaultRetrieve["Default similarity retrieval"]
    Filter --> Dedup["Deduplicate by source and page"]
    DefaultRetrieve --> Dedup
    Dedup --> StrictContext["Context and strict answer prompt"]

    TempChroma --> UploadRetrieve["Conversational upload retriever"]
    UploadRetrieve --> HybridContext["Context and hybrid upload prompt"]
    Route -->|Uploaded documents| UploadRetrieve

    StrictContext --> Groq["Groq chat model"]
    HybridContext --> Groq
    Groq --> Answer["Answer with source citations<br/>(filename and page)"]
```

## Tech Stack

| Area | Technology |
| --- | --- |
| Language and runtime | Python 3.11 |
| UI | Streamlit 1.38.0 |
| RAG orchestration | LangChain 0.3.7, langchain-community 0.3.5 |
| Vector store | ChromaDB 0.5.18, langchain-chroma 0.1.4 |
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers 3.2.1 and langchain-huggingface 0.1.2 |
| PDF loading | PyPDFLoader and pypdf 5.1.0 |
| LLM provider | Groq via langchain-groq 0.2.1 and groq 0.37.1; model configured as `openai/gpt-oss-120b` |
| Configuration | `python-dotenv` 1.0.1 |
| Tests | pytest, with a GitHub Actions workflow targeting Python 3.11 |

Dependency versions for the application stack are pinned in `requirements.txt`. The development requirements include that file and pytest.

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── tests.yml             # pytest on pushes and pull requests
├── data/
│   └── README.md                 # document sources and required filenames
├── src/
│   ├── build_vectorstore.py      # rebuild the persistent Chroma index
│   ├── config.py                 # models, paths, chunking, and retrieval settings
│   ├── load_documents.py         # PDF discovery, loading, and chunking
│   ├── provider_errors.py        # friendly provider errors and retry behavior
│   └── rag_chain.py              # prompts, retrieval, filtering, and citations
├── tests/                        # focused pytest coverage
├── .env.example                  # Groq API key placeholder
├── .gitignore
├── app.py                        # Streamlit application entry point
├── LICENSE
├── pytest.ini
├── requirements-dev.txt
└── requirements.txt              # pinned runtime dependencies
```

The PDFs and generated `chroma_db/` index are local and gitignored. Add screenshots under `docs/images/` when available.

<!-- Screenshots: place image files in docs/images/ and embed them in this section. -->

## Required Documents

Place the following files directly in `data/`. The source PDFs are not included in the repository. See [data/README.md](data/README.md) for numbered download and conversion instructions.

| Required filename | Document | Source |
| --- | --- | --- |
| `apple_10k_2024.pdf` | Apple FY2024 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm) |
| `microsoft_10k_2024.pdf` | Microsoft FY2024 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/msft-20240630.htm) |
| `google_10k_2023.pdf` | Google FY2023 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/1652044/000165204424000022/goog-20231231.htm) |
| `cbsl_executive_summary_2024.pdf` | CBSL Annual Economic Review 2024 — executive summary | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |
| `cbsl_macroeconomic_developments_2024.pdf` | CBSL Annual Economic Review 2024 — macroeconomic developments | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |
| `cbsl_central_bank_policies_2024.pdf` | CBSL Annual Economic Review 2024 — central bank policies | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |

SEC filings are provided as web pages; save or convert each filing to PDF and use the exact filename above. For CBSL, obtain the 2024 Annual Economic Review from the publication page and save the corresponding three report sections as separate PDFs using the required names.

## Setup

### Windows PowerShell

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

In `.env`, replace the placeholder with your Groq API key. Obtain and place all six PDFs in `data/` as listed in [Required Documents](#required-documents), then build the index and start the app:

```powershell
python src\build_vectorstore.py
streamlit run app.py
```

### macOS and Linux

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
${EDITOR:-nano} .env
```

In `.env`, replace the placeholder with your Groq API key. Obtain and place all six PDFs in `data/` as listed in [Required Documents](#required-documents), then build the index and start the app:

```bash
python src/build_vectorstore.py
streamlit run app.py
```

The index is saved in `chroma_db/`. Re-run the build command after adding or replacing source PDFs; each build recreates the collection.

## Usage

Open the local URL printed by Streamlit, then ask questions such as:

- “What was Apple's total revenue and how did it compare to Microsoft's?”
- “What are the main risk factors mentioned in Google's 10-K?”
- “Summarize the CBSL's stance on monetary policy.”

The default collection prompt answers from retrieved document context and says when the documents do not contain the answer. Follow-up questions use the conversation history to resolve references. You can alternatively upload one or more PDFs in the sidebar to chat with those files in a separate temporary index. Answers show the source filename and page where available.

## Testing

Install the development dependencies and run the test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests cover PDF loading and chunking, vector-store rebuild behavior, source filtering and deduplication, prompt selection, empty-index handling, and provider error/retry behavior. Embeddings are replaced with deterministic fakes in tests so they do not download the configured embedding model.

## Limitations

- A valid Groq API key and network access to the Groq API are required to generate answers.
- The application and Chroma index are local; deployment and multi-user persistence are not configured.
- There is no user authentication or access-control layer.
- Retrieved text from uploaded PDFs is sent to Groq as context for answer generation. Do not upload documents you are not permitted to share with the provider.
- The configured sources and prompts target English-language financial documents; other languages and document types have not been evaluated.
- The project is pinned to LangChain 0.3 and uses its legacy chain APIs; it has not been migrated to LangChain 1.x.

## Roadmap

- Migrate the RAG implementation to LangChain 1.x.
- Add an evaluation set and repeatable measurements for retrieval quality.
- Prepare and document a deployment configuration.
- Add authentication and appropriate access controls.

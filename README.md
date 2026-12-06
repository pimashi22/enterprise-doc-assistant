<h1 align="center">📄 Enterprise Document Intelligence Assistant</h1>

<h3 align="center">Cited answers from company filings and central-bank reports, powered by RAG</h3>

<p align="center">
  <strong>Ask grounded questions about SEC 10-K filings and Sri Lankan central-bank economic reports, or upload your own PDFs for a separate document chat. Every answer shows its source file and page.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/LangChain-RAG-1C3C3C?style=for-the-badge" alt="LangChain">
  <img src="https://img.shields.io/badge/ChromaDB-Vector%20Store-6A5ACD?style=for-the-badge" alt="ChromaDB">
  <img src="https://img.shields.io/badge/Groq-LLM-F55036?style=for-the-badge" alt="Groq">
</p>

<p align="center">
  <a href="https://github.com/pimashi22/enterprise-doc-assistant/actions/workflows/tests.yml"><img src="https://github.com/pimashi22/enterprise-doc-assistant/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square" alt="License">
  <img src="https://img.shields.io/badge/embeddings-BAAI%20bge--small--en--v1.5-blue?style=flat-square" alt="Embeddings">
</p>

<p align="center">
  <a href="https://enterprise-doc-assistant.streamlit.app/"><img src="https://img.shields.io/badge/🚀%20Live%20Demo-Open%20App-success?style=for-the-badge" alt="Live Demo"></a>
</p>

<p align="center">
  <sub>The public demo allows 15 questions per session and has uploads disabled. It may take a minute to wake up if it has been idle.</sub>
</p>

<p align="center">
  <a href="#overview">Overview</a> •
  <a href="#features">Features</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#tech-stack">Tech Stack</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#limitations">Limitations</a>
</p>

<!-- SCREENSHOT: save an image as docs/images/app-overview.png, then uncomment
<p align="center">
  <img src="docs/images/app-overview.png" alt="Enterprise Document Intelligence Assistant" width="90%">
</p>
-->

---

## 🚀 Live Demo

> **[👉 Try the Live App](https://enterprise-doc-assistant.streamlit.app/)**
---

<a id="overview"></a>
## 🔎 Overview

This is a local **retrieval-augmented generation (RAG)** application built with Streamlit. It loads PDFs from `data/`, splits them into chunks, embeds them with BAAI BGE, and stores them in a persistent ChromaDB collection. For each question it retrieves the most relevant passages and asks a Groq-hosted language model to answer **only from the supplied context**, with citations.

The default knowledge base covers **three SEC 10-K filings** (Apple, Microsoft, Google) and **three Central Bank of Sri Lanka (CBSL) Annual Economic Review 2024 documents**. You can also upload your own PDFs in the sidebar. Uploads are handled in an isolated temporary store and never mixed into the default index.

### 📊 At a Glance

| 📚 Source PDFs | 📄 Pages indexed | 🧩 Chunks | 🧪 Automated tests | 🤖 LLM |
| :---: | :---: | :---: | :---: | :---: |
| **6** | **449** | **1,419** | **20** | **Groq** |

### 📈 The Default Corpus

```mermaid
pie showData title Pages indexed per document (449 total)
    "Microsoft 10-K 2024" : 161
    "Google 10-K 2023" : 136
    "Apple 10-K 2024" : 78
    "CBSL Macroeconomic Developments" : 54
    "CBSL Central Bank Policies" : 18
    "CBSL Executive Summary" : 2
```

---

<a id="features"></a>
## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

### 🎯 Grounded, Cited Answers

- Context-only prompt for the default index
- Source filename and page shown with every answer
- Says so when the documents do not contain the answer

</td>
<td width="50%" valign="top">

### 🏢 Multi-Company Retrieval

- Detects questions that name several supported companies
- Retrieves separately per filing, so one company cannot crowd out another
- Deduplicates results by source and page

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 💬 Conversational Follow-ups

- Rewrites follow-up questions using chat history before retrieval
- Understands references like "what about last year?"
- Sidebar with example questions

</td>
<td width="50%" valign="top">

### 📤 Upload Your Own PDFs

- Multiple PDFs in an isolated temporary vector store
- Separate prompt that labels any supplementary general knowledge
- Temporary files and stores are cleaned up when uploads are replaced or cleared

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🛡️ Reliability

- Checks for a missing Groq API key with a clear setup message
- Detects a missing or empty index and says how to build it
- Friendly provider errors with retries for transient failures

</td>
<td width="50%" valign="top">

### ♻️ Repeatable Indexing

- Rebuilding recreates the collection, so there are no duplicate chunks
- Portable source paths (forward slashes) for Windows and Linux
- Sidebar lists the sources actually present in the index

</td>
</tr>
</table>

---

<a id="architecture"></a>
## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph Default["📚 Default indexed documents"]
        PDFs["Six PDFs in data/"] --> Loader["PyPDFLoader<br/>load pages"]
        Loader --> Splitter["Recursive text chunking<br/>1200 chars, 200 overlap"]
        Splitter --> BGE["BGE small English embeddings"]
        BGE --> Chroma[("Persistent ChromaDB<br/>chroma_db/")]
    end

    subgraph Uploads["📤 Optional uploaded-document branch"]
        Upload["PDFs uploaded in Streamlit"] --> TempPDF["Temporary PDF files"]
        TempPDF --> UploadLoader["PyPDFLoader and upload chunking<br/>800 chars, 100 overlap"]
        UploadLoader --> UploadBGE["BGE small English embeddings"]
        UploadBGE --> TempChroma[("Temporary isolated ChromaDB")]
    end

    Question(["💬 User question"]) --> Route{"Which documents<br/>are active?"}
    Route -->|Default index| Followup["Rewrite follow-up question<br/>when chat history exists"]
    Followup --> Entity{"Multiple supported<br/>companies?"}
    Chroma --> Entity
    Entity -->|Yes| Filter["Per-company source filters"]
    Entity -->|No| DefaultRetrieve["Default similarity retrieval"]
    Filter --> Dedup["Deduplicate by source and page"]
    DefaultRetrieve --> Dedup
    Dedup --> StrictContext["Context and strict answer prompt"]

    Route -->|Uploaded documents| UploadRetrieve["Conversational upload retriever"]
    TempChroma --> UploadRetrieve
    UploadRetrieve --> HybridContext["Context and hybrid upload prompt"]

    StrictContext --> Groq{{"🤖 Groq chat model"}}
    HybridContext --> Groq
    Groq --> Answer(["✅ Answer with source citations<br/>filename and page"])

    style Question fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style Groq fill:#fef3c7,stroke:#d97706,color:#78350f
    style Answer fill:#d1fae5,stroke:#059669,color:#064e3b
```

---

<a id="tech-stack"></a>
## 🛠️ Tech Stack

| Area | Technology |
| --- | --- |
| **Language and runtime** | Python 3.11 |
| **UI** | Streamlit 1.38.0 |
| **RAG orchestration** | LangChain 0.3.7, langchain-community 0.3.5 |
| **Vector store** | ChromaDB 0.5.18, langchain-chroma 0.1.4 |
| **Embeddings** | `BAAI/bge-small-en-v1.5` via sentence-transformers 3.2.1 and langchain-huggingface 0.1.2 |
| **PDF loading** | PyPDFLoader and pypdf 5.1.0 |
| **LLM provider** | Groq via langchain-groq 0.2.1 and groq 0.37.1, model `openai/gpt-oss-120b` |
| **Configuration** | python-dotenv 1.0.1 |
| **Testing and CI** | pytest, GitHub Actions on Python 3.11 |

Application dependencies are pinned in `requirements.txt` to a tested set. The development requirements add pytest on top.

---

## 📁 Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── tests.yml             # pytest on pushes and pull requests
├── data/
│   └── README.md                 # document sources and required filenames
├── src/
│   ├── build_vectorstore.py      # rebuild the persistent Chroma index
│   ├── config.py                 # models, paths, chunking and retrieval settings
│   ├── load_documents.py         # PDF discovery, loading and chunking
│   ├── provider_errors.py        # friendly provider errors and retry behavior
│   └── rag_chain.py              # prompts, retrieval, filtering and citations
├── tests/                        # focused pytest coverage
├── .env.example                  # Groq API key placeholder
├── app.py                        # Streamlit application entry point
├── LICENSE
├── pytest.ini
├── requirements-dev.txt
└── requirements.txt              # pinned runtime dependencies
```

The PDFs and the generated `chroma_db/` index are local and gitignored.

<!-- SCREENSHOTS: uncomment once you have images in docs/images/
## 🖼️ Screenshots

<table>
<tr>
<td width="50%" align="center">
  <img src="docs/images/cited-answer.png" alt="Cited answer"><br>
  <sub><b>Cited answers</b> with source file and page</sub>
</td>
<td width="50%" align="center">
  <img src="docs/images/multi-company.png" alt="Multi-company comparison"><br>
  <sub><b>Multi-company comparison</b> with per-filing retrieval</sub>
</td>
</tr>
<tr>
<td width="50%" align="center">
  <img src="docs/images/upload-chat.png" alt="Upload chat"><br>
  <sub><b>Upload your own PDFs</b> in an isolated store</sub>
</td>
<td width="50%" align="center">
  <img src="docs/images/sidebar.png" alt="Sidebar"><br>
  <sub><b>Sidebar</b> with indexed sources and example questions</sub>
</td>
</tr>
</table>
-->

---

## 📚 Required Documents

Place these files directly in `data/`. The PDFs are not included in the repository. See [data/README.md](data/README.md) for numbered download and conversion steps.

| Required filename | Document | Source |
| --- | --- | --- |
| `apple_10k_2024.pdf` | Apple FY2024 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm) |
| `microsoft_10k_2024.pdf` | Microsoft FY2024 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/msft-20240630.htm) |
| `google_10k_2023.pdf` | Google FY2023 Form 10-K | [SEC filing](https://www.sec.gov/Archives/edgar/data/1652044/000165204424000022/goog-20231231.htm) |
| `cbsl_executive_summary_2024.pdf` | CBSL Annual Economic Review 2024, executive summary | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |
| `cbsl_macroeconomic_developments_2024.pdf` | CBSL Annual Economic Review 2024, macroeconomic developments | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |
| `cbsl_central_bank_policies_2024.pdf` | CBSL Annual Economic Review 2024, central bank policies | [CBSL publication page](https://www.cbsl.gov.lk/en/publications/economic-and-financial-reports/annual-economic-review/annual-economic-review-2024) |

> SEC filings are published as web pages. Save or convert each one to PDF and use the exact filename above. For CBSL, download the 2024 Annual Economic Review and save the three report sections as separate PDFs with the required names.

---

<a id="quick-start"></a>
## ⚙️ Quick Start

### 1. Clone and install

```bash
git clone https://github.com/pimashi22/enterprise-doc-assistant.git
cd enterprise-doc-assistant
```

**Windows PowerShell**

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

**macOS / Linux**

```bash
python3.11 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
${EDITOR:-nano} .env
```

In `.env`, replace the placeholder with your own Groq API key. Never commit this file.

### 2. Add the documents and build the index

Put the six PDFs in `data/` (see [Required Documents](#-required-documents)), then:

```bash
python src/build_vectorstore.py
```

Re-run this command whenever you add or replace PDFs. Each build recreates the collection, so there are no duplicates.

### 3. Run the app

```bash
streamlit run app.py
```

---

## 💡 Usage

Open the local URL printed by Streamlit, then try questions like:

- 💬 *"What was Apple's total revenue and how did it compare to Microsoft's?"*
- 💬 *"What are the main risk factors mentioned in Google's 10-K?"*
- 💬 *"Summarize the CBSL's stance on monetary policy."*

Follow-up questions use the conversation history to resolve references. To chat with your own files instead, upload one or more PDFs in the sidebar. They are processed in a separate temporary index.

---

## 🧪 Testing

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests cover PDF loading and chunking, vector-store rebuild behavior, source filtering and deduplication, prompt selection, empty-index handling, and provider error and retry behavior. Embeddings are replaced with deterministic fakes, so the tests do not download the embedding model. The same suite runs on every push through GitHub Actions.

---

<a id="limitations"></a>
## ⚠️ Limitations

- A valid **Groq API key** and network access to Groq are required to generate answers.
- The app and the Chroma index are **local**. Deployment and multi-user persistence are not configured.
- There is **no authentication or access control**.
- Retrieved text from uploaded PDFs is **sent to Groq** as context. Do not upload documents you are not permitted to share with the provider.
- Sources and prompts target **English-language financial documents**. Other languages and document types have not been evaluated.
- The project is pinned to **LangChain 0.3** and uses its legacy chain APIs. It has not been migrated to LangChain 1.x.
- No retrieval-quality benchmark has been run yet.

---

## 🚀 Roadmap

- [ ] Migrate the RAG implementation to LangChain 1.x
- [ ] Add an evaluation set and repeatable measurements for retrieval quality
- [ ] Prepare and document a deployment configuration
- [ ] Add authentication and access controls
- [ ] Add screenshots and a short demo recording

---

<p align="center">
  Built by <a href="https://github.com/pimashi22"><strong>Pimashi</strong></a>
  <br><br>
  <strong>📄 Enterprise Document Intelligence Assistant</strong>
  <br>
  <em>Grounded answers. Visible sources. Honest limits.</em>
</p>

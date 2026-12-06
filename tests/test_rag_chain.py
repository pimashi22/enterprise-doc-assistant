import importlib
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

with patch("dotenv.load_dotenv"):
    rag_chain = importlib.import_module("rag_chain")


class FakeRetriever:
    def __init__(self, documents):
        self.documents = documents

    def invoke(self, query):
        return self.documents


class FakeVectorStore:
    def __init__(self):
        self.filters = []

    def similarity_search(self, query, k, filter):
        source = filter["source"]["$eq"]
        self.filters.append((source, k))
        return [
            Document(page_content="first chunk", metadata={"source": source, "page": 1}),
            Document(page_content="duplicate chunk", metadata={"source": source, "page": 1}),
            Document(page_content="second page", metadata={"source": source, "page": 2}),
        ]


def test_company_source_mapping_and_forward_slash_path():
    assert rag_chain.COMPANY_SOURCE_MAP["apple"] == "apple_10k_2024.pdf"
    assert rag_chain.COMPANY_SOURCE_MAP["microsoft"] == "microsoft_10k_2024.pdf"
    assert rag_chain.company_source_path("apple_10k_2024.pdf") == (
        "data/apple_10k_2024.pdf"
    )


def test_multi_entity_retrieval_returns_deduplicated_results_for_each_company():
    vectorstore = FakeVectorStore()

    documents = rag_chain.retrieve_multi_entity(
        vectorstore,
        "Compare Apple and Microsoft revenue",
    )

    assert {source for source, _ in vectorstore.filters} == {
        "data/apple_10k_2024.pdf",
        "data/microsoft_10k_2024.pdf",
    }
    assert len(documents) == 4
    assert {
        (document.metadata["source"], document.metadata["page"])
        for document in documents
    } == {
        ("data/apple_10k_2024.pdf", 1),
        ("data/apple_10k_2024.pdf", 2),
        ("data/microsoft_10k_2024.pdf", 1),
        ("data/microsoft_10k_2024.pdf", 2),
    }


def test_deduplicating_retriever_keeps_one_chunk_per_source_page():
    documents = [
        Document(page_content="first", metadata={"source": "data/a.pdf", "page": 1}),
        Document(page_content="duplicate", metadata={"source": "data/a.pdf", "page": 1}),
        Document(page_content="second page", metadata={"source": "data/a.pdf", "page": 2}),
    ]

    class FakeStore:
        def as_retriever(self, search_kwargs):
            return FakeRetriever(documents)

    retriever = rag_chain.get_deduplicated_retriever(
        FakeStore(),
        k=2,
        fetch_k=10,
    )

    results = retriever.invoke("question")

    assert [document.page_content for document in results] == [
        "first",
        "second page",
    ]


def test_prompt_selection_uses_strict_prompt_for_index_and_hybrid_for_uploads():
    strict_prompt = rag_chain.select_answer_prompt()
    hybrid_prompt = rag_chain.select_answer_prompt(uploaded_documents=True)

    assert strict_prompt is rag_chain.CUSTOM_PROMPT
    assert "ONLY the context" in strict_prompt.template
    assert hybrid_prompt is rag_chain.HYBRID_PROMPT
    assert "Beyond what's in the document(s):" in hybrid_prompt.template


def test_load_vectorstore_rejects_missing_or_empty_collection(
    tmp_path, monkeypatch
):
    missing_path = tmp_path / "missing"
    monkeypatch.setattr(rag_chain, "PERSIST_DIR", missing_path)
    with pytest.raises(rag_chain.EmptyVectorStoreError):
        rag_chain.load_vectorstore()

    empty_path = tmp_path / "empty"
    empty_path.mkdir()
    monkeypatch.setattr(rag_chain, "PERSIST_DIR", empty_path)
    monkeypatch.setattr(rag_chain, "HuggingFaceEmbeddings", lambda **kwargs: object())

    class EmptyStore:
        def __init__(self, **kwargs):
            pass

        def get(self, **kwargs):
            return {"ids": [], "metadatas": []}

    monkeypatch.setattr(rag_chain, "Chroma", EmptyStore)

    with pytest.raises(rag_chain.EmptyVectorStoreError):
        rag_chain.load_vectorstore()

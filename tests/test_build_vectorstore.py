import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

import build_vectorstore
from config import EXPECTED_PDF_FILENAMES


class FakeEmbeddings(Embeddings):
    """Small deterministic embedding implementation for local Chroma tests."""

    @staticmethod
    def _vector(text):
        value = sum(ord(character) for character in text)
        return [float((value + offset) % 97) / 97 for offset in range(8)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def test_building_twice_replaces_instead_of_duplicating_chunks(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(build_vectorstore, "PERSIST_DIR", tmp_path / "chroma_db")
    monkeypatch.setattr(
        build_vectorstore,
        "HuggingFaceEmbeddings",
        lambda **kwargs: FakeEmbeddings(),
    )
    documents = [
        Document(page_content="first chunk", metadata={"source": "data/a.pdf", "page": 0}),
        Document(page_content="second chunk", metadata={"source": "data/b.pdf", "page": 1}),
    ]

    first_index = build_vectorstore.build_vectorstore(documents)
    assert len(first_index.get(include=["metadatas"])["ids"]) == len(documents)

    second_index = build_vectorstore.build_vectorstore(documents)

    assert len(second_index.get(include=["metadatas"])["ids"]) == len(documents)


def test_empty_data_folder_error_lists_expected_pdf_names(monkeypatch, capsys):
    monkeypatch.setattr(build_vectorstore, "list_pdf_files", lambda: [])

    with pytest.raises(SystemExit) as exc_info:
        build_vectorstore.main()

    message = str(exc_info.value)
    assert "No PDF files found" in message
    assert "apple_10k_2024.pdf" in message
    assert "microsoft_10k_2024.pdf" in message
    assert all(filename in message for filename in EXPECTED_PDF_FILENAMES)
    assert capsys.readouterr().err == ""

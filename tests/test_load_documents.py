from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfWriter

import load_documents
from config import DEFAULT_CHUNK_SIZE


def create_pdf(path: Path):
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with path.open("wb") as pdf_file:
        writer.write(pdf_file)


def test_chunk_documents_splits_long_documents_and_preserves_metadata():
    document = Document(
        page_content=" ".join(f"word{i}" for i in range(800)),
        metadata={"source": "data/report.pdf", "page": 3},
    )

    chunks = load_documents.chunk_documents([document])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= DEFAULT_CHUNK_SIZE for chunk in chunks)
    assert all(chunk.metadata == document.metadata for chunk in chunks)


def test_empty_data_directory_returns_no_documents(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(load_documents, "DATA_DIR", data_dir)

    assert load_documents.list_pdf_files() == []
    assert load_documents.load_all_documents() == []


def test_uppercase_pdf_extension_is_loaded_and_source_is_normalized(
    tmp_path, monkeypatch
):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    create_pdf(data_dir / "annual_report.PDF")
    monkeypatch.setattr(load_documents, "DATA_DIR", data_dir)

    documents = load_documents.load_all_documents()

    assert len(documents) == 1
    assert documents[0].metadata["source"] == "data/annual_report.PDF"


def test_chunk_previews_handle_zero_or_one_chunk(capsys):
    load_documents.print_chunk_previews([])
    assert "No text chunks" in capsys.readouterr().out

    load_documents.print_chunk_previews(
        [Document(page_content="one chunk", metadata={"source": "test.pdf"})]
    )
    output = capsys.readouterr().out
    assert "one chunk" in output
    assert "Preview of chunk #1" not in output

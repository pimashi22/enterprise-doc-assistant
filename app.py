"""
Enterprise Document Intelligence Assistant — Streamlit UI
"""
import os
import re
import sys
import tempfile
import groq
import streamlit as st

os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Allow importing from src/ — this MUST happen before any "from rag_chain import ..." line
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA, ConversationalRetrievalChain
from langchain_groq import ChatGroq

from rag_chain import (
    CUSTOM_PROMPT,
    DOCUMENT_PROMPT,
    GROQ_MODEL,
    HYBRID_PROMPT,
    condense_question,
    load_vectorstore,
    retrieve_multi_entity,
)

st.set_page_config(
    page_title="Enterprise Document Assistant",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading knowledge base...")
def get_default_resources():
    """Cache the default vector store and LLM instead of a fixed retriever chain."""
    vectordb = load_vectorstore()
    llm = ChatGroq(model=GROQ_MODEL, temperature=0)
    return vectordb, llm


vectordb, llm = get_default_resources()


def invoke_with_rate_limit_handling(invoke):
    """Run an LLM call without exposing Groq rate-limit tracebacks to users."""
    try:
        return invoke()
    except groq.RateLimitError as error:
        match = re.search(
            r"try again in\s+((?:\d+m\s*)?\d+(?:\.\d+)?s)",
            str(error),
            re.IGNORECASE,
        )
        if match:
            wait_time = match.group(1).replace(" ", "")
            message = (
                "This app has hit its daily usage limit for the AI model. "
                f"Please try again in approximately {wait_time}."
            )
        else:
            message = (
                "This app has hit its daily usage limit for the AI model. "
                "Please try again later."
            )
        st.error(message)
        return None


# ---------- HEADER ----------
st.title("📊 Enterprise Document Assistant")

def build_temp_chain_from_upload(uploaded_files):
    """Process one or more uploaded PDFs into a fresh, in-memory-only vector store
    and QA chain — separate from the main 6-document knowledge base."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        # Replace the ugly temp file path with the actual uploaded filename,
        # so citations look clean (e.g. "resume.pdf" instead of "tmp743on5ru.pdf")
        for page in pages:
            page.metadata["source"] = uploaded_file.name

        chunks = splitter.split_documents(pages)
        all_chunks.extend(chunks)

    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

    # Use a fresh temp directory per upload session instead of pure in-memory —
    # avoids a known chromadb bug with repeated in-memory clients, and still
    # keeps this fully separate from the main chroma_db/ knowledge base
    temp_dir = tempfile.mkdtemp()
    temp_vectordb = Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=temp_dir,
    )

    retriever = temp_vectordb.as_retriever(search_kwargs={"k": 6})
    llm = ChatGroq(model=GROQ_MODEL, temperature=0)

    temp_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": HYBRID_PROMPT},
    )
    return temp_chain

# ---------- SIDEBAR ----------
with st.sidebar:
    st.subheader("Documents indexed")
    documents_list = [
        "Apple 10-K (FY2024)",
        "Microsoft 10-K (FY2024)",
        "Google 10-K (FY2023)",
        "CBSL Executive Summary (2024)",
        "CBSL Macroeconomic Developments (2024)",
        "CBSL Central Bank Policies (2024)",
    ]
    for doc in documents_list:
        st.markdown(f"📄 {doc}")

    st.divider()
    st.subheader("Try asking")


    example_questions = [
        "What was Apple's total revenue and how did it compare to Microsoft's?",
        "What are the main risk factors mentioned in Google's 10-K?",
        "Summarize the CBSL's stance on monetary policy.",
        "What is the capital of France?",  # intentionally out-of-scope, to demo grounding
    ]

    for question in example_questions:
        if st.button(question, use_container_width=True):
            st.session_state["pending_question"] = question

    st.divider()
    st.subheader("Or upload your own document")
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="uploaded_pdfs",
    )

    if uploaded_files:
        current_names = [f.name for f in uploaded_files]
        if st.session_state.get("uploaded_filenames") != current_names:
            with st.spinner(f"Processing {len(uploaded_files)} file(s)..."):
                st.session_state["temp_chain"] = build_temp_chain_from_upload(uploaded_files)
                st.session_state["uploaded_filenames"] = current_names
                st.session_state["messages"] = []  # fresh chat for the new documents

        st.success(f"Chatting with {len(current_names)} uploaded file(s):")
        for name in current_names:
            st.caption(f"📄 {name}")

        if st.button("Clear upload, return to default documents"):
            st.session_state.pop("temp_chain", None)
            st.session_state.pop("uploaded_filenames", None)
            st.session_state.pop("uploaded_pdfs", None)
            st.session_state["messages"] = []
            st.rerun()


if st.session_state.get("temp_chain"):
    st.caption("Ask questions about your uploaded PDFs.")
else:
    st.caption("Ask questions across Apple, Microsoft, and Google 10-K filings, plus the CBSL Annual Economic Review")


# ---------- CHAT STATE ----------
if "messages" not in st.session_state:
    st.session_state["messages"] = []  # list of {"role": ..., "content": ..., "sources": [...]}

# ---------- DISPLAY CHAT HISTORY ----------
for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.write(message["content"].replace("$", "\\$"))
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("Sources used"):
                for source in message["sources"]:
                    st.caption(f"📄 {source}")

# ---------- HANDLE INPUT (typed OR clicked from sidebar) ----------
typed_question = st.chat_input("Ask about these documents...")
question = typed_question or st.session_state.pop("pending_question", None)

if question:
    # Show the user's question immediately
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Generate the answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Build chat history as (question, answer) pairs for the chain to use as context
            chat_history_pairs = []
            messages = st.session_state["messages"]
            for i in range(0, len(messages) - 1, 2):
                if messages[i]["role"] == "user" and messages[i+1]["role"] == "assistant":
                    chat_history_pairs.append((messages[i]["content"], messages[i+1]["content"]))

            if active_chain := st.session_state.get("temp_chain"):
                # Uploaded documents continue to use their isolated temporary chain.
                result = invoke_with_rate_limit_handling(
                    lambda: active_chain.invoke({
                        "question": question,
                        "chat_history": chat_history_pairs,
                    })
                )
                if result is None:
                    st.session_state["messages"].pop()
                    st.stop()
            else:
                # Direct invocation is required because RetrievalQA and
                # ConversationalRetrievalChain cannot use per-entity retrieval.
                # Keep `question` for display, but resolve follow-up references
                # before entity detection and retrieval.
                standalone_question = invoke_with_rate_limit_handling(
                    lambda: condense_question(llm, question, chat_history_pairs)
                )
                if standalone_question is None:
                    st.session_state["messages"].pop()
                    st.stop()
                source_documents = retrieve_multi_entity(vectordb, standalone_question)
                context = "\n\n".join(
                    DOCUMENT_PROMPT.format(
                        page_content=doc.page_content,
                        source=doc.metadata.get("source", "unknown"),
                    )
                    for doc in source_documents
                )

                print("=" * 50)
                print(f"STANDALONE QUESTION: {standalone_question}")
                print(f"CONTEXT LENGTH: {len(context)} characters")
                print(f"CONTEXT PREVIEW:\n{context[:1500]}")
                print("=" * 50)

                response = invoke_with_rate_limit_handling(
                    lambda: llm.invoke(
                        CUSTOM_PROMPT.format(
                            context=context,
                            question=standalone_question,
                        )
                    )
                )
                if response is None:
                    st.session_state["messages"].pop()
                    st.stop()
                answer = response.content
                result = {
                    "answer": answer,
                    "source_documents": source_documents,
                }
            answer = result["answer"]
            sources = [
                f"{doc.metadata.get('source', 'unknown')} (page {doc.metadata.get('page', '?')})"
                for doc in result["source_documents"]
            ]

        st.write(answer.replace("$", "\\$"))
        with st.expander("Sources used"):
            for source in sources:
                st.caption(f"📄 {source}")

    st.session_state["messages"].append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })

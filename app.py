"""
Enterprise Document Intelligence Assistant — Streamlit UI
"""
import os
import sys
import tempfile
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

from rag_chain import load_vectorstore, build_conversational_chain, CUSTOM_PROMPT

st.set_page_config(
    page_title="Enterprise Document Assistant",
    page_icon="📊",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading knowledge base...")
def get_qa_chain():
    """Cached so this heavy setup (loading the vector store + LLM) only runs once,
    not on every single user interaction."""
    vectordb = load_vectorstore()
    return build_conversational_chain(vectordb)


qa_chain = get_qa_chain()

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
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)

    temp_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": CUSTOM_PROMPT},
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

            active_chain = st.session_state.get("temp_chain", qa_chain)
            result = active_chain.invoke({
                "question": question,
                "chat_history": chat_history_pairs,
            })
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
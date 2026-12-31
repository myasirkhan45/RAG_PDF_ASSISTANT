
import uuid
from pathlib import Path

import streamlit as st

from src.loader import load_documents
from src.chunker import create_chunks
from src.vectorstore import build_vector_store
from src.hybrid_search import create_hybrid_retriever
from src.rag import create_rag_chain
from src.multi_query import retrieve_multi_query
from src.reranker import reranker_documents


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="PDF RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1150px;
    }

    .hero {
        padding: 28px;
        border-radius: 16px;
        background: linear-gradient(120deg, #172554, #1e40af);
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 34px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #dbeafe;
        font-size: 16px;
    }

    .stat-card {
        padding: 18px;
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 12px;
        text-align: center;
    }

    .stat-number {
        font-size: 27px;
        font-weight: 700;
    }

    .stat-label {
        font-size: 13px;
        opacity: 0.7;
    }

    .source-card {
        padding: 12px;
        border-radius: 10px;
        border: 1px solid rgba(128,128,128,0.25);
        margin-bottom: 10px;
    }

    div.stButton > button {
        border-radius: 9px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ---------------- SESSION STATE ----------------

defaults = {
    "hybrid_retriever": None,
    "rag_chain": None,
    "uploaded_names": [],
    "total_pages": 0,
    "total_chunks": 0,
    "chat_history": []
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ---------------- HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>📚 PDF RAG Assistant</h1>
    <p>Upload your documents, ask questions, and get AI-powered answers
    with relevant document references.</p>
</div>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.title("⚙️ Document Manager")

    st.write("Upload one or multiple PDF files.")

    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    process_button = st.button(
        "🚀 Process Documents",
        use_container_width=True,
        type="primary"
    )

    st.divider()

    st.subheader("📂 Processed Documents")

    if st.session_state.uploaded_names:

        for name in st.session_state.uploaded_names:
            st.write(f"📄 {name}")

        st.success("Documents are ready!")

    else:
        st.info("No documents processed yet.")


# ---------------- PROCESS DOCUMENTS ----------------

if process_button:

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")

    else:

        try:
            session_id = uuid.uuid4().hex

            upload_dir = Path("data/uploads") / session_id
            upload_dir.mkdir(parents=True, exist_ok=True)

            file_paths = []

            for uploaded_file in uploaded_files:

                filename = Path(uploaded_file.name).name
                file_path = upload_dir / filename

                file_path.write_bytes(uploaded_file.getvalue())
                file_paths.append(str(file_path))

            with st.spinner("Reading and processing your PDFs..."):

                documents = load_documents(file_paths)

                if not documents:
                    raise ValueError("No readable pages found in PDFs.")

                chunks = create_chunks(documents)

                if not chunks:
                    raise ValueError("No text chunks generated from PDFs.")

                collection_name = f"rag_{uuid.uuid4().hex}"

                vectorstore = build_vector_store(
                    chunks,
                    collection_name=collection_name,
                    persist_directory=f"./vector_db/{collection_name}"
                )

                retriever = create_hybrid_retriever(
                    chunks,
                    vectorstore
                )

                rag_chain = create_rag_chain()

            # Save processed data
            st.session_state.hybrid_retriever = retriever
            st.session_state.rag_chain = rag_chain

            st.session_state.uploaded_names = [
                Path(path).name for path in file_paths
            ]

            st.session_state.total_pages = len(documents)
            st.session_state.total_chunks = len(chunks)
            st.session_state.chat_history = []

            st.success("Documents processed successfully!")

        except Exception as e:
            st.error(f"Processing failed: {e}")


# ---------------- DOCUMENT STATISTICS ----------------

if st.session_state.rag_chain:

    st.subheader("📊 Document Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">
                {len(st.session_state.uploaded_names)}
            </div>
            <div class="stat-label">PDF Documents</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">
                {st.session_state.total_pages}
            </div>
            <div class="stat-label">Total Pages</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">
                {st.session_state.total_chunks}
            </div>
            <div class="stat-label">Text Chunks</div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()


# ---------------- CHAT INTERFACE ----------------

if st.session_state.rag_chain:

    st.subheader("💬 Ask Your Documents")

    st.caption(
        "Ask questions about your uploaded PDFs. "
        "Answers are generated using retrieved document content."
    )

    # Display previous conversations
    for chat in st.session_state.chat_history:

        with st.chat_message("user"):
            st.write(chat["question"])

        with st.chat_message("assistant"):

            st.markdown(chat["answer"])

            with st.expander("📚 View Sources"):

                for doc in chat["sources"]:

                    page = doc.metadata.get("page")

                    if isinstance(page, int):
                        page += 1

                    st.markdown(
                        f"**Document:** {doc.metadata.get('document_name', 'Unknown')}"
                    )

                    st.markdown(f"**Page:** {page}")

                    st.caption(doc.page_content)

                    st.divider()

    # New question
    question = st.chat_input("Ask something about your PDFs...")

    if question and question.strip():

        try:
            with st.spinner("Searching documents and generating answer..."):

                retriever = st.session_state.hybrid_retriever

                docs = retrieve_multi_query(
                    retriever,
                    question
                )

                # Remove duplicate documents
                unique_docs = {}

                for doc in docs:
                    key = (
                        doc.metadata.get("source"),
                        doc.metadata.get("page"),
                        doc.page_content
                    )

                    unique_docs.setdefault(key, doc)

                docs = list(unique_docs.values())

                # Reranking
                reranked_docs = reranker_documents(
                    question,
                    docs,
                    top_n=4
                )

                # Generate answer
                response = st.session_state.rag_chain.invoke({
                    "question": question,
                    "source_documents": reranked_docs
                })

                answer = response["answer"]
                sources = response["source_documents"]

            st.session_state.chat_history.append({
                "question": question,
                "answer": answer,
                "sources": sources
            })

            st.rerun()

        except Exception as e:
            st.error(f"Unable to generate answer: {e}")

else:

    st.info(
        "👈 Upload your PDF documents from the sidebar "
        "and click Process Documents to get started."
    )


# ---------------- FOOTER ----------------

st.divider()

st.caption(
    "PDF RAG Assistant | Hybrid Search • Multi-Query • Cross-Encoder Reranking"
)

# 📚 PDF RAG Assistant

An AI-powered PDF Question Answering system that allows users to upload multiple PDF documents and ask questions using natural language.

The system uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate context-based answers with source references.

## 🚀 Features

- Upload one or multiple PDF documents.
- Extract text from uploaded PDFs.
- Split documents into smaller chunks.
- Generate embeddings and store them in ChromaDB.
- Hybrid Search using BM25 and Vector Search.
- Multi-Query Retrieval for better document coverage.
- Cross-Encoder Reranking to improve retrieval relevance.
- Generate answers using Groq LLM.
- Display source documents and page references.
- Interactive Streamlit interface.
- Support for general-purpose PDF documents.

## 🏗️ Architecture

```text
User
 │
 ▼
Streamlit Interface
 │
 ▼
PDF Upload
 │
 ▼
Document Loading
 │
 ▼
Text Chunking
 │
 ▼
Embedding Generation
 │
 ▼
ChromaDB Vector Store
 │
 ▼
Hybrid Search
(BM25 + Vector Search)
 │
 ▼
Multi-Query Retrieval
 │
 ▼
Cross-Encoder Reranking
 │
 ▼
Groq LLM
 │
 ▼
Context-Based Answer
 │
 ▼
Answer + Source References
```

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| LangChain | RAG pipeline |
| ChromaDB | Vector database |
| Sentence Transformers | Embeddings and reranking |
| BM25 | Keyword-based retrieval |
| Groq | LLM inference |
| Streamlit | User interface |
| PyPDF | PDF text extraction |
| Pytest | Testing |

## 📂 Project Structure

```text
RagProduction/
│
├── app.py
├── requirements.txt
├── README.md
├── .env
│
├── data/
│   └── uploads/
│
├── vector_db/
│
├── src/
│   ├── loader.py
│   ├── chunker.py
│   ├── embeddings.py
│   ├── vectorstore.py
│   ├── hybrid_search.py
│   ├── multi_query.py
│   ├── query_rewrite.py
│   ├── reranker.py
│   ├── rag.py
│   ├── evaluation.py
│   └── test.py
│
└── tests/
```

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RagProduction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows:**

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Get your API key from [Groq Console](https://console.groq.com/).

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 🧪 Testing

Run the automated tests:

```bash
python -m pytest -q
```

Run the retrieval evaluation:

```bash
python -m src.test
```

The evaluation module includes:

- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR)

## 🔍 Retrieval Pipeline

**1. Hybrid Search**

Combines keyword-based BM25 retrieval with semantic vector search.

**2. Multi-Query Retrieval**

Generates alternative search queries to improve document retrieval coverage.

**3. Cross-Encoder Reranking**

Reorders retrieved passages based on their relevance to the original question.

**4. Answer Generation**

Uses the retrieved context to generate answers through a Groq-hosted language model.

## ⚠️ Current Limitations

- Retrieval quality depends on document structure and content.
- Evaluation currently uses a small manually defined relevance dataset.
- Chat history is session-based and is not permanently stored.
- Local embedding and reranking models require CPU or GPU resources.

## 🔮 Future Improvements

- Better retrieval evaluation with a larger ground-truth dataset.
- Persistent conversation history.
- Improved document management.
- Production deployment with cloud infrastructure.

## 👨‍💻 Author

Developed as a practical project to explore Retrieval-Augmented Generation, semantic search, hybrid retrieval, reranking, and LLM-based question answering.
import hashlib
from pathlib import Path

from langchain_chroma import Chroma

from src.embeddings import get_embedding_model
from src.loader import load_documents
from src.chunker import create_chunks

COLLECTION_NAME = "rag_collection"
PERSIST_DIRECTORY = "./vector_db"

# def build_vector_store(chunks):
#     embeddings = get_embedding_model()
#     vectorstore = Chroma.from_documents(
#         documents = chunks,
#         embedding = embeddings,
#         collection_name=COLLECTION_NAME,
#         persist_directory=PERSIST_DIRECTORY,
#     )
#     return vectorstore
def build_vector_store(
        chunks ,
        collection_name = COLLECTION_NAME,
        persist_directory = PERSIST_DIRECTORY
):
    embeddings = get_embedding_model()

    ids = [
        chunk.metadata["doc_id"]
        for chunk in chunks
    ]

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        ids=ids,
        collection_name=collection_name,
        persist_directory=persist_directory
    )
    return vectorstore

    

def retrieve_documents(vectorstore,query):
    results =  vectorstore.similarity_search(
        query =query,
        k=4
    )
    return results

def retrieve_mmr(vectorstore, query):

    results = vectorstore.max_marginal_relevance_search(

        query=query,

        k=4,

        fetch_k=10,

        lambda_mult=0.5
    )

    return results

def load_vector_store():

    embeddings = get_embedding_model()
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function = embeddings,
        persist_directory=PERSIST_DIRECTORY,
    )
    return vectorstore


def sync_vector_store(data_dir="./data"):
    """Index PDFs in data_dir, adding changed chunks and removing stale ones."""
    data_path = Path(data_dir)
    pdf_files = sorted(data_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {data_path.resolve()}")

    chunks = []
    ids = []
    for pdf_path in pdf_files:
        documents = load_documents(str(pdf_path))
        for chunk in create_chunks(documents):
            chunk.metadata["source"] = pdf_path.name
            page = chunk.metadata.get("page", 0)
            key = f"{pdf_path.name}:{page}:{chunk.page_content}"
            ids.append(hashlib.sha256(key.encode("utf-8")).hexdigest())
            chunks.append(chunk)

    vectorstore = load_vector_store()
    existing_ids = set(vectorstore.get()["ids"])
    desired_ids = set(ids)

    stale_ids = existing_ids - desired_ids
    if stale_ids:
        vectorstore.delete(ids=list(stale_ids))

    missing = [i for i, chunk_id in enumerate(ids) if chunk_id not in existing_ids]
    if missing:
        vectorstore.add_documents(
            documents=[chunks[i] for i in missing],
            ids=[ids[i] for i in missing],
        )

    return vectorstore, len(chunks)

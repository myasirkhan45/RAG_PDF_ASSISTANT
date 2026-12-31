from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


def create_hybrid_retriever(chunks, vectorstore):

    # Keyword retriever
    bm25_retriever = BM25Retriever.from_documents(
        chunks,
        k=4
    )

    # Semantic retriever
    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    # Combine both
    hybrid_retriever = EnsembleRetriever(
        retrievers=[
            bm25_retriever,
            vector_retriever
        ],
        weights=[0.5, 0.5]
    )

    return hybrid_retriever
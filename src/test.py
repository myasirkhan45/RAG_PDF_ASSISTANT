from src.loader import load_documents
from src.chunker import create_chunks
from src.vectorstore import build_vector_store
from src.hybrid_search import create_hybrid_retriever
from src.multi_query import retrieve_multi_query
from src.reranker import reranker_documents
from src.rag import create_rag_chain
from src.evaluation import precision_at_k, recall_at_k, reciprocal_rank

pdf_path = "data/MAJU Academic Handbook.pdf"

documents = load_documents([pdf_path])
chunks = create_chunks(documents)

vectorstore = build_vector_store(chunks)

retriever = create_hybrid_retriever(chunks, vectorstore)

question = input("Enter question: ")

# Hybrid Search
hybrid_docs = retriever.invoke(question)

# Multi Query
multi_docs = retrieve_multi_query(retriever, question)
unique_docs = {}

for doc in multi_docs:
    key = (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.page_content
    )
    unique_docs.setdefault(key, doc)

multi_docs = list(unique_docs.values())

# Reranking
reranked_docs = reranker_documents(
    question,
    multi_docs,
    top_n=6
)

seen = set()
clean_docs = []

for doc in reranked_docs:
    key = (
    doc.metadata.get("source"),
    doc.metadata.get("page"),
    doc.page_content
)

    if key not in seen:
        seen.add(key)
        clean_docs.append(doc)

reranked_docs = clean_docs

relevant_ids = {
    doc.metadata["doc_id"]
    for doc in chunks
    if "Faculty of Computing" in doc.page_content
    or "Faculty of Engineering" in doc.page_content
    or "Faculty of Life Sciences" in doc.page_content
    or "Faculty of Business Administration" in doc.page_content
}

print("\nEVALUATION")
print("Precision@4:", precision_at_k(reranked_docs, relevant_ids, 4))
print("Recall@4:", recall_at_k(reranked_docs, relevant_ids, 4))
print("MRR:", reciprocal_rank(reranked_docs, relevant_ids))

rag_chain = create_rag_chain()

response = rag_chain.invoke({
    "question": question,
    "source_documents": reranked_docs
})

print("\nFINAL ANSWER:")
print(response["answer"])
print(chunks[0].metadata)

# print("\nHybrid Results:", len(hybrid_docs))
# print("Multi Query Results:", len(multi_docs))
# print("Reranked Results:", len(reranked_docs))

# for i, doc in enumerate(reranked_docs, 1):
#     print(f"\nResult {i}:")
#     print(doc.page_content[:300])

def show_results(title, docs):
    print(f"\n{'='*50}")
    print(title)
    print(f"{'='*50}")

    for i, doc in enumerate(docs, 1):
        print(f"\nResult {i}")
        print("Page:", doc.metadata.get("page"))
        print(doc.page_content[:300])


show_results("HYBRID SEARCH", hybrid_docs)
show_results("MULTI QUERY", multi_docs)
show_results("RERANKED RESULTS", reranked_docs)
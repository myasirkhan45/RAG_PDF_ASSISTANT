import sys

from src.vectorstore import sync_vector_store
from src.rag import create_rag_chain
from src.multi_query import retrieve_multi_query
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

vectorstore, indexed_chunks = sync_vector_store("./data")
print(f"Indexed {indexed_chunks} PDF chunks from ./data")


# Create retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)


question = input("Ask a question about the PDFs: ").strip()
if not question:
    raise ValueError("Please enter a question.")

docs = retrieve_multi_query(retriever, question)
if not docs:
    print("No relevant source documents were found.")
    raise SystemExit(0)

response = create_rag_chain().invoke({
    "question": question,
    "source_documents": docs,
})

print("\nANSWER:")
print(response["answer"])

print("\nSOURCE DOCUMENTS:")
for doc in response["source_documents"]:
    print("Source:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page", 0) + 1)
    print("----------------------")

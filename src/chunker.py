import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    for index, chunk in enumerate(chunks):

        source = chunk.metadata.get("source", "unknown")
        page = chunk.metadata.get("page", 0)

        unique_text = (
            f"{source}_{page}_{index}_{chunk.page_content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()[:16]

        chunk.metadata["doc_id"] = chunk_id
        chunk.metadata["chunk_index"] = index

        # Document identification
        chunk.metadata["document_name"] = (
            source.replace("\\", "/").split("/")[-1]
        )

    return chunks
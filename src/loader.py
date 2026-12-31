from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def load_documents(file_paths):

    if isinstance(file_paths, str):
        file_paths = [file_paths]

    all_documents = []

    for file_path in file_paths:
        if Path(file_path).suffix.lower() != ".pdf":
            raise ValueError(f"Only PDF files are supported: {file_path}")

        loader = PyPDFLoader(file_path)

        documents = loader.load()

        all_documents.extend(documents)

        print(
            f"Loaded {len(documents)} pages from {file_path}"
        )

    return all_documents

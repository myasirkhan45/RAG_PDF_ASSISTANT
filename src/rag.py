from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from operator import itemgetter

from langchain_core.runnables import RunnableLambda, RunnablePassthrough, RunnableParallel

import os

from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

def get_llm():
    return ChatGroq(
        model = "openai/gpt-oss-20b",
        api_key=api_key,
        temperature=0
    )

def get_prompt():
    prompt = ChatPromptTemplate.from_template("""
    You are a helpful AI assistant.

    Answer using only the provided context.
    If the answer is not present in the context,
    say that you don't know.

    Context:
    {context}

    Question:
    {question}

    Answer:
""")
    return prompt

def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )

def create_rag_chain(retriever=None):
    llm = get_llm()
    prompt = get_prompt()

    output_parser = StrOutputParser()

    if retriever is None:
        rag_chain = RunnableParallel(
            question=itemgetter("question"),
            source_documents=itemgetter("source_documents"),
            context=RunnableLambda(itemgetter("source_documents")) | format_docs,
        ).assign(answer=prompt | llm | output_parser)
    else:
        # Retrieve once so the displayed sources are exactly the documents
        # that were passed to the answer prompt.
        rag_chain = RunnableParallel(
            question=RunnablePassthrough(),
            source_documents=retriever,
        ).assign(
            context=RunnableLambda(
                lambda result: format_docs(result["source_documents"])
            )
        ).assign(answer=prompt | llm | output_parser)

    return rag_chain

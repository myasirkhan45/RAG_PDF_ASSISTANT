from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq

from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

api_key = os.getenv("GROQ_API_KEY")

def generate_queries():

    llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=api_key,
    temperature=0
    )
    prompt = ChatPromptTemplate.from_template("""
    Generate 3 different search queries
    for the given question.

    Return only 3 queries.
    Each query must be on a new line.

    Question: {question}
""")

    chain = prompt | llm | StrOutputParser()

    return chain

def retrieve_multi_query(retriever,question):
    query_chain = generate_queries()

    generated =  query_chain.invoke({
        "question":question
    })

    queries = [
        q.strip()
        for q in generated.split("\n")
        if q.strip()
    ]
    all_docs=[]

    queries.insert(0,question)

    for query in queries:
        docs = retriever.invoke(query)
        all_docs.extend(docs)

    unique_docs = {}

    for doc in all_docs:
        key = (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.page_content
        )
        unique_docs.setdefault(key, doc)

    return list(unique_docs.values())





from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

api_key = os.getenv("GROQ_API_KEY")

def rewrite_query():
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=api_key,
        temperature=0
    )
    prompt = ChatPromptTemplate.from_template("""
    Rewrite the user's question into a clear,
    standalone search query.

    Keep the original meaning.

    Question: {question}

    Rewritten Query:
""")
    chain =  prompt | llm
    return chain




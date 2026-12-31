from sentence_transformers import CrossEncoder
from functools import lru_cache


@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device="cpu"
    )

def reranker_documents(quesion,documents,top_n=4):

    model = get_reranker()
    pairs = [
        [quesion,doc.page_content]
        for doc in documents
    ]
    scores =  model.predict(pairs)

    ranked = sorted(
        zip(documents,scores),
        key=lambda x:x[1],
        reverse=True
    )
    return[
        doc for doc,score in ranked[:top_n]
    ]


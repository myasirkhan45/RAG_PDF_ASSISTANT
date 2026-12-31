def precision_at_k(retrieved_docs, relevant_ids, k):
    top_docs = retrieved_docs[:k]

    if not top_docs:
        return 0

    relevant_count = sum(
        1 for doc in top_docs
        if doc.metadata.get("doc_id") in relevant_ids
    )

    return relevant_count / len(top_docs)


def recall_at_k(retrieved_docs, relevant_ids, k):
    if not relevant_ids:
        return 0

    top_docs = retrieved_docs[:k]

    relevant_count = sum(
        1 for doc in top_docs
        if doc.metadata.get("doc_id") in relevant_ids
    )

    return relevant_count / len(relevant_ids)


def reciprocal_rank(retrieved_docs, relevant_ids):
    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc.metadata.get("doc_id") in relevant_ids:
            return 1 / rank

    return 0
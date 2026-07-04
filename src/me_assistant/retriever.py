from __future__ import annotations

from functools import lru_cache

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from me_assistant import config
from me_assistant.router import route_to_sources


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

    return Chroma(
        collection_name=config.CHROMA_COLLECTION,
        persist_directory=str(config.CHROMA_DIR),
        embedding_function=embeddings,
    )


def retrieve_documents(query: str, routes: list[str], k_per_source: int = 8):
    """
    Retrieve documents from only the routed source files.

    Instead of searching the whole vector DB and filtering afterward,
    this searches inside each allowed source file. This improves coverage
    for comparison questions such as ECU-850 vs ECU-850b.
    """
    db = get_vectorstore()
    allowed_sources = route_to_sources(routes)

    retrieved_docs = []

    for source in allowed_sources:
        docs = db.similarity_search(
            query,
            k=k_per_source,
            filter={"source": source},
        )
        retrieved_docs.extend(docs)

    unique_docs = []
    seen = set()

    for doc in retrieved_docs:
        key = (doc.metadata.get("source"), doc.page_content)
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    return unique_docs

from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from me_assistant.config import CHROMA_COLLECTION, CHROMA_DIR, DATA_DIR, EMBEDDING_MODEL


def load_documents():
    docs = []

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    for path in sorted(DATA_DIR.glob("*.md")):
        loader = TextLoader(str(path), encoding="utf-8")
        loaded_docs = loader.load()

        for doc in loaded_docs:
            doc.metadata["source"] = path.name

        docs.extend(loaded_docs)

    if not docs:
        raise ValueError("No markdown documents found in data/")

    return docs


def build_vectorstore():
    print("Loading documents...")

    docs = load_documents()
    print(f"Loaded {len(docs)} documents")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
    )

    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    print("Loading local embedding model...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print("Building Chroma vector store...")
    db = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(CHROMA_DIR),
    )
    db.reset_collection()
    db.add_documents(chunks)

    print(f"Vector DB built and saved to {CHROMA_DIR}")


if __name__ == "__main__":
    build_vectorstore()

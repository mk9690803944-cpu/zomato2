
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from data.faq_data import FAQS


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHROMA_PATH = PROJECT_ROOT / "chroma_store"

# Embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Initialize embedding model
embedding_model = SentenceTransformer(EMBEDDING_MODEL)

# Initialize persistent ChromaDB
client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)

# Create or load FAQ collection
collection = client.get_or_create_collection(
    name="zomato_support_faq",
    metadata={
        "description": "Zomato AI customer support knowledge base"
    }
)


def add_documents(documents, ids):
    """Add FAQ documents to ChromaDB."""

    embeddings = embedding_model.encode(
        documents
    ).tolist()

    collection.upsert(
        documents=documents,
        embeddings=embeddings,
        ids=ids
    )


# Automatically populate FAQ collection if empty
if collection.count() == 0:

    documents = [
        f"Question: {faq['question']}\nAnswer: {faq['answer']}"
        for faq in FAQS
    ]

    ids = [
        faq["id"]
        for faq in FAQS
    ]

    add_documents(documents, ids)


def search_documents(query, top_k=3, threshold=0.75):
    """Find relevant FAQ documents using a distance threshold."""

    if collection.count() == 0:
        return {
            "documents": [[]],
            "distances": [[]]
        }

    query_embedding = embedding_model.encode(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count())
    )

    if not results["distances"] or not results["distances"][0]:
        return {
            "documents": [[]],
            "distances": [[]]
        }

    filtered_documents = []
    filtered_distances = []

    for document, distance in zip(
        results["documents"][0],
        results["distances"][0]
    ):
        if distance <= threshold:
            filtered_documents.append(document)
            filtered_distances.append(distance)

    return {
        "documents": [filtered_documents],
        "distances": [filtered_distances]
    }

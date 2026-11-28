# Resolve filesystem paths for the cached embeddings.
from pathlib import Path

from semantic_search.query_embedding import (
    load_cached_embedding,  # Load only cached embeddings.
    validate_query,  # Validate query input.
)

# Retrieve papers from the saved FAISS similarity index.
from semantic_search.retrieval import SemanticRetriever

# Distinguish uncached queries from other retrieval failures.
class QueryNotCached(RuntimeError):
    """Query needs an embedding before offline search"""


class OfflineQueryService:
    """Perform semantic retrieval using existing cached embeddings"""

    def __init__(self, cache_dir, index_size=312, corpus_path=None):
        self.cache_dir = Path(cache_dir)

        # Use the requested corpus metadata with the selected index.
        self.retriever = SemanticRetriever(
            index_size=index_size,
            corpus_path=corpus_path,
        )

    def search(self, query, top_k=5):
        query = validate_query(query)

        # Look up the validated cached query embedding.
        cached = load_cached_embedding(query, self.cache_dir)

        # Reject uncached queries without invoking Bedrock.
        if cached is None:
            raise QueryNotCached(
                "No embedding cached for this query. No AWS request was made."
            )

        # Rank indexed papers using the cached query vector.
        return self.retriever.search(
            cached["embedding"],
            top_k=top_k,
        )

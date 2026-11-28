# Load indexed paper identifiers and metadata.
import json

# Resolve local index and metadata paths.
from pathlib import Path

# Search the persisted FAISS similarity index.
import faiss

# Prepare normalized NumPy vectors for similarity search.
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
SUPPORTED_INDEX_SIZES = (312, 368)
CORPUS_PATH = DATA / "retrieval_25k.jsonl"
DIMENSIONS = 512

class SemanticRetriever:
    def __init__(self, index_size=312, corpus_path=None):
        # Accept only the supported 312- and 368-paper indexes.
        if type(index_size) is not int or index_size not in SUPPORTED_INDEX_SIZES:
            raise ValueError("Supported index sizes: 312 or 368")

        # Resolve the index and corresponding paper-ID map.
        index_directory = DATA / f"faiss_{index_size}"
        index_path = (
            index_directory / "index.faiss"
        )  # Load the persisted vector index.
        mapping_path = (
            index_directory / "paper_ids.json"
        )  # Map index positions to paper IDs.

        # Read the saved FAISS index and paper-ID mapping.
        self.index = faiss.read_index(str(index_path))
        # Map FAISS positions to arXiv identifiers.
        self.paper_ids = json.loads(mapping_path.read_text(encoding="utf-8"))

        # Verify dimension, metric, size, and unique IDs.
        assert self.index.d == DIMENSIONS  # Require 512-dimensional vectors.
        assert (
            self.index.metric_type == faiss.METRIC_INNER_PRODUCT
        )  # Require inner-product ranking.
        assert (
            self.index.ntotal == len(self.paper_ids) == index_size
        )  # Match vector and ID counts.
        assert (
            len(set(self.paper_ids)) == index_size
        )  # Reject duplicate paper IDs.

        # Load metadata for the papers indexed by FAISS.
        wanted = set(
            self.paper_ids
        )  # Select metadata for indexed IDs.
        self.papers = {}

        # Select corpus metadata without changing the default file.
        selected_corpus = Path(corpus_path) if corpus_path is not None else CORPUS_PATH

        # Read metadata for the exact paper IDs in the index.
        with selected_corpus.open(encoding="utf-8") as file:
            for line in file:
                paper = json.loads(line)
                pid = paper["paper_id"]

                if pid in wanted:
                    assert pid not in self.papers
                    self.papers[pid] = paper

        assert (
            set(self.papers) == wanted
        )  # Require metadata for every indexed paper.

    def search(self, embedding, top_k=5, exclude_id=None):
        # Require a top-k value between one and twenty.
        if type(top_k) is not int or not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20")

        # Convert the cached embedding to a float32 NumPy vector.
        vector = np.asarray(embedding, dtype=np.float32)

        # Reject invalid vector dimensions and values.
        if vector.shape != (DIMENSIONS,):
            raise ValueError("Expected a 512-dimensional vector")

        if not np.isfinite(vector).all():
            raise ValueError("Embedding contains nonfinite values")

        # Calculate the query-vector magnitude.
        norm = float(np.linalg.norm(vector))

        # Require an approximately normalized query vector.
        if not 0.99 <= norm <= 1.01:
            raise ValueError("Embedding must be normalized")

        # Normalize and reshape the query into a contiguous FAISS row.
        vector = np.ascontiguousarray((vector / norm).reshape(1, -1))

        # Request an additional neighbor when excluding a paper ID.
        search_k = min(self.index.ntotal, top_k + (1 if exclude_id is not None else 0))

        # Retrieve the highest-scoring inner-product neighbors.
        scores, positions = self.index.search(vector, search_k)
        results = []

        for position, score in zip(positions[0], scores[0]):
            if position < 0:  # Skip invalid index positions.
                continue

            paper_id = self.paper_ids[int(position)]

            # Exclude the query paper when self-retrieval is disabled.
            if paper_id == exclude_id:
                continue

            # Join vector positions to their paper metadata.
            paper = self.papers[paper_id]

            # Return metadata, cosine score, and arXiv links.
            results.append(
                {
                    "paper_id": paper_id,
                    "title": paper["title"],
                    "abstract": paper["abstract"],
                    "category": paper["sampling_group"],
                    "score": float(score),
                    "arxiv_url": "https://arxiv.org/abs/" + paper_id,
                }
            )

            # Stop after collecting the requested number of papers.
            if len(results) == top_k:
                break

        return results

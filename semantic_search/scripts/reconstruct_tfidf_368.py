"""Post-hoc, offline reconstruction of the 368-paper TF-IDF retrieval baseline.

Does not claim to be the original experiment's construction script.
Reads the saved 368-paper ID order, recorded vectorizer metadata, and
published query rankings. Does not modify original artifacts or call AWS.
Writes a summary only if all 100 top-ten paper IDs and their similarity
scores match the recorded evaluation within the stated tolerance.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "semantic_search" / "data"
EVALUATION = ROOT / "semantic_search" / "evaluation"
METADATA = DATA / "tfidf_368" / "metadata.json"
MAPPING = DATA / "faiss_368" / "paper_ids.json"
RANKINGS = EVALUATION / "matched_368_rankings.json"
OUT = EVALUATION / "tfidf_368_reconstruction_summary.json"

metadata = json.loads(METADATA.read_text())
paper_ids = json.loads(MAPPING.read_text())
recorded = json.loads(RANKINGS.read_text())
assert len(paper_ids) == len(set(paper_ids)) == 368
assert metadata["corpus_size"] == recorded["corpus_size"] == 368
assert recorded["query_count"] == len(recorded["queries"]) == 10
expected = metadata["vectorizer_parameters"]
assert expected["lowercase"] is True
assert expected["stop_words"] == "english"
assert expected["ngram_range"] == [1, 2]
assert expected["sublinear_tf"] is True
assert expected["norm"] == "l2"
assert expected["dtype"] == "float32"

# Try two existing local corpus artifacts, without rewriting either.
candidates = [
    DATA / "application_368.jsonl",
    DATA / "retrieval_25k.jsonl",
]

best = None
wanted = set(paper_ids)
for source in candidates:
    if not source.exists():
        print("Missing candidate:", source.relative_to(ROOT))
        continue
    papers = {}
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            paper = json.loads(line)
            pid = paper.get("paper_id")
            if pid in wanted:
                if pid in papers:
                    raise ValueError(f"Duplicate selected paper ID {pid} in {source}")
                papers[pid] = paper
    if set(papers) != wanted or any(not p.get("input_text") for p in papers.values()):
        print("Candidate lacks complete input_text coverage:", source.relative_to(ROOT), len(papers))
        continue

    texts = [papers[pid]["input_text"] for pid in paper_ids]
    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2),
        norm="l2", sublinear_tf=True, dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    print("Candidate:", source.relative_to(ROOT))
    print("  TF-IDF vocabulary:", len(vectorizer.vocabulary_), "(expected", metadata["vocabulary_size"], ")")
    print("  Matrix shape:", matrix.shape, "(expected", metadata.get("matrix_shape"), ")")
    print("  Nonzero entries:", matrix.nnz, "(expected", metadata.get("matrix_nnz"), ")")
    if len(vectorizer.vocabulary_) != metadata["vocabulary_size"]:
        print("  SKIP: vocabulary size differs from saved metadata")
        continue
    if list(matrix.shape) != metadata.get("matrix_shape") or matrix.nnz != metadata.get("matrix_nnz"):
        print("  SKIP: matrix dimensions or sparsity differ")
        continue

    positions = {pid: i for i, pid in enumerate(paper_ids)}
    ids_matched = 0
    max_score_delta = 0.0
    per_query = []
    for query in recorded["queries"]:
        qid = query["query_id"]
        if qid not in positions:
            raise ValueError(f"Query ID {qid} absent from selected corpus")
        i = positions[qid]
        scores = (matrix @ matrix[i].T).toarray().ravel()
        scores[i] = -np.inf  # exclude self, as in recorded experiment
        order = np.argsort(-scores, kind="stable")[:10]
        reconstructed = [(paper_ids[j], float(scores[j])) for j in order]
        expected_results = query["tfidf_top_10"]
        matches = sum(a[0] == b["paper_id"] for a, b in zip(reconstructed, expected_results))
        ids_matched += matches
        delta = max(abs(a[1] - b["score"]) for a, b in zip(reconstructed, expected_results))
        max_score_delta = max(max_score_delta, delta)
        per_query.append({"query_id": qid, "top_10_id_matches": matches, "max_rank_score_delta": delta})
        print(f"  {qid}: {matches}/10 ranks match; max score difference {delta:.8g}")

    candidate = {
        "source": str(source.relative_to(ROOT)),
        "ids_matched": ids_matched,
        "max_score_delta": max_score_delta,
        "vocabulary_size": len(vectorizer.vocabulary_),
        "matrix_shape": list(matrix.shape),
        "matrix_nnz": matrix.nnz,
        "per_query": per_query,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    if best is None or candidate["ids_matched"] > best["ids_matched"]:
        best = candidate

if best is None:
    raise SystemExit("No candidate corpus matches the recorded vectorizer metadata. No summary written.")

print("Best candidate:", best["source"])
print("Matching top-ten ranking positions:", best["ids_matched"], "/100")
print("Maximum score difference:", best["max_score_delta"])
if best["ids_matched"] != 100 or best["max_score_delta"] > 1e-5:
    raise SystemExit("Reconstruction did not exactly reproduce published rankings/scores. No summary written.")

summary = {
    "status": "reconstructed_and_verified_against_published_rankings",
    "provenance_note": "Post-hoc reconstruction, not the original historical builder script",
    "aws_requests": 0,
    "source": best["source"],
    "source_sha256": best["source_sha256"],
    "metadata_source_corpus_sha256": metadata.get("source_corpus_sha256"),
    "source_hash_matches_metadata": best["source_sha256"] == metadata.get("source_corpus_sha256"),
    "recorded_tfidf_artifact_sha256": recorded.get("tfidf_artifact_sha256"),
    "recorded_artifact_rebuilt_byte_identically": False,
    "corpus_size": 368,
    "query_count": 10,
    "rank_positions_matched": best["ids_matched"],
    "max_score_difference": best["max_score_delta"],
    "vocabulary_size": best["vocabulary_size"],
    "matrix_shape": best["matrix_shape"],
    "matrix_nnz": best["matrix_nnz"],
    "per_query": best["per_query"],
}
OUT.write_text(json.dumps(summary, indent=2) + "\n")
print("Verified reconstruction summary:", OUT.relative_to(ROOT))

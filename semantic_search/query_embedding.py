# Create deterministic cache keys for embedding requests.
import hashlib

# Serialize query-embedding records as JSON.
import json

# Validate embedding values and unit normalization.
import math

REGION = "us-east-1"
MODEL_ID = "amazon.titan-embed-text-v2:0"
DIMENSIONS = 512
NORMALIZE = True
MAX_QUERY_CHARS = 1000  # Limit queries to 1,000 characters.


def validate_query(query):
    """Validate and clean a research query"""
    if not isinstance(query, str):
        raise ValueError("Query must be a string")

    query = query.strip()

    # Reject malformed, empty, or oversized research queries.
    if not query:
        raise ValueError("Query cannot be empty")

    if len(query) > MAX_QUERY_CHARS:
        raise ValueError("Query exceeds 1000 characters")

    if any(ord(ch) < 32 and ch not in "\n\t" for ch in query):
        raise ValueError("Query contains invalid control characters")

    return query


def cache_key(query):
    """Bind query identity to the exact embedding configuration"""
    query = validate_query(query)

    # Bind each cache key to its query and model configuration.
    configuration = {
        "query": query,
        "model_id": MODEL_ID,
        "region": REGION,
        "dimensions": DIMENSIONS,
        "normalize": NORMALIZE,
    }

    # Serialize configuration deterministically before hashing.
    canonical = json.dumps(
        configuration,
        sort_keys=True,  # Sort keys for deterministic hashes.
        ensure_ascii=False,  # Preserve Unicode query text.
    )

    # Hash the canonical UTF-8 configuration to identify the cache entry.
    return hashlib.sha256(
        canonical.encode("utf-8")
    ).hexdigest()  # Generate a 64-character SHA-256 key.


def validate_embedding_response(response):
    """Validate a Titan V2 response before saving or searching"""
    if not isinstance(response, dict):
        raise ValueError("Invalid response format")

    # Extract the Titan embedding and input token count.
    vector = response.get("embedding")
    tokens = response.get("inputTextTokenCount")

    # Require exactly 512 embedding dimensions.
    if not isinstance(vector, list) or len(vector) != DIMENSIONS:
        raise ValueError("Expected 512 embedding dimensions")

    # Reject nonnumeric or nonfinite embedding components.
    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in vector
    ):
        raise ValueError("Invalid embedding values")

    # Measure vector length before accepting the response.
    norm = math.sqrt(sum(value * value for value in vector))

    # Accept vectors with a norm within 0.01 of one.
    if not math.isfinite(norm) or abs(norm - 1.0) > 0.01:
        raise ValueError("Embedding must be normalized")

    # Verify a valid input token count.
    if type(tokens) is not int or not 0 < tokens <= 8192:
        raise ValueError("Invalid input token count")

    return {
        "embedding": vector,  # Return the validated 512-dimensional vector.
        "inputTextTokenCount": tokens,  # Return the input token count.
        "vector_norm": norm,  # Return the computed vector norm.
    }


def load_cached_embedding(query, cache_dir):
    """Return a validated cached response, or None if absent"""
    from pathlib import Path

    key = cache_key(query)  # Compute the deterministic key.

    # Derive the cache path from the deterministic key.
    cache_dir = Path(cache_dir)
    path = cache_dir / f"{key}.json"

    # Return no result when the query is not cached.
    if not path.exists():
        return None

    # Read a saved response without invoking Bedrock.
    record = json.loads(
        path.read_text(encoding="utf-8")
    )  # Parse the cached JSON response.

    # Reject mismatched cached identifiers.
    if record["cache_key"] != key:
        raise ValueError("Cache key mismatch")

    # Verify that the stored query text matches the request.
    if record["query"] != validate_query(query):
        raise ValueError("Cached query mismatch")

    # Validate cached embedding values before retrieval.
    return validate_embedding_response(record["response"])

# Protect cached embeddings against incomplete or conflicting writes.
def save_cached_embedding(query, response, cache_dir):
    """Save a validated response without overwriting existing data"""
    import os
    from pathlib import Path

    # Validate query text and Titan response before caching.
    query = validate_query(query)
    validated = validate_embedding_response(response)

    # Create the destination for cached embeddings.
    key = cache_key(query)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)  # Create the directory if necessary.

    # Use a temporary file to avoid publishing incomplete data.
    path = cache_dir / f"{key}.json"  # Use the final cache file path.
    temporary = (
        cache_dir / f".{key}.tmp"
    )  # Use a temporary path to avoid partial writes.

    # Reuse existing cache entries only when the contents match.
    if path.exists():
        existing = load_cached_embedding(query, cache_dir)

        if existing != validated:
            raise ValueError("Conflicting cached embedding")

        return path

    # Record the query, cache key, and validated response.
    record = {
        "cache_key": key,
        "query": query,
        "response": {
            "embedding": validated["embedding"],
            "inputTextTokenCount": validated["inputTextTokenCount"],
        },
    }

    # Serialize the response to JSON.
    payload = (
        json.dumps(
            record,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )

    # Create a private, exclusive temporary file to prevent collisions.
    fd = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
        0o600,
    )

    # Write and flush the complete temporary cache entry.
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            file.write(payload)
            file.flush()
            os.fsync(file.fileno())

        # Publish without replacing another writer's file.
        try:
            os.link(temporary, path)
        except FileExistsError:
            existing = load_cached_embedding(query, cache_dir)
            if existing != validated:
                raise ValueError("Conflicting concurrent cache entry")

        # Synchronize the directory after publishing the cache entry.
        dir_fd = os.open(cache_dir, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    # Remove the temporary entry after success or failure.
    finally:
        if temporary.exists():
            temporary.unlink()  # Remove the temporary file.

    return path  # Return the saved cache path.

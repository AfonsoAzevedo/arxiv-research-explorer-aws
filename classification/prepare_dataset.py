"""
Prepare reproducible arXiv classification datasets.

Dataset:
    Cornell University arXiv metadata snapshot (JSONL).

Methodology:
    - Eight selected primary arXiv categories.
    - Primary category = first category in metadata.
    - Minimum abstract length: 30 words.
    - Normalize whitespace for abstract comparison.
    - Exclude exact-duplicate groups with conflicting labels.
    - Retain the earliest submitted record for same-label duplicates.
    - Training: submitted before 2024.
    - Validation: submitted during 2024.
    - Testing: submitted during 2025 or later.
    - Sample 5,000 training papers per category.
    - Keep validation and test distributions unchanged.
"""

import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import UTC
from email.utils import parsedate_to_datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Locate the original arXiv metadata snapshot relative to the repository.
SOURCE_PATH = PROJECT_ROOT / "data" / "arxiv-metadata-oai-snapshot.json"

OUTPUT_DIR = Path(__file__).resolve().parent / "data"

# Restrict classification to eight selected primary arXiv categories.
CATEGORIES = (
    "cs.AI",
    "cs.CL",
    "cs.CR",
    "cs.CV",
    "cs.DB",
    "cs.LG",
    "cs.NI",
    "cs.RO",
)

# Fix preprocessing thresholds and the random seed for reproducibility.
MIN_ABSTRACT_WORDS = 30
TRAIN_SAMPLES_PER_CATEGORY = 5000  # 5,000 papers per category.
RANDOM_SEED = 42


# Collapse whitespace without altering the abstract's scientific terminology.
def normalize_abstract(text: str) -> str:
    """Normalize whitespace while preserving scientific terminology"""
    return " ".join(text.split())


# Hash normalized lowercase abstracts to detect exact duplicates.
def abstract_hash(text: str) -> str:
    """Create a deterministic hash for exact-duplicate detection"""
    normalized = normalize_abstract(text).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# Read the first arXiv version to determine the original submission date.
def original_submission_date(paper: dict):
    """Extract the original v1 submission timestamp in UTC"""
    versions = paper["versions"]

    if not versions or versions[0]["version"] != "v1":
        raise ValueError(f"Invalid original version for paper {paper['id']}")

    return parsedate_to_datetime(versions[0]["created"]).astimezone(UTC)


def main():
    print("DS483 Classification Dataset Preparation")
    print("----------------------------------------")
    print("Source:", SOURCE_PATH)

    # Fail early if the original metadata snapshot is missing.
    if not SOURCE_PATH.is_file():
        raise FileNotFoundError(SOURCE_PATH)

    # Group papers by abstract fingerprint and count excluded records.
    groups = defaultdict(list)  # Group identical normalized abstracts.
    short_removed = (
        Counter()
    )  # Count short abstracts excluded per category.
    scanned = 0  # Count all records scanned.

    # Read the dataset one record at a time.
    with SOURCE_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            paper = json.loads(line)
            scanned += 1

            # Use the first listed arXiv category as the classification label.
            primary = paper["categories"].split()[0]
            if primary not in CATEGORIES:
                continue

            # Normalize whitespace before enforcing the minimum abstract length.
            abstract = normalize_abstract(paper["abstract"])

            if len(abstract.split()) < MIN_ABSTRACT_WORDS:
                short_removed[primary] += 1
                continue

            # Record submission time and the exact-duplicate fingerprint.
            created = original_submission_date(paper)
            digest = abstract_hash(abstract)

            # Keep the fields required for reproducible classification splits.
            record = {
                "id": paper["id"],
                "title": normalize_abstract(paper["title"]),
                "abstract": abstract,
                "label": primary,
                "categories": paper["categories"].split(),
                "submitted": created.isoformat(),
                "abstract_sha256": digest,
            }

            # Group duplicate abstracts before splitting to prevent exact-text leakage.
            groups[digest].append(record)

    print("Total records scanned:", scanned)
    print("Unique abstract groups:", len(groups))

    # Track removed duplicates and conflicting-label groups.
    eligible = []
    conflicting_groups = 0
    conflicting_records = 0
    duplicates_removed = 0

    # Resolve duplicate groups before assigning chronological splits.
    for records in groups.values():
        labels = {r["label"] for r in records}

        # Exclude identical abstracts with conflicting primary labels.
        if len(labels) > 1:
            conflicting_groups += 1
            conflicting_records += len(records)
            continue

        # Keep the earliest paper when identical abstracts share a label.
        records.sort(key=lambda r: (r["submitted"], r["id"]))
        eligible.append(records[0])  # Keep the earliest same-label paper.
        duplicates_removed += len(records) - 1  # Count duplicate records removed.

    # Prepare separate chronological partitions for training and evaluation.
    partitions = {
        "train": defaultdict(list),
        "validation": defaultdict(list),
        "test": defaultdict(list),
    }

    # Assign eligible papers using their original submission year.
    for record in eligible:
        year = int(record["submitted"][:4])

        # Separate older training papers from newer evaluation papers.
        if year < 2024:
            split = "train"
        elif year == 2024:
            split = "validation"
        else:
            split = "test"

        partitions[split][record["label"]].append(record)

    rng = random.Random(RANDOM_SEED)  # Use a reproducible random generator.

    # Select a balanced training sample for every chosen category.
    training = []
    for category in CATEGORIES:
        candidates = partitions["train"][category]

        # Reject categories with fewer than the required training examples.
        if len(candidates) < TRAIN_SAMPLES_PER_CATEGORY:
            raise ValueError(
                f"Insufficient training papers for {category}: {len(candidates)}"
            )

        candidates = sorted(
            candidates, key=lambda r: r["id"]
        )  # Sort before sampling to make the seeded selection deterministic.
        # Sample exactly 5,000 papers using the fixed random seed.
        training.extend(rng.sample(candidates, TRAIN_SAMPLES_PER_CATEGORY))

    # Retain all eligible validation and test papers without balancing them.
    validation = [
        record
        for category in CATEGORIES
        for record in partitions["validation"][category]
    ]

    test = [
        record for category in CATEGORIES for record in partitions["test"][category]
    ]

    # Sort each split deterministically by paper ID.
    datasets = {
        "train": sorted(training, key=lambda r: r["id"]),
        "validation": sorted(validation, key=lambda r: r["id"]),
        "test": sorted(test, key=lambda r: r["id"]),
    }

    # Build abstract-hash sets to check for cross-split leakage.
    all_hashes = {
        split: {r["abstract_sha256"] for r in records}
        for split, records in datasets.items()
    }

    # Verify that no exact normalized abstract occurs in multiple splits.
    assert all_hashes["train"].isdisjoint(all_hashes["validation"])
    assert all_hashes["train"].isdisjoint(all_hashes["test"])
    assert all_hashes["validation"].isdisjoint(all_hashes["test"])

    # Record per-category counts for every dataset split.
    output_counts = {
        split: dict(sorted(Counter(r["label"] for r in records).items()))
        for split, records in datasets.items()
    }

    manifest = {
        "source": str(SOURCE_PATH),
        "total_records_scanned": scanned,
        "categories": list(CATEGORIES),
        "minimum_abstract_words": MIN_ABSTRACT_WORDS,
        "training_samples_per_category": TRAIN_SAMPLES_PER_CATEGORY,
        "random_seed": RANDOM_SEED,
        "short_abstracts_removed": sum(short_removed.values()),
        "conflicting_groups_removed": conflicting_groups,
        "conflicting_records_removed": conflicting_records,
        "same_label_duplicates_removed": duplicates_removed,
        "eligible_records": len(eligible),
        "split_policy": {
            "train": "original submission before 2024; sampled",
            "validation": "original submission during 2024; all eligible",
            "test": "original submission during 2025+; all eligible",
        },
        "split_counts": {split: len(records) for split, records in datasets.items()},
        "category_counts": output_counts,
    }

    # Create the destination directory for prepared datasets.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for split, records in datasets.items():
        destination = OUTPUT_DIR / f"{split}.jsonl"

        # Save the prepared records in JSONL format (each line contains one paper).
        with destination.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"{split}: {len(records):,} records -> {destination}")

    # Record preprocessing settings, exclusions, and split counts.
    manifest_path = OUTPUT_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nAccounting check:")
    print(
        "Eligible + exclusions:",
        len(eligible)
        + sum(short_removed.values())
        + conflicting_records
        + duplicates_removed,
    )
    print("Manifest:", manifest_path)
    print("Dataset preparation complete.")

if __name__ == "__main__":
    main()

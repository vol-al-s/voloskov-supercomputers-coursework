from pathlib import Path
from collections import Counter
import csv
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pyarrow.parquet as pq


BASE = Path("/opt/parallel-lab")
DATA = BASE / "data/raw"
OUT = BASE / "results/dataset"
PLOTS = BASE / "results/plots"

OUT.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)

files = list(DATA.rglob("*.parquet"))

if not files:
    raise FileNotFoundError("Parquet file not found")

parquet = pq.ParquetFile(files[0])

lengths = []
token_counts = []
category_counts = Counter()
total_chars = 0
total_tokens = 0
empty_texts = 0

def clean_markers(text):
    return re.sub(
        r"<(?:ENTITY|SECTION|ACT)>",
        " ",
        text,
        flags=re.IGNORECASE
    )

for batch in parquet.iter_batches(
    columns=["doc_id", "text", "category"],
    batch_size=512
):
    for row in batch.to_pylist():
        text = row["text"] or ""
        category = row["category"] or "UNKNOWN"

        if not text.strip():
            empty_texts += 1

        length = len(text)

        normalized = clean_markers(text).lower()
        tokens = re.findall(r"[a-z]+", normalized)

        lengths.append(length)
        token_counts.append(len(tokens))

        total_chars += length
        total_tokens += len(tokens)
        category_counts[category] += 1


def percentile(values, p):
    values = sorted(values)
    index = int((len(values) - 1) * p)
    return values[index]


# General statistics
summary = {
    "documents": len(lengths),
    "total_characters": total_chars,
    "total_tokens": total_tokens,
    "unique_estimated_words": "Calculated in main C++ program",
    "average_characters": round(statistics.mean(lengths), 2),
    "median_characters": statistics.median(lengths),
    "p90_characters": percentile(lengths, 0.90),
    "p95_characters": percentile(lengths, 0.95),
    "max_characters": max(lengths),
    "average_tokens": round(statistics.mean(token_counts), 2),
    "empty_documents": empty_texts
}

with open(OUT / "dataset_summary.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["metric", "value"])

    for key, value in summary.items():
        writer.writerow([key, value])


# Category statistics
with open(OUT / "category_counts.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["category", "documents", "percentage"])

    for category, count in category_counts.most_common():
        writer.writerow([
            category,
            count,
            round(count / len(lengths) * 100, 4)
        ])


# Document-level statistics
with open(OUT / "document_lengths.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["document_index", "characters", "tokens"])

    for i, (length, tokens) in enumerate(
        zip(lengths, token_counts)
    ):
        writer.writerow([i, length, tokens])


# Chart 1: category distribution
categories = category_counts.most_common()

plt.figure(figsize=(10, 6))
plt.bar(
    [x[0] for x in categories],
    [x[1] for x in categories]
)
plt.title("Distribution of Legal Documents by Category")
plt.xlabel("Category")
plt.ylabel("Number of Documents")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS / "dataset_categories.png", dpi=200)
plt.close()


# Chart 2: text length distribution
plt.figure(figsize=(10, 6))
plt.hist(lengths, bins=60)
plt.xscale("log")
plt.title("Distribution of Legal Document Lengths")
plt.xlabel("Number of Characters (log scale)")
plt.ylabel("Number of Documents")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(PLOTS / "text_length_distribution.png", dpi=200)
plt.close()


print("DATASET PROFILE")
for key, value in summary.items():
    print(f"{key}: {value}")

print("\nCATEGORY COUNTS")
for category, count in categories:
    print(f"{category}: {count}")

print("\nFILES SAVED:")
print(OUT)
print(PLOTS)

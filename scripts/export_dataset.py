from pathlib import Path
from collections import Counter
import csv

import pyarrow.parquet as pq


BASE = Path("/opt/parallel-lab")

SOURCE_DIR = BASE / "data/raw"
OUTPUT_DIR = BASE / "data/processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

parquet_files = list(SOURCE_DIR.rglob("*.parquet"))

if len(parquet_files) != 1:
    raise RuntimeError(
        f"Expected exactly one Parquet file, found {len(parquet_files)}"
    )

parquet = pq.ParquetFile(parquet_files[0])

EXPECTED_ROWS = 63568
SHARDS = 2


def clean_text(value):
    if value is None:
        return ""

    text = str(value).replace("\x00", " ")

    for char in ("\r", "\n", "\t"):
        text = text.replace(char, " ")

    return text


def normalize_category(value):
    if value is None:
        return "UNKNOWN"

    value = str(value).strip()

    if value in ("Criminal", "Civil", "Family"):
        return value

    return "UNKNOWN"


def iter_records():
    for batch in parquet.iter_batches(
        columns=["doc_id", "category", "text"],
        batch_size=512
    ):
        for row in batch.to_pylist():

            doc_id = clean_text(row["doc_id"])
            category = normalize_category(row["category"])
            text = clean_text(row["text"])

            if not text.strip():
                raise ValueError(f"Empty document: {doc_id}")

            line = f"{doc_id}\t{category}\t{text}\n"

            yield line


print("PASS 1: calculating total output size...")

total_bytes = 0
total_rows = 0

for line in iter_records():
    total_bytes += len(line.encode("utf-8"))
    total_rows += 1

if total_rows != EXPECTED_ROWS:
    raise RuntimeError(
        f"Unexpected row count: {total_rows}"
    )

target_bytes = total_bytes / SHARDS

print("Documents:", total_rows)
print("Total bytes:", total_bytes)
print("Target bytes per shard:", round(target_bytes))


names = [
    OUTPUT_DIR / "part_000.tsv",
    OUTPUT_DIR / "part_001.tsv"
]

stats = [
    {"documents": 0, "bytes": 0, "characters": 0,
     "categories": Counter()}
    for _ in range(SHARDS)
]

print("\nPASS 2: creating balanced shards...")

current_shard = 0

with open(names[0], "w", encoding="utf-8", newline="\n") as f0, \
     open(names[1], "w", encoding="utf-8", newline="\n") as f1:

    outputs = [f0, f1]

    for line in iter_records():

        if current_shard == 0:
            if stats[0]["bytes"] >= target_bytes:
                current_shard = 1

        outputs[current_shard].write(line)

        encoded_size = len(line.encode("utf-8"))

        fields = line.rstrip("\n").split("\t", 2)
        doc_id, category, text = fields

        stats[current_shard]["documents"] += 1
        stats[current_shard]["bytes"] += encoded_size
        stats[current_shard]["characters"] += len(text)
        stats[current_shard]["categories"][category] += 1


# Save manifest
manifest = OUTPUT_DIR / "shards_manifest.csv"

with open(manifest, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "shard",
        "documents",
        "bytes",
        "text_characters"
    ])

    for i, item in enumerate(stats):
        writer.writerow([
            names[i].name,
            item["documents"],
            item["bytes"],
            item["characters"]
        ])


# Print results
print("\nSHARD STATISTICS")

for i, item in enumerate(stats):
    print(f"\n{names[i].name}")
    print("Documents:", item["documents"])
    print("Bytes:", item["bytes"])
    print("Text characters:", item["characters"])
    print("Categories:", dict(item["categories"]))

print("\nTOTAL DOCUMENTS:",
      sum(x["documents"] for x in stats))

print("\nFILES CREATED:")
for name in names:
    print(name)

print(manifest)

print("\nEXPORT COMPLETED")

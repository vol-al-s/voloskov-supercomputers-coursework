from pathlib import Path
from collections import Counter
import pyarrow.parquet as pq


DATA_DIR = Path("/opt/parallel-lab/data/raw")

files = list(DATA_DIR.rglob("*.parquet"))

if not files:
    raise FileNotFoundError("Parquet-файл не найден")

path = files[0]
parquet = pq.ParquetFile(path)

print("=" * 60)
print("DATASET TEXT ANALYSIS")
print("=" * 60)

lengths = []
preview_lengths = []
categories = Counter()

empty_texts = 0
longer_than_preview = 0
equal_to_preview = 0
total_chars = 0

samples = []

for batch in parquet.iter_batches(
    columns=["text", "text_preview", "category"],
    batch_size=512
):
    for row in batch.to_pylist():
        text = row["text"] or ""
        preview = row["text_preview"] or ""

        length = len(text)
        preview_length = len(preview)

        lengths.append(length)
        preview_lengths.append(preview_length)

        total_chars += length

        if not text.strip():
            empty_texts += 1

        if length > preview_length:
            longer_than_preview += 1

        if text == preview:
            equal_to_preview += 1

        categories[row["category"] or "UNKNOWN"] += 1

        if len(samples) < 3:
            samples.append(text[:300])

lengths.sort()
preview_lengths.sort()

def percentile(values, p):
    index = int((len(values) - 1) * p)
    return values[index]


print("\nDOCUMENTS:", len(lengths))
print("EMPTY TEXTS:", empty_texts)
print("TOTAL CHARACTERS:", total_chars)

print("\nTEXT LENGTH:")
print("MIN:", min(lengths))
print("MAX:", max(lengths))
print("AVERAGE:", round(sum(lengths) / len(lengths), 2))
print("MEDIAN:", percentile(lengths, 0.50))
print("P90:", percentile(lengths, 0.90))
print("P95:", percentile(lengths, 0.95))

print("\nCOMPARISON WITH PREVIEW:")
print("LONGER THAN PREVIEW:", longer_than_preview)
print("IDENTICAL TO PREVIEW:", equal_to_preview)

print("\nCATEGORIES:")
for category, count in categories.most_common():
    print(f"{category}: {count}")

print("\nTEXT EXAMPLES:")
for i, sample in enumerate(samples, 1):
    print(f"\nExample {i}:")
    print(sample)

print("\nANALYSIS FINISHED")

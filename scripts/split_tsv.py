from pathlib import Path
from contextlib import ExitStack
import csv

BASE = Path("/opt/parallel-lab")

SOURCE = BASE / "data/processed"
OUTPUT = BASE / "data/processed4"

OUTPUT.mkdir(parents=True, exist_ok=True)

inputs = sorted(SOURCE.glob("part_*.tsv"))

if not inputs:
    raise FileNotFoundError("Input TSV files not found")

total_bytes = sum(p.stat().st_size for p in inputs)
total_target = total_bytes / 4

stats = [
    {"documents": 0, "bytes": 0, "characters": 0}
    for _ in range(4)
]

shard = 0
written_bytes = 0

print("Total input bytes:", total_bytes)
print("Target bytes per shard:", round(total_target))

with ExitStack() as stack:
    outputs = [
        stack.enter_context(
            open(OUTPUT / f"part_{i:03d}.tsv",
                 "w", encoding="utf-8", newline="\n")
        )
        for i in range(4)
    ]

    for path in inputs:
        with open(path, encoding="utf-8") as source:
            for line in source:
                while (
                    shard < 3
                    and written_bytes >= total_target * (shard + 1)
                ):
                    shard += 1

                fields = line.rstrip("\n").split("\t", 2)

                if len(fields) != 3:
                    raise ValueError(f"Invalid record in {path}")

                doc_id, category, text = fields

                outputs[shard].write(line)

                size = len(line.encode("utf-8"))

                stats[shard]["documents"] += 1
                stats[shard]["bytes"] += size
                stats[shard]["characters"] += len(text)

                written_bytes += size

manifest = OUTPUT / "shards_manifest.csv"

with open(manifest, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)

    writer.writerow([
        "file", "documents", "bytes", "characters"
    ])

    for i, item in enumerate(stats):
        writer.writerow([
            f"part_{i:03d}.tsv",
            item["documents"],
            item["bytes"],
            item["characters"]
        ])

print("\nSHARD STATISTICS")

for i, item in enumerate(stats):
    print(f"\npart_{i:03d}.tsv")
    for key, value in item.items():
        print(f"{key}: {value}")

print("\nTOTAL DOCUMENTS:",
      sum(x["documents"] for x in stats))

print("\nSPLITTING COMPLETED")

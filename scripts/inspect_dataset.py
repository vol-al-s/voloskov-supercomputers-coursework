from pathlib import Path
import pyarrow.parquet as pq

DATA_DIR = Path("/opt/parallel-lab/data/raw")

files = list(DATA_DIR.rglob("*.parquet"))

if not files:
    raise FileNotFoundError("Parquet-файл не найден")

for path in files:
    print("=" * 60)
    print("FILE:", path.name)
    print("SIZE:", path.stat().st_size, "bytes")

    parquet = pq.ParquetFile(path)

    print("ROWS:", parquet.metadata.num_rows)
    print("COLUMNS:", parquet.metadata.num_columns)
    print("ROW GROUPS:", parquet.metadata.num_row_groups)

    print("\nSCHEMA:")
    print(parquet.schema)

    print("\nSAMPLE RECORDS:")

    for batch in parquet.iter_batches(batch_size=2):
        for row in batch.to_pylist():
            for key, value in row.items():
                if isinstance(value, str) and len(value) > 250:
                    row[key] = value[:250] + "..."

            print(row)

        break


from pathlib import Path

def audit_headers():
    """Count repeated CSV header rows in every raw dataset file."""

    data_dir = Path("data/raw")

    for file in sorted(data_dir.glob("*.csv")):
        repeated_headers = 0

        with file.open("r", encoding="utf-8", errors="replace") as dataset:
            header = dataset.readline().strip()

            for line in dataset:
                if line.strip() == header:
                    repeated_headers += 1

        print(f"{file.name}")
        print(f"Repeated headers: {repeated_headers:,}")
        print("-" * 60)


audit_headers()

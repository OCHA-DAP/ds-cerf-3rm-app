"""Build the model's CERF training table from the raw OneGMS export.

Reads the raw export from the dev blob, applies the rules in
`src/datasets/cerf.py`, checks every row can be given an INFORM score, and
writes the processed table back to the dev blob.

Run by hand whenever CERF sends a new export (there is no schedule: the
export arrives by email). To use a new export, upload it to the blob and
point RAW_EXPORT_BLOB at it.

    python scripts/build_cerf_training.py            # build and upload
    python scripts/build_cerf_training.py --dry-run  # build and report only
"""

from __future__ import annotations

import argparse
import sys
from io import BytesIO
from pathlib import Path

import ocha_stratus as stratus
import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.cerf import (  # noqa: E402
    RAW_EXPORT_BLOB,
    RAW_EXPORT_SHEET,
    TRAINING_BLOB,
    build_training_table,
)
from src.datasets.inform import load_inform  # noqa: E402

load_dotenv()


def _check_inform_coverage(training: pd.DataFrame) -> None:
    """Fail if any training row has no INFORM Risk for its country and year.

    Without this, such rows would drop out of the fit silently.
    """
    inform = load_inform()
    real = inform[inform["risk_source_year"] == inform["year"]]
    covered = set(zip(real["iso3"], real["year"].astype(int)))
    keys = zip(training["iso3"], training["year"])
    gaps = training[[key not in covered for key in keys]]
    if len(gaps):
        raise ValueError(
            "No INFORM Risk for these allocations' country and year:\n"
            f"{gaps[['ApplicationCode', 'iso3', 'year']].to_string(index=False)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="do not upload")
    args = parser.parse_args()

    raw = stratus.load_blob_data(RAW_EXPORT_BLOB)
    export = pd.read_excel(BytesIO(raw), sheet_name=RAW_EXPORT_SHEET)
    training, excluded = build_training_table(export)
    _check_inform_coverage(training)

    print(f"Training rows: {len(training)}")
    print(training.groupby("year").size().to_string())
    print("\nRapid-response rows left out, by reason:")
    print(excluded.to_string())
    print("\nRows not taken as-is from the export:")
    changed = training[training["provenance"] != "export"]
    print(changed[["ApplicationCode", "provenance"]].to_string(index=False))

    if args.dry_run:
        print("\nDry run: nothing uploaded.")
        return
    stratus.upload_parquet_to_blob(training, TRAINING_BLOB)
    print(f"\nUploaded to {TRAINING_BLOB}")


if __name__ == "__main__":
    main()

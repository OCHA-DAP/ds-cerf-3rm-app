"""CERF rapid-response training data for the 3RM model.

Two files on the dev blob:

- RAW_EXPORT_BLOB: the OneGMS export the CERF secretariat sends us. Every
  application since 2006, all windows, untouched.
- TRAINING_BLOB: one row per allocation the model trains on. Built from the
  raw export by `build_training_table()`; rebuild with
  `scripts/build_cerf_training.py`.

Every rule and hand correction below was confirmed by the CERF secretariat
on 2026-12-31. See docs/decisions/0003.
"""

from __future__ import annotations

import numpy as np
import ocha_stratus as stratus
import pandas as pd
from azure.core.exceptions import ResourceNotFoundError

from src.models.cerf_inform import EMERGENCY_DUMMIES

RAW_EXPORT_BLOB = "ds-cerf-3rm-app/raw/cerf_gms_export_2026-11-24.xlsx"
RAW_EXPORT_SHEET = "application"
TRAINING_BLOB = "ds-cerf-3rm-app/processed/cerf_rr_training.parquet"

FIRST_YEAR = 2016
AA_FRAMEWORK_KEYWORD = "AA - allocation under AA framework"
# Regional and global allocations have no single country to take INFORM from.
NON_COUNTRY_CODES = {"GLB", "EAF", "SOA", "VZR", "WAF"}
FINAL_STATUSES = {"Report Available", "Completed"}
IN_PROGRESS_STATUSES = {"Under Implementation", "Under Review", "ConceptNote"}

# In progress in the export, but CERF had already put them in 3RM v1.8.
# Kept so the switch of source does not drop rows the model already had.
GRANDFATHERED_IN_PROGRESS = {
    "CERF-AGO-25-RR-1468", "CERF-BDI-25-RR-1461", "CERF-ETH-25-RR-1473",
    "CERF-LBN-24-RR-1426", "CERF-LBY-24-RR-1390", "CERF-MDG-24-RR-1403",
    "CERF-NAM-24-RR-1400", "CERF-SDN-24-RR-1405", "CERF-SOM-24-RR-1419",
    "CERF-SOM-24-RR-1429", "CERF-SYR-24-RR-1428", "CERF-UGA-25-RR-1467",
}

# Total Amount Required is wrong in the export for these four (CERF: "must be
# some kind of data error"). code -> (value in the export, value to use, from
# 3RM v1.8). Remove an entry once the export carries the right figure; the
# build fails if the export value changes, so this cannot go stale silently.
REQUIRED_CORRECTIONS = {
    "CERF-JAM-24-RR-1392": (2_700_000, 25_000_000),
    "CERF-SDN-24-RR-1405": (39_000_000, 200_000_000),
    "CERF-SYR-24-RR-1428": (20_000_000, 333_000_000),
    "CERF-VUT-24-RR-1441": (1_300_000, 10_000_000),
}

# Allocations CERF confirmed belong in the set but that the export lacks.
# Figures as given by the secretariat. The build fails if one turns up in the
# export, so the hand-entered copy cannot shadow the real record.
MANUAL_ROWS = [
    {
        "ApplicationCode": "CERF-LBN-25-RR-1437",
        "iso3": "LBN",
        "country": "Lebanon",
        "year": 2025,
        "date": pd.Timestamp("2024-12-06"),
        "status": "not in export",
        "emergency_type": "Displacement",  # CERF: "Conflict - Displacement"
        "aa_keyword": None,
        "amount_approved": 9_999_254.03,
        "amount_required": 42_570_000.0,
        "people_targeted": 250_771.0,
        "provenance": "entered by hand, figures from CERF",
    },
]

# OneGMS emergency type -> the model's group. Taken from how 3RM v1.8 grouped
# each type. "Other" is the model's base category (all dummies zero).
EMERGENCY_GROUPS = {
    "Storm": "Storm",
    "Flood": "Flood",
    "Drought": "Drought",
    "Cholera": "Cholera",
    "Ebola": "Ebola",
    "Earthquake": "OtherNatural",
    "Volcano": "OtherNatural",
    "Heat/Cold Wave": "OtherNatural",
    "Insect infestation": "OtherNatural",
    "Animal Disease": "OtherNatural",
    "Measles": "OtherHealth",
    "Unspecified Health Emergency": "OtherHealth",
    "Displacement": "DisplConfl",
    "Refugees": "DisplConfl",
    "Violence/Clashes": "DisplConfl",
    "Post-conflict Needs": "DisplConfl",
    "Human Rights": "DisplConfl",
    "Economic Disruption": "Other",
    "Unspecified Emergency": "Other",
    # Not in v1.8's type list; our reading, not CERF's.
    "Displacement/Migration": "DisplConfl",
    "COVID-19": "OtherHealth",
    "Disease Outbreak - Other disease outbreak": "OtherHealth",
}

_EXPORT_COLUMNS = {
    "ApplicationCode": "ApplicationCode",
    "CountryCode": "iso3",
    "CountryName": "country",
    "Year": "year",
    "CN_ERC_EndorsementDate": "date",
    "AllocationStatus": "status",
    "EmergencyTypeName": "emergency_type",
    "AAKeywordCandidates": "aa_keyword",
    "TotalAmountApproved": "amount_approved",
    "TotalAmountRequired": "amount_required",
    "PlannedTotalBeneficiary": "people_targeted",
}


def _exclusion_reason(rr: pd.DataFrame) -> pd.Series:
    """Why each rapid-response row is left out; "" means it is kept.

    The first matching reason wins, in the order below.
    """
    unknown = set(rr["status"]) - FINAL_STATUSES - IN_PROGRESS_STATUSES
    if unknown:
        raise ValueError(
            f"Export has allocation statuses this build does not know: {unknown}. "
            "Decide whether they are final or in progress and add them to "
            "FINAL_STATUSES or IN_PROGRESS_STATUSES."
        )
    figures = ["amount_required", "amount_approved", "people_targeted"]
    in_progress = rr["status"].isin(IN_PROGRESS_STATUSES) & ~rr[
        "ApplicationCode"
    ].isin(GRANDFATHERED_IN_PROGRESS)
    conditions = [
        rr["aa_keyword"].eq(AA_FRAMEWORK_KEYWORD),
        rr["iso3"].isin(NON_COUNTRY_CODES),
        ~(rr[figures].fillna(0) > 0).all(axis=1),
        in_progress,
    ]
    labels = [
        "AA framework allocation",
        "regional or global allocation",
        "no required, approved or targeted figure",
        "in progress",
    ]
    return pd.Series(np.select(conditions, labels, default=""), index=rr.index)


def _apply_required_corrections(rr: pd.DataFrame) -> pd.DataFrame:
    rr = rr.copy()
    rr["provenance"] = "export"
    for code, (in_export, corrected) in REQUIRED_CORRECTIONS.items():
        row = rr["ApplicationCode"] == code
        if row.sum() != 1:
            raise ValueError(f"{code}: expected 1 row in the export, found {row.sum()}.")
        found = float(rr.loc[row, "amount_required"].iloc[0])
        if found != in_export:
            raise ValueError(
                f"{code}: Total Amount Required in the export is {found:,.0f}, "
                f"not the known-wrong {in_export:,.0f} this correction replaces. "
                "The export has probably been fixed: check the new figure and "
                "remove the entry from REQUIRED_CORRECTIONS."
            )
        rr.loc[row, "amount_required"] = float(corrected)
        rr.loc[row, "provenance"] = "export, required amount corrected"
    return rr


def build_training_table(export: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Turn the raw OneGMS application export into the model's training rows.

    Returns the training table and a count of excluded rapid-response rows by
    reason, so a rebuild shows what was left out and why.
    """
    missing = set(_EXPORT_COLUMNS) - set(export.columns)
    if missing:
        raise KeyError(f"Export is missing expected columns: {sorted(missing)}")

    rr = export[(export["WindowName"] == "RR") & (export["Year"] >= FIRST_YEAR)]
    rr = rr[list(_EXPORT_COLUMNS)].rename(columns=_EXPORT_COLUMNS)
    rr["ApplicationCode"] = rr["ApplicationCode"].str.strip()
    if rr["ApplicationCode"].duplicated().any():
        dupes = rr.loc[rr["ApplicationCode"].duplicated(), "ApplicationCode"].tolist()
        raise ValueError(f"Duplicate application codes in the export: {dupes}")
    already_there = {r["ApplicationCode"] for r in MANUAL_ROWS} & set(rr["ApplicationCode"])
    if already_there:
        raise ValueError(
            f"{sorted(already_there)} is now in the export. Remove it from "
            "MANUAL_ROWS so the export's record is used."
        )

    rr = _apply_required_corrections(rr)
    reason = _exclusion_reason(rr)
    kept = rr[reason == ""].copy()
    kept["date"] = pd.to_datetime(kept["date"])
    df = pd.concat([kept, pd.DataFrame(MANUAL_ROWS)], ignore_index=True)

    no_date = df.loc[df["date"].isna(), "ApplicationCode"].tolist()
    if no_date:
        raise ValueError(f"No ERC endorsement date for: {no_date}")
    unmapped = df[~df["emergency_type"].isin(EMERGENCY_GROUPS)]
    if len(unmapped):
        raise ValueError(
            "Emergency types with no model group (add them to EMERGENCY_GROUPS): "
            f"{unmapped[['ApplicationCode', 'emergency_type']].values.tolist()}"
        )

    df["year"] = df["year"].astype(int)
    df["emergency_group"] = df["emergency_type"].map(EMERGENCY_GROUPS)
    for dummy in EMERGENCY_DUMMIES:
        df[dummy] = (df["emergency_group"] == dummy).astype(int)
    df["LogApproved"] = np.log(df["amount_approved"])
    df["LogRequired"] = np.log(df["amount_required"])
    df["LogTargeted"] = np.log(df["people_targeted"])

    excluded = reason[reason != ""].value_counts()
    return df.sort_values(["date", "ApplicationCode"], ignore_index=True), excluded


def load_cerf_training() -> pd.DataFrame:
    """Read the processed training table and add the monthly join key."""
    try:
        df = stratus.load_parquet_from_blob(TRAINING_BLOB)
    except ResourceNotFoundError as exc:
        raise FileNotFoundError(
            f"No training table at {TRAINING_BLOB}. Build it from the raw CERF "
            "export with scripts/build_cerf_training.py."
        ) from exc
    df["year"] = df["year"].astype(int)
    df["year_month"] = pd.to_datetime(df["date"]).dt.to_period("M")
    return df

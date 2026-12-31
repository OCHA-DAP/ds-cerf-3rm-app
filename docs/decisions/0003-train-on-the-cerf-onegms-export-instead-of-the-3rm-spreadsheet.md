---
status: accepted
date: 2026-12-31
decision-makers: [Zack Arno]
consulted: [CERF secretariat (Nico, Samson)]
informed: []
---

# Train on the CERF OneGMS export instead of the frozen 3RM spreadsheet

## Context and Problem Statement

The model trained on `CERF 3RM - RR Regression Model - version 1.8.xlsx`, a
spreadsheet the CERF secretariat built by hand. It stops at August 2025 and
nobody could say how its 422 rows were chosen. We wanted training data that
can be refreshed. The blocker was one input, Total Amount Required (the
funding requirement of the whole response): it is in no public CERF API
endpoint and not in our database mirror. On 2026-11-24 the secretariat sent a
OneGMS export that carries it.

## Considered Options

* **A — Train on a processed table built from the OneGMS export by a
  committed script.** Raw export and processed table both on the dev blob.
* **B — Keep the frozen v1.8 spreadsheet.**
* **C — Read the raw export at app startup and apply the rules there.**
* **D — Build the training set from the public CERF API or our DB mirror.**
* **E — Reconstruct the requirement from FTS/HPC plan and cluster figures.**

## Decision Outcome

Chosen: **A**. `src/datasets/cerf.py` holds the rules,
`scripts/build_cerf_training.py` builds
`ds-cerf-3rm-app/processed/cerf_rr_training.parquet` from
`ds-cerf-3rm-app/raw/cerf_gms_export_2026-11-24.xlsx`, and the app reads the
processed table.

Why the others were rejected:

* B — goes stale, and its row selection was undocumented.
* C — puts filtering, hand corrections and a 2 MB Excel parse in the app's
  startup path, and anything else that wants the training set (the analysis
  book) would have to copy the rules.
* D — Total Amount Required is not exposed. All 83 API paths and the mirror
  were checked. The "requested" fields are the CERF ask, a different number.
* E — a different quantity from the one the model was trained on. An April
  2026 test matched 1 of 12 allocations.

### The rules (confirmed by the secretariat, 2026-12-31)

A rapid-response allocation from 2016 onward is a training row unless it:

* is tagged "AA - allocation under AA framework". Allocations tagged "AA -
  ad-hoc AA or early action" **stay in**; v1.8 had 55 of them;
* is regional or global, so has no country to take an INFORM score from;
* lacks a required, approved or people-targeted figure;
* is still in progress (under review, under implementation, concept note).

The allocation date is the ERC endorsement date. It selects the INFORM
Severity month.

The first three rules reproduce v1.8: every one of its rows passes them. The
in-progress rule is new, see the judgement calls below.

### Hand corrections, to be removed when the export is fixed

* Total Amount Required for `CERF-JAM-24-RR-1392`, `CERF-SDN-24-RR-1405`,
  `CERF-SYR-24-RR-1428` and `CERF-VUT-24-RR-1441` uses the v1.8 figure. The
  secretariat called the export's values a data error.
* `CERF-LBN-25-RR-1437` is absent from the export and is entered by hand with
  the secretariat's figures.

The build fails if the export changes under either correction, so they cannot
go stale silently.

### Our judgement calls, not the secretariat's

* Twelve allocations that are in progress in the export but were already in
  v1.8 are kept, so the switch of source drops nothing the model had.
* Three emergency types v1.8 never saw are grouped by us: "Displacement/
  Migration" with displacement and conflict; "COVID-19" and "Disease
  Outbreak - Other disease outbreak" with other health.
* `24-RR-BGD-63521` and `CERF-JAM-25-RR-1494` have a requirement equal to the
  approved amount, the same pattern as the four errors. They are used as
  exported until the secretariat checks them.

### Consequences

* Good, because the training set grows from 422 to 442 allocations and every
  selection rule is in code.
* Good, because the model is stable: coefficients barely move and test
  estimates shift by between -4% and +6%.
* Bad, because refreshing still depends on someone at CERF emailing an
  export. There is no schedule. A new export means uploading it, repointing
  `RAW_EXPORT_BLOB` and rerunning the script.
* Bad, because no 2026 allocation is in the set yet: all are in progress.

## More Information

* We asked the secretariat to add Total Amount Required to the public
  application feed (`cerfgms-webapi.unocha.org`). If that happens, option D
  becomes viable and the emailed export can go.
* `REQUIRED_CORRECTIONS`, `MANUAL_ROWS` and `GRANDFATHERED_IN_PROGRESS` in
  `src/datasets/cerf.py` are the three lists to revisit on each new export.
* Analysis book, 3RM part: <https://cerf-allocation-patterns.netlify.app>

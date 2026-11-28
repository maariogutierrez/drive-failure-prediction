# Model card: 30-day drive-failure alert (`logreg_b-C0.01`)

Format after Mitchell et al. (2019), *Model Cards for Model Reporting*. Details:
[`model_selection.md`](model_selection.md) (Task 3), [`test_evaluation.md`](test_evaluation.md)
(Task 4), [`explainability.md`](explainability.md).

| | |
|---|---|
| **What it does** | Every day, for every drive, estimates the chance it fails in the next 30 days. The first day the risk score reaches **0.18**, the drive is flagged for planned replacement. |
| **Model** | L2 logistic regression (C = 0.01) on 56 "Model B" features: SMART 5, 9, 187, 188, 197, 198 (levels, 1/7/30-day changes, 7-day maximum, days since first error, missing flags), age, capacity, drive model and maker, and each model's failure rate on the training months. Prior correction + isotonic calibration. Frozen in `models/selection.json`. |
| **Intended use** | Decision support for the **storage operations manager**. The model *recommends*; the manager approves or rejects each flag on the daily dashboard. Not for automatic replacement, warranty claims, or judging drive makers. |
| **Data** | Backblaze Drive Stats, pinned Iceberg snapshot `4666226617427032226` (2026-11-03). Trained on 2024-01 to 2024-08 (all 94,671 positive drive-days + 2% of negatives), threshold and calibration on 2024-10 to 2024-11, tested once on 2025. |

## Performance (test 2025, 4,306 failures; 95% bootstrap CIs by drive)

| | cost | saving vs run to failure | recall | precision |
|---|---:|---:|---:|---:|
| Run to failure | $7,750,800 | – | 0% | – |
| SMART rule (any critical counter > 0) | $11,627,100 | −50.0% | 17.8% | 2.3% |
| **This model** | **$5,772,000** [$5.58M, $5.96M] | **25.5%** [24.3%, 26.8%] | 20.1% | 26.4% |

38.2% of 2025 failures were prevented (caught in time or replaced early). About 9 drives
are flagged per day. Savings hold in every quarter (23-29%).

## What drives a flag

The drive's own error counters, mainly: any critical SMART counter above 0, **pending
sectors (197)**, **reallocated sectors (5)** and **reported uncorrectable errors (187)**.
Age, capacity and drive model matter little for the decision. Every flag comes with an
exact breakdown and the one change that would have avoided it (see the card format in
`explainability.md`).

## Known blind spots

- **Toshiba, WDC and HGST drives** do not report SMART 187/188. The model caught 7-13% of
  their 2025 failures (Seagate: 35%); 77% of missed failures are such drives.
- **Offline uncorrectable sectors (198)** and **command timeouts (188)** have
  counter-intuitive, unstable effects: a drive's first 198 sector *lowers* its score (D38).
- **New drive models** never seen in training get the fleet-average failure rate.
- The model sees only daily SMART snapshots: no temperature, vibration, firmware,
  workload or events outside SMART.

## When to override

- **Check** an unflagged drive that shows new offline uncorrectable sectors (198), or a
  Toshiba/WDC/HGST drive with rising reallocated (5) or pending (197) sectors.
- **Question** a flag that rests mainly on command timeouts (188), drive model or age,
  especially when it is within 0.4 log-odds of the alert line (half of all flags).
- **Rely on the SMART lines only** for drive models marked "not seen in training".

## Retraining trigger

Proposed triggers (our suggestion, to be agreed with the owner; not measured values).
Retrain (new train/val/test windows, same selection rule D16) when any of these holds:

- monthly cost saving vs run to failure below **15%** for two consecutive months;
- monthly recall below **15%**, or Seagate vs other makers recall gap wider than today's;
- more than **10%** of drive-days from drive models unseen in training;
- a new Backblaze schema or snapshot changes the SMART columns used (D19, `dfp check-source`).

Before retraining, fix the "never above 0" encoding (D38).

## Owner and versions

- **Owner:** UPM Data Processes, Group 12 (data science), on behalf of storage operations.
- **Code:** this repository, MIT licence; model selected at commit `0a2f6c3`, evaluated at
  `0df3938`; explanations from the lineage files listed in `explainability.md`.
- **Data licence:** Backblaze Drive Stats; cite Backblaze, do not sell the data.

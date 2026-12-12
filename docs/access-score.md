# Access Score — Logic & Framework

## What it measures
The **Access Score** is a single integer **0–100** per (Filename, Brand) row that
quantifies **how easy it is for a patient to access the drug** under that Prior
Authorization (PA) policy. **Higher = more accessible** (fewer hurdles); lower =
more restrictive. It is computed deterministically from the 12 extracted
parameters — no LLM call, fully reproducible.

## Framework
The score is an **additive credit model**. Each scored field contributes points
according to how *permissive* its value is. Points are summed and clamped to
`[0, 100]`. The score is reported **raw (0–100)** — not bucketed — matching the
reference submission format.

```
raw = Σ (credit per field)        # see weights below
Access Score = max(0, min(100, raw))   # raw integer, 0–100
```

### Field weights (max credit when policy is least restrictive)

| Parameter | Logic | Credit |
|---|---|---|
| **Number of Steps through Brands** | graduated by step count | 0→36, 1→18, 2→9, 3→5, 4→2, 5→1 |
| **Number of Steps through Generic** | graduated by step count | 0→18, 1→11, 2→5, 3→3, 4→1 |
| **Reauthorization Required** | credit if not required | not "Yes" → 12 |
| **Step through Phototherapy** | credit if not required | not "Yes" → 9 |
| **Initial Authorization Duration** | longer = more access | ≥12mo → 7, ≥6mo → 3 |
| **Reauthorization Duration** | longer = more access (only if reauth required) | ≥12mo → 7, ≥6mo → 3 |
| **Age** | younger / no restriction = more access | none/0 → 4, ≤4 → 3, ≤6 → 2, ≤12 → 1 |
| **TB Test required** | credit if not required | not "Yes" → 3 |
| **Specialist Types** | fewer constraints = more access | none → 3, OR-list → 2, single → 1, AND → 0 |
| **Quantity Limits** | credit if none | "No" → 1 |

### Design rationale
- **Step therapy dominates the weighting (54 of ~100 possible points).** Step-through
  requirements are the single largest real-world barrier to access, so brand steps
  (max 36) and generic steps (max 18) carry the most weight, graduated so each
  *additional* required step costs progressively fewer points (diminishing marginal
  restriction).
- **Reauthorization (12) and phototherapy (9)** are the next biggest hurdles — a
  forced reauth cycle or a mandatory phototherapy trial materially delays access.
- **Duration credits** reward longer approval windows (12 months > 6 months > short),
  since longer authorizations mean fewer renewal interruptions.
- **Age, TB, specialist, quantity** are smaller modifiers — real but secondary
  friction.

### Normalization / edge handling
- `FDA labelled age` resolves to the brand's FDA-approved PsO minimum age before scoring
  (so it is scored on the same scale as numeric thresholds).
- Reauthorization Duration is only scored when `Reauthorization Required = Yes`
  (otherwise it is N/A and contributes 0).
- `Unspecified` durations receive the dataset's modal duration credit rather than 0,
  to avoid penalizing policies that simply omit an explicit number.
- Final value is clamped to `[0, 100]` and emitted as a **raw integer**.

## Reproducibility
`Access Score` is produced by `compute_access_score()` in `src/pipeline.py`.
It is a pure function of the 12 extracted parameters — given the same extraction,
the score is identical on every run.

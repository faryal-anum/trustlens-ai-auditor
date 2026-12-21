# Model Card Template

TrustLens generates this structure automatically with
`markdown_model_card(report)` and through the CLI as `model-card.md`. The
template below documents every section for teams writing cards by hand or
extending the generator.

```markdown
# Model Card: <model name>

**Trust score:** <0 to 100> / 100 (grade <A to F>)
**Release verdict:** <RELEASE | RELEASE WITH WARNINGS | DO NOT RELEASE>
**Audit rows:** <n>
**Accuracy:** <value>

Dataset note: <where the audit data came from, and whether it is synthetic>

## Component scores

| Dimension | Score |
|---|---|
| fairness | |
| calibration | |
| robustness | |
| drift | |
| explainability | |
| leakage | |

## Release gates

| Gate | Status | Detail |
|---|---|---|
| fairness | PASS / WARN / FAIL | equal opportunity gap, disparate impact |
| calibration | | expected calibration error |
| robustness | | stability score |
| drift | | max population stability index |
| explainability | | explanation stability |
| leakage | | overlap, target correlation, temporal check |

## Fairness

- Demographic parity difference:
- Equal opportunity difference:
- Equalized odds difference:
- Disparate impact ratio:
- Group sample sizes and small group warnings:

## Calibration

- Expected calibration error:
- Brier score:
- Confidence accuracy gap:
- Abstention behaviour at operating thresholds:

## Drift

- Reference window:
- Max PSI and alert level:
- Features with warning or failure alerts:

## Blocking issues

- Every fail gate, the owner, and the remediation plan.

## Limitations

- What this audit does not cover, which groups or conditions were not
  measured, and when the audit must be rerun.
```

## Guidance

- State plainly when audit data is synthetic or sampled.
- Record group definitions and sample sizes next to fairness numbers.
- Name an owner and a date for every warning accepted at release.
- Rerun the audit after model, data or threshold changes, and keep the
  generated `report.json` with the release record.

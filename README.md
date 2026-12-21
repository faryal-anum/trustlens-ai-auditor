# TrustLens AI Auditor

### Audit an ML or LLM classifier for trustworthiness before it ships.

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB)
![Dependencies](https://img.shields.io/badge/Dependencies-none-34D399)
![Tests](https://img.shields.io/badge/Tests-65%20passing-8B7CF0)
![License](https://img.shields.io/badge/License-MIT-FBBF24)

TrustLens is a dependency free Python toolkit that runs a pre deployment
flight check on a classifier: fairness across groups, probability
calibration, robustness under perturbation, distribution drift,
explainability stability, and data leakage. It blends the evidence into a
transparent 0 to 100 trust score and, more importantly, into pass, warn and
fail release gates, so one blocking failure can never hide inside a good
average.

![TrustLens audit dashboard](assets/dashboard.svg)

*Sample dashboard from the synthetic demo in `examples/demo.py`.*

## Why TrustLens

Models rarely fail in production because accuracy was low on a test set.
They fail because one group was served worse, probabilities were
overconfident, inputs drifted, explanations flipped under noise, or the
training data leaked. TrustLens checks each failure mode with established
metrics, states its thresholds openly, and produces reports a reviewer can
actually read: JSON for pipelines, a Markdown model card for documentation,
and a self contained HTML dashboard for humans.

## Feature matrix

| Dimension | Checks | Headline metrics |
|---|---|---|
| Fairness | Group outcomes with small group warnings | Demographic parity, equal opportunity, equalized odds, disparate impact |
| Calibration | Probability honesty | Expected calibration error, Brier score, reliability bins, selective prediction curve |
| Robustness | Stability under change | Noise, feature dropout and paraphrase consistency, worst group accuracy |
| Drift | Reference vs current window | Population stability index, KL divergence, standardised mean shift |
| Explainability | Explanation quality | Permutation importance, local ablation, explanation stability |
| Leakage | Data hygiene | Train test overlap, near duplicates, target leakage scan, temporal leakage |
| Release gate | Decision | Composite trust score, grade, blocking issues, verdict |

## Architecture

```mermaid
flowchart LR
    A[Predictions CSV or Python API] --> B[Fairness]
    A --> C[Calibration]
    A --> D[Robustness]
    A --> E[Drift]
    A --> F[Explainability]
    A --> G[Leakage]
    B --> H[Trust score and release gates]
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H
    H --> I[JSON report]
    H --> J[Markdown model card]
    H --> K[HTML dashboard]
    H --> L[CLI exit code for pipelines]
```

## Quickstart

No dependencies. Python 3.11 or newer.

```bash
git clone https://github.com/faryal-anum/trustlens-ai-auditor.git
cd trustlens-ai-auditor
python examples/demo.py
```

Audit your own predictions CSV with columns `y_true`, `y_pred`, `y_score`
and a `group` column:

```bash
python examples/generate_sample_csv.py
PYTHONPATH=src python -m trustlens.cli examples/predictions.csv \
  --reference examples/reference.csv \
  --model-name "Loan approval classifier" \
  --out-dir trustlens-report
```

The CLI writes `report.json`, `model-card.md` and `dashboard.html`, prints
every gate, and exits with code 1 when the verdict is DO NOT RELEASE, so it
can gate a deployment pipeline directly.

## Python API

```python
from trustlens import build_audit_report, markdown_model_card

report = build_audit_report(
    y_true, y_pred, y_score,
    groups=groups,
    reference_scores=reference_scores,
    model_name="Loan approval classifier",
)

print(report["trust"]["score"], report["trust"]["verdict"])
print(markdown_model_card(report))
```

Individual metric families are importable too, for example
`fairness_report`, `expected_calibration_error`,
`population_stability_index`, `permutation_importance` and
`target_leakage_scan`.

## Trust score grading

| Score | Grade | Reading |
|---|---|---|
| 90 to 100 | A | Release ready evidence across audited dimensions |
| 80 to 89 | B | Strong, review warnings before release |
| 70 to 79 | C | Material weaknesses, fix or explicitly accept risk |
| 60 to 69 | D | Weak trust evidence, do not release without remediation |
| Below 60 | F | Not release ready |

Component weights: fairness 22%, calibration 18%, robustness 18%, leakage
16%, drift 14%, explainability 12%. Gates override the score: any fail gate
produces a DO NOT RELEASE verdict regardless of the average.

## Sample output

From `python examples/demo.py`, a synthetic loan approval style audit with
1,200 generated rows and a small planted threshold difference between
groups:

```text
TrustLens AI Auditor demo (synthetic data)
Rows audited: 1200  Accuracy: 0.804
Trust score: 91.8 / 100 (grade A)
Verdict: RELEASE
Component scores:
  fairness         96.5
  calibration      85.3
  robustness       87.2
  drift            85.7
  explainability   96.3
  leakage          100.0
Release gates:
  [PASS] fairness: equal opportunity gap 0.014, disparate impact 0.989
  [PASS] calibration: expected calibration error 0.024
  [PASS] robustness: stability score 0.872
  [PASS] drift: max population stability index 0.065
  [PASS] explainability: explanation stability 0.963
  [PASS] leakage: no leakage signals detected
```

## Modules

| Module | Responsibility |
|---|---|
| `src/trustlens/fairness.py` | Group metrics and fairness gaps |
| `src/trustlens/calibration.py` | ECE, Brier score, reliability bins, abstention curve |
| `src/trustlens/robustness.py` | Perturbation consistency, worst group accuracy |
| `src/trustlens/drift.py` | PSI, KL divergence, mean shift, alerts |
| `src/trustlens/explainability.py` | Permutation importance, ablation, stability |
| `src/trustlens/leakage.py` | Overlap, near duplicates, target and temporal leakage |
| `src/trustlens/risk.py` | Composite trust score and release gates |
| `src/trustlens/report.py` | Audit orchestration, JSON, model card, HTML dashboard |
| `src/trustlens/cli.py` | Pipeline ready command line interface |

## Design principles

- **Gates over averages.** A single blocking failure stops release.
- **Transparent thresholds.** Every formula and cutoff is documented in
  `docs/design.md`; nothing is a black box.
- **Honest uncertainty.** Small groups, missing sections and unaudited
  dimensions produce warnings, never silent passes.
- **Zero dependencies.** Standard library only, so the auditor itself is
  easy to audit.
- **Evidence, not guarantees.** A passing audit supports a release review;
  it does not certify a model as safe or fair in every context.

## Testing

```bash
python -m unittest discover -s tests
```

65 unit tests cover every module, including edge cases such as empty
inputs, a single group, perfect calibration, drifted distributions,
planted leakage and CLI exit codes.

## Roadmap

- Multiclass and multilabel fairness and calibration
- Intersectional group analysis with confidence intervals
- Counterfactual fairness checks
- Drift monitoring over time windows with alert history
- Additional report themes and PDF export

## License

MIT. See [LICENSE](LICENSE).

Built by [Faryal Anum](https://github.com/faryal-anum), Software Engineer and
Graphic Designer, as part of a portfolio of trustworthy AI, NLP, mobile and
design work.

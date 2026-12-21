# TrustLens AI Auditor: Design

## Purpose

TrustLens audits a binary ML or LLM classifier before deployment across six
dimensions: fairness, calibration, robustness, drift, explainability and
leakage. It is deliberately dependency free so the auditor itself is easy to
inspect, run in restricted environments, and embed in pipelines.

## Architecture

Each dimension is an independent module under `src/trustlens/` returning
plain dictionaries. `report.build_audit_report` orchestrates the standard
sections, `risk.trust_score` converts evidence into component scores,
release gates and a verdict, and renderers produce JSON, a Markdown model
card and a self contained HTML dashboard. The CLI wraps the same pipeline
for CSV inputs and returns a pipeline friendly exit code.

```mermaid
flowchart TD
    Inputs[Predictions, groups, reference window, model functions] --> Modules[Six audit modules]
    Modules --> Risk[Trust score and gates]
    Risk --> Reports[JSON, model card, HTML]
    Risk --> Exit[CLI exit code]
```

## Metric definitions

### Fairness

- Selection rate: fraction of a group predicted positive.
- Demographic parity difference: max selection rate minus min selection
  rate across groups.
- True positive rate (TPR): TP / (TP + FN) within a group. Equal
  opportunity difference is the largest TPR gap.
- Equalized odds difference: the worse of the TPR gap and the false
  positive rate gap.
- Disparate impact ratio: lowest selection rate divided by the highest.
  Values below 0.80 breach the traditional four fifths guideline.
- Groups with fewer than 30 rows, or with no positive or negative examples,
  produce explicit warnings.

### Calibration

- Reliability bins: equal width probability bins with mean confidence and
  observed positive rate.
- Expected calibration error: sum over bins of
  (bin count / total) x |mean confidence - observed rate|.
- Brier score: mean squared error between score and outcome.
- Confidence accuracy gap: mean max(score, 1 - score) minus accuracy.
  Positive values indicate overconfidence.
- Selective prediction curve: coverage and accuracy when the model abstains
  below a confidence threshold.

### Robustness

- Perturbation consistency: fraction of perturbed inputs whose prediction
  matches the original. Perturbations include Gaussian numeric noise,
  feature dropout and paraphrase style text variants (casing, punctuation,
  spacing, simple synonyms).
- Worst group accuracy: minimum per group accuracy.
- Stability score: 0.6 x consistency + 0.4 x worst group accuracy.

### Drift

- Population stability index: sum over bins of
  (actual % - expected %) x ln(actual % / expected %), comparing a current
  window against a reference window. Below 0.10 is treated as stable, 0.10
  to 0.25 as warning, 0.25 and above as failure, following common industry
  practice.
- KL divergence between binned distributions, and mean shift expressed in
  reference standard deviations.

### Explainability

- Permutation importance: accuracy drop when a feature column is shuffled,
  averaged over repeats.
- Local ablation: score change when one feature of one row is replaced by a
  baseline value.
- Explanation stability: 1 minus mean normalised absolute contribution
  change under perturbation, plus top feature retention.

### Leakage

- Exact train test row overlap and its ratio against unique test rows.
- Near duplicates across splits: token Jaccard similarity for text, close
  feature fraction for numeric rows.
- Target leakage scan: Pearson correlation of each feature with the label;
  0.90 warns, 0.98 fails.
- Temporal leakage: any training timestamp at or after the earliest test
  timestamp.

## Trust score and gates

Component scores run 0 to 100 and are weighted: fairness 22%, calibration
18%, robustness 18%, leakage 16%, drift 14%, explainability 12%. Missing
sections are excluded from the weighted average and reported as warning
gates rather than silently scored.

Gates are intentionally separate from the score:

| Gate | Warn | Fail |
|---|---|---|
| Fairness | Equal opportunity gap above 0.10 or disparate impact below 0.80 | Gap above 0.20 or impact below 0.60 |
| Calibration | ECE above 0.08 | ECE above 0.15 |
| Robustness | Stability below 0.85 | Stability below 0.70 |
| Drift | Max PSI at least 0.10 | Max PSI at least 0.25 |
| Explainability | Stability below 0.75 | Stability below 0.50 |
| Leakage | Any overlap or target correlation at least 0.90 | Overlap above 1%, correlation at least 0.98, or temporal leakage |

Any fail gate yields DO NOT RELEASE. Warnings yield RELEASE WITH WARNINGS.
Thresholds are starting points for a release review, not universal truths;
teams should tune them to the harm profile of their application and record
the rationale.

## Limitations

- Binary classification only; multiclass metrics are on the roadmap.
- Fairness results depend entirely on the group labels supplied and do not
  capture intersectional or unmeasured group harm.
- Calibration and drift describe the audited sample and reference window,
  not future behaviour.
- Perturbation suites are generic; domain specific adversarial testing is
  still required for high stakes systems.
- Correlation based leakage scanning can miss nonlinear leakage and can
  flag legitimately predictive features for human review.
- A passing audit is evidence for a release decision, never a guarantee of
  safety, fairness or legal compliance.

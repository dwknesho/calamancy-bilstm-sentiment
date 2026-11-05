# Results analysis -- TEST set, tl_calamancy_md-0.2.0

## baseline (30 runs)

**Mean confusion matrix** (rows = true label, columns = predicted)

| True \\ Predicted | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | 835.6 | 174.8 | 16.5 |
| Neutral | 184.0 | 803.3 | 99.6 |
| Positive | 21.1 | 146.0 | 865.9 |

**Per-class counts, from the mean confusion matrix above**

| Class | TP | FP | FN | TN |
|---|---|---|---|---|
| Negative | 835.6 | 205.1 | 191.4 | 1914.9 |
| Neutral | 803.3 | 320.8 | 283.7 | 1739.2 |
| Positive | 865.9 | 116.2 | 167.1 | 1997.8 |

**Per-class precision / recall / F1** (mean ± sd of the per-run values)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.8048 ± 0.0271 | 0.8137 ± 0.0320 | 0.8082 ± 0.0057 | 1027 |
| Neutral | 0.7163 ± 0.0213 | 0.7390 ± 0.0434 | 0.7262 ± 0.0128 | 1087 |
| Positive | 0.8832 ± 0.0239 | 0.8383 ± 0.0330 | 0.8593 ± 0.0090 | 1033 |

**Overall metrics** (mean ± sd)

| Metric | Mean | SD |
|---|---|---|
| accuracy | 0.7960 | 0.0051 |
| macro_averaged_accuracy | 0.8640 | 0.0034 |
| macro_precision | 0.8014 | 0.0063 |
| macro_recall | 0.7970 | 0.0050 |
| macro_f1 | 0.7979 | 0.0055 |
| weighted_precision | 0.8000 | 0.0060 |
| weighted_recall | 0.7960 | 0.0051 |
| weighted_f1 | 0.7966 | 0.0056 |

## proposed-projection (30 runs)

**Mean confusion matrix** (rows = true label, columns = predicted)

| True \\ Predicted | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | 836.1 | 174.3 | 16.6 |
| Neutral | 182.1 | 802.9 | 101.9 |
| Positive | 18.9 | 142.7 | 871.4 |

**Per-class counts, from the mean confusion matrix above**

| Class | TP | FP | FN | TN |
|---|---|---|---|---|
| Negative | 836.1 | 201.1 | 190.9 | 1918.9 |
| Neutral | 802.9 | 317.0 | 284.1 | 1743.0 |
| Positive | 871.4 | 118.6 | 161.6 | 1995.4 |

**Per-class precision / recall / F1** (mean ± sd of the per-run values)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.8089 ± 0.0324 | 0.8141 ± 0.0400 | 0.8099 ± 0.0085 | 1027 |
| Neutral | 0.7196 ± 0.0265 | 0.7387 ± 0.0495 | 0.7271 ± 0.0133 | 1087 |
| Positive | 0.8816 ± 0.0217 | 0.8436 ± 0.0341 | 0.8613 ± 0.0099 | 1033 |

**Overall metrics** (mean ± sd)

| Metric | Mean | SD |
|---|---|---|
| accuracy | 0.7977 | 0.0062 |
| macro_averaged_accuracy | 0.8651 | 0.0041 |
| macro_precision | 0.8033 | 0.0054 |
| macro_recall | 0.7988 | 0.0064 |
| macro_f1 | 0.7995 | 0.0060 |
| weighted_precision | 0.8019 | 0.0051 |
| weighted_recall | 0.7977 | 0.0062 |
| weighted_f1 | 0.7982 | 0.0061 |

## Statistical comparisons

**Hypothesis 1: proposed-projection vs baseline** (Ch3-F.3, Ha: calamanCy model outperforms baseline; Holm-Bonferroni corrected across 4 metrics)

| Metric | Mean diff | Wins | t | one-tailed p | Holm rank | threshold | Verdict |
|---|---|---|---|---|---|---|---|
| Accuracy | +0.0017 | 19/30 | 1.429 | 0.0819 | 2 | 0.0167 | Fail to reject H0 |
| Macro Precision | +0.0019 | 18/30 | 1.559 | 0.0649 | 1 | 0.0125 | Fail to reject H0 |
| Macro Recall | +0.0018 | 19/30 | 1.403 | 0.0857 | 3 | 0.0250 | Fail to reject H0 |
| Macro F1 | +0.0016 | 20/30 | 1.369 | 0.0908 | 4 | 0.0500 | Fail to reject H0 |

## One-sample t-test vs benchmark (weighted F1 = 0.84)

One-tailed direction tested: mean > 0.84, per SOP3/Objective 3 ("outperforms"). Hypothesis 2 as worded ("comparable to") is not a one-sample-t-test claim; see docs section 10.

| Model | n | Mean weighted F1 | Diff vs benchmark | t | two-sided p | one-tailed p (>0.84) |
|---|---|---|---|---|---|---|
| baseline | 30 | 0.7966 | -0.0434 | -42.277 | 1.308e-27 | 1 |
| proposed-projection | 30 | 0.7982 | -0.0418 | -37.823 | 3.123e-26 | 1 |

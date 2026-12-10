# Predictions and metrics (accuracy, precision, recall, F1, confusion matrix) of a trained model.
import json
import os

import matplotlib

matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader

from dataset import collate_fn

CLASS_NAMES = ["Negative", "Neutral", "Positive"]  # labels 0, 1, 2


# runs the model on a dataset and returns true labels, predicted labels and probabilities
@torch.no_grad()
def predict_with_probs(model, dataset, batch_size: int = 32, device: str = "cpu"):
    model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    all_preds, all_labels, all_probs = [], [], []
    for token_ids, lengths, feats, labels in loader:
        token_ids, lengths = token_ids.to(device), lengths.to(device)
        if feats is not None:
            feats = feats.to(device)
        # class scores; the prediction is the highest one, the probabilities come from softmax
        logits = model(token_ids, lengths, extra_features=feats)
        all_preds.extend(logits.argmax(dim=1).cpu().tolist())
        all_probs.extend(torch.softmax(logits, dim=1).cpu().tolist())
        all_labels.extend(labels.tolist())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


# same as above without the probabilities
def predict(model, dataset, batch_size: int = 32, device: str = "cpu"):
    y_true, y_pred, _ = predict_with_probs(model, dataset, batch_size, device)
    return y_true, y_pred


# per-class one-vs-rest accuracy, averaged over the classes
def macro_averaged_accuracy(cm: np.ndarray) -> float:
    total = cm.sum()
    per_class = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fn - fp
        per_class.append((tp + tn) / total)
    return float(np.mean(per_class))


# computes all the metrics and the confusion matrix
def evaluate_model(model, dataset, batch_size: int = 32, device: str = "cpu",
                   return_predictions: bool = False):
    # predict every review of the dataset
    y_true, y_pred, probs = predict_with_probs(model, dataset, batch_size, device)
    # confusion matrix: rows = true label, columns = predicted label
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    # macro average: every class counts the same
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    # weighted average: classes count by size (the benchmark's 0.84 is this one)
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),      # correct / total
        "macro_averaged_accuracy": macro_averaged_accuracy(cm),  # per-class one-vs-rest, averaged
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(w_p),  # the 0.84 benchmark is a weighted F1
        "weighted_recall": float(w_r),
        "weighted_f1": float(w_f1),
        "per_class": classification_report(
            y_true, y_pred, labels=[0, 1, 2], target_names=CLASS_NAMES,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": cm.tolist(),
        "class_names": CLASS_NAMES,
        "n_test": int(len(y_true)),
    }
    if return_predictions:
        return metrics, {"y_true": y_true, "y_pred": y_pred, "probs": probs}
    return metrics


# saves a confusion matrix image
def plot_confusion_matrix(cm, class_names, out_path: str, title: str = "Confusion Matrix") -> None:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=np.array(cm), display_labels=class_names
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved confusion matrix image to {out_path}")


# saves the metrics as json and prints a short summary
def save_metrics(metrics: dict, out_dir: str, title: str = "Confusion Matrix",
                 filename: str = "metrics.json", plot_name: str = "confusion_matrix.png") -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, filename), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {out_dir}/{filename}")

    headline = {
        k: round(metrics[k], 4)
        for k in ["accuracy", "macro_averaged_accuracy", "macro_precision",
                  "macro_recall", "macro_f1", "weighted_f1"]
    }
    print(json.dumps(headline, indent=2))
    print("Confusion matrix (rows=true, cols=pred):", metrics["class_names"])
    for row in metrics["confusion_matrix"]:
        print(row)

    plot_confusion_matrix(
        metrics["confusion_matrix"], metrics["class_names"],
        os.path.join(out_dir, plot_name), title=title,
    )

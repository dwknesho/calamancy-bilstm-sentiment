"""
WALKTHROUGH STEP 2: Prove the stored results come from the code.

Retrains seed 1000 of both models in memory and compares with the stored
results/final/.../seed_1000/metrics.json. Writes nothing.
Run from the project root:  python walkthrough/step2_reproduce.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import quiet  # noqa: F401,E402  (must be imported before torch/calamancy)

from evaluate import evaluate_model  # noqa: E402
from model import BiLSTMClassifier  # noqa: E402
from run_experiment import CHOSEN_REG, build_datasets, results_dir  # noqa: E402
from run_sweep import strip_features  # noqa: E402
from tokenization import DEFAULT_TAGGER  # noqa: E402
from train import set_seed, train_model  # noqa: E402

SEED = 1000

tr, va, te, emb, feature_dim = build_datasets(True, DEFAULT_TAGGER)
data = {"proposed": (tr, va, te), "baseline": tuple(strip_features(d) for d in (tr, va, te))}

for name, label in (("baseline", "baseline"), ("proposed", "proposed-projection")):
    train_ds, val_ds, test_ds = data[name]
    set_seed(SEED)
    model = BiLSTMClassifier(emb, hidden_size=128, dropout=CHOSEN_REG["dropout"], freeze_embeddings=True,
                             extra_feature_dim=feature_dim if name == "proposed" else 0, fusion="projection",
                             input_dropout=CHOSEN_REG["input_dropout"])
    best, _ = train_model(model, train_ds, val_ds, seed=SEED, lr=CHOSEN_REG["lr"],
                          weight_decay=CHOSEN_REG["weight_decay"])
    model.load_state_dict(best)
    retrained = evaluate_model(model, test_ds)

    path = os.path.join(results_dir(DEFAULT_TAGGER, CHOSEN_REG, "test"), label, f"seed_{SEED}", "metrics.json")
    with open(path, encoding="utf-8") as f:
        stored = json.load(f)

    print(f"\n=== {label}, seed {SEED}: retrained now vs. stored final result ===")
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"):
        same = "MATCH" if retrained[key] == stored[key] else "DIFFERENT"
        print(f"  {key:<16} {retrained[key]:.6f} vs {stored[key]:.6f}  {same}")
    same = "MATCH" if retrained["confusion_matrix"] == stored["confusion_matrix"] else "DIFFERENT"
    print(f"  confusion matrix {retrained['confusion_matrix']}  {same}")

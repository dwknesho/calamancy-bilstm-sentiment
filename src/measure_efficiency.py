# Measures model size, training time and speed of both models. Prints to the terminal only.
import quiet  # noqa: F401  (must be imported before torch/calamancy)
import os
import platform
import statistics
import time

import calamancy
import numpy as np
import torch

from analyze_results import load_runs
from data_prep import build_feature_arrays, load_split, truncate
from dataset import ReviewDataset
from evaluate import predict
from features import encode_token_features, load_tagsets
from model import BiLSTMClassifier
from run_experiment import CHOSEN_REG, DATA_DIR, artifacts_dir
from save_demo_models import checkpoint_path
from tokenization import DEFAULT_TAGGER
from vocab import UNK_TOKEN, encode_tokens, load_vocab

REPEATS = 5              # passes over the test set for the batched Bi-LSTM timing (median)
TAG_REPEATS = 3          # passes for the calamanCy timing (median)
SINGLE_REVIEWS = 200     # reviews timed one at a time
UNUSED_COMPONENTS = ["trainable_lemmatizer", "tagger", "ner"]  # POS and dependency tags do not need these
LABELS = {"Baseline": "baseline", "calamanCy": "proposed-projection"}


# name of the processor, read from the Windows registry
def cpu_name() -> str:
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except Exception:
        return platform.processor() or "unknown"


# median time of repeated runs, in ms per review
def median_ms(fn, repeats: int, per: int) -> float:
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return 1000 * statistics.median(times) / per


# prints size, training time and inference time of both models
def main():
    print(f"machine : {cpu_name()} | {os.cpu_count()} logical cores | torch {torch.__version__} with {torch.get_num_threads()} threads "
          f"| python {platform.python_version()} | {platform.system()} {platform.release()}")
    print("(models run on the CPU, no GPU is used)\n")

    art = artifacts_dir(DEFAULT_TAGGER)
    vocab = load_vocab(os.path.join(art, "vocab.json"))
    embedding = np.load(os.path.join(art, "embedding_matrix.npy"))
    pos_set, dep_set = load_tagsets(os.path.join(art, "tagsets.json"))
    feature_dim = len(pos_set) + len(dep_set)

    test = load_split(DATA_DIR, "test", DEFAULT_TAGGER)
    texts = test["clean_review"].astype(str).tolist()
    sequences = [truncate(encode_tokens(t, vocab)) for t in test["tokens"]]
    feats = build_feature_arrays(test, pos_set, dep_set)
    datasets = {"Baseline": ReviewDataset(sequences, test["label"].tolist(), None),
                "calamanCy": ReviewDataset(sequences, test["label"].tolist(), feats)}

    models = {}
    for name in LABELS:
        models[name] = BiLSTMClassifier(embedding, hidden_size=128, dropout=CHOSEN_REG["dropout"], freeze_embeddings=True,
                                        extra_feature_dim=0 if name == "Baseline" else feature_dim, fusion="projection",
                                        input_dropout=CHOSEN_REG["input_dropout"]).eval()

    # ---- size ----
    print("MODEL SIZE")
    print(f"{'':<34}{'Baseline':>14}{'calamanCy':>14}")
    trainable = {n: sum(p.numel() for p in m.parameters() if p.requires_grad) for n, m in models.items()}
    total = {n: sum(p.numel() for p in m.parameters()) for n, m in models.items()}
    print(f"{'trainable parameters':<34}{trainable['Baseline']:>14,}{trainable['calamanCy']:>14,}")
    print(f"{'all parameters (incl. frozen embeddings)':<34}{total['Baseline']:>14,}{total['calamanCy']:>14,}")
    sizes = []
    for name, label in LABELS.items():
        path = checkpoint_path(label, 1000)
        sizes.append(f"{os.path.getsize(path) / 1e6:.1f} MB" if os.path.exists(path) else "(not saved)")
    print(f"{'saved weights file (seed 1000)':<34}{sizes[0]:>14}{sizes[1]:>14}")
    print(f"calamanCy / baseline trainable parameters: {trainable['calamanCy'] / trainable['Baseline']:.3f}x\n")

    # ---- training ----
    print("TRAINING (30 final runs each, CPU)")
    for name, label in LABELS.items():
        runs = load_runs(DEFAULT_TAGGER, label, "test")
        secs = [sum(e["seconds"] for e in r["history"]) for r in runs]
        epochs = [len(r["history"]) for r in runs]
        print(f"  {name:<10} {statistics.mean(secs):5.1f} s per run (sd {statistics.stdev(secs):.1f}, range {min(secs):.0f}-{max(secs):.0f}) "
              f"| {statistics.mean(epochs):.1f} epochs on average | {statistics.mean(secs) / statistics.mean(epochs):.1f} s per epoch")
    print()

    # ---- inference, batched over the 3,147 test reviews ----
    print(f"INFERENCE, batched over the {len(texts):,} test reviews (median of several passes, ms per review)")
    nlp = calamancy.load(DEFAULT_TAGGER, disable=UNUSED_COMPONENTS)
    list(nlp.pipe(texts[:50]))
    prep = {"Baseline": median_ms(lambda: [nlp.tokenizer(t) for t in texts], TAG_REPEATS, len(texts)),
            "calamanCy": median_ms(lambda: list(nlp.pipe(texts)), TAG_REPEATS, len(texts))}
    net = {n: median_ms(lambda m=models[n], d=datasets[n]: predict(m, d), REPEATS, len(texts)) for n in LABELS}
    print(f"{'':<34}{'Baseline':>14}{'calamanCy':>14}")
    print(f"{'calamanCy preparation':<34}{prep['Baseline']:>14.3f}{prep['calamanCy']:>14.3f}   (baseline: tokenizer only; calamanCy: tokenizer + POS + dependency)")
    print(f"{'Bi-LSTM classification':<34}{net['Baseline']:>14.3f}{net['calamanCy']:>14.3f}")
    tot = {n: prep[n] + net[n] for n in LABELS}
    print(f"{'total per review (ms)':<34}{tot['Baseline']:>14.3f}{tot['calamanCy']:>14.3f}")
    print(f"{'reviews per second':<34}{1000 / tot['Baseline']:>14,.0f}{1000 / tot['calamanCy']:>14,.0f}")
    print(f"calamanCy takes {tot['calamanCy'] / tot['Baseline']:.1f}x as long per review, almost all of it in the calamanCy tagging step "
          f"({prep['calamanCy']:.2f} ms of {tot['calamanCy']:.2f} ms)\n")

    # ---- inference, one review at a time (like the live demo) ----
    print(f"INFERENCE, one review at a time ({SINGLE_REVIEWS} test reviews, ms per review)")
    times = {n: [] for n in LABELS}
    with torch.no_grad():
        for i in range(SINGLE_REVIEWS + 5):
            text = texts[i]
            for name in LABELS:
                start = time.perf_counter()
                if name == "Baseline":
                    tokens = [t.text for t in nlp.tokenizer(text)]
                    pos = dep = None
                else:
                    doc = nlp(text)
                    tokens, pos, dep = [t.text for t in doc], [t.pos_ for t in doc], [t.dep_ for t in doc]
                ids = torch.tensor([[vocab.get(t, vocab[UNK_TOKEN]) for t in truncate(tokens)]])
                f = None if pos is None else torch.from_numpy(encode_token_features(truncate(pos), truncate(dep), pos_set, dep_set)).unsqueeze(0)
                models[name](ids, torch.tensor([ids.shape[1]]), extra_features=f)
                if i >= 5:  # the first few reviews are warm-up
                    times[name].append(1000 * (time.perf_counter() - start))
    print(f"{'':<34}{'Baseline':>14}{'calamanCy':>14}")
    print(f"{'median per review (ms)':<34}{statistics.median(times['Baseline']):>14.2f}{statistics.median(times['calamanCy']):>14.2f}")
    print(f"{'95th percentile (ms)':<34}{np.percentile(times['Baseline'], 95):>14.2f}{np.percentile(times['calamanCy'], 95):>14.2f}")
    print("\nNote: timings depend on the machine and on what else is running; run it again to see the spread.")


if __name__ == "__main__":
    main()

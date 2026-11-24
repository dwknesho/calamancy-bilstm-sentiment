# Taglish Sentiment Classification with calamanCy and a Bi-LSTM

Compares two Bi-LSTM sentiment classifiers on the FiReCS dataset of Tagalog-English product reviews (Negative, Neutral, Positive):

- **Baseline:** fastText word vectors only.
- **calamanCy-enhanced:** fastText word vectors plus calamanCy part-of-speech and dependency tags.

Each model is trained 30 times with different seeds. The code evaluates them, compares them with a paired t-test, and compares the calamanCy model with the 0.84 weighted F1 reported by Cosme and De Leon (2024) using a one-sample t-test.

## How the calamanCy model works

For each word, the 300-number fastText vector is normalized. The word's one-hot POS and dependency tags (52 numbers) go through a linear layer to 32 numbers and are normalized separately. The two are joined into 332 numbers per word and fed to the Bi-LSTM. The baseline uses the 300-number vector alone. Both models use the same Bi-LSTM and the same settings.

## Setup

Requires Python 3.10 and about 5 GB of free disk space.

```
git clone https://github.com/dwknesho/calamancy-bilstm-sentiment.git
cd calamancy-bilstm-sentiment
conda create -n firecs python=3.10
conda activate firecs
pip install -r requirements.txt
```

Downloaded automatically the first time they are needed (not stored in the repo):

- **FiReCS dataset:** from Hugging Face (`ccosme/FiReCS`), by the notebook in step 1 below.
- **fastText Tagalog vectors** (`cc.tl.300.bin`, about 4 GB): into `models/fasttext/`.
- **calamanCy pipeline** (`tl_calamancy_md-0.2.0`).

On Windows PowerShell, if a terminal says "running scripts is disabled", run once: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.

## Reproducing the results

Run everything from the repository root with the `firecs` environment active.

1. **Prepare the data.** Run `notebooks/explore_data.ipynb`. It downloads FiReCS, cleans the text, and writes `data/raw/` and `data/processed/` (6,606 training, 734 validation, 3,147 test reviews; the test split is Cosme and De Leon's original).
2. **Run the final experiment** (30 seeds, 1000 to 1029, test set, about 70 minutes on a CPU):
   ```
   python src/run_sweep.py --split test
   ```
   Add `--resume` to continue an interrupted run. Results are saved in `results/final/<tagger>/`.
3. **Print the tables and statistics** and save the figures:
   ```
   python src/analyze_results.py
   ```
4. **Check that the code reproduces the stored results** (retrains seed 1000 of both models):
   ```
   python walkthrough/step2_reproduce.py
   ```

The stored runs in `results/` were produced with these steps. The design (fusion method and learning rate 0.0005) was chosen on the validation set. The test set is used only for the final runs, and `run_sweep.py` refuses a test run with other settings or with development seeds.

## Other scripts

| Command | What it does |
|---|---|
| `python src/run_sweep.py` | Trains both models on the validation set (5 seeds), for design choices |
| `python src/compare_configs.py` | Compares the training settings tried on the validation set |
| `python src/run_sweep.py --split test --save-predictions --predictions-out results/final_predictions/tl_calamancy_md-0.2.0` | Reruns the final seeds and saves each review's prediction |
| `python src/subset_analysis.py` | Scores both models on reviews with "pa", "na", "naman" and on long reviews (needs the saved predictions) |
| `python src/export_errors.py` | Lists reviews that both models get wrong in the same way (needs the saved predictions) |
| `python src/measure_efficiency.py` | Measures model size, training time and speed |
| `python src/save_demo_models.py` | Trains and saves the weights of seed 1000 for the demo |
| `python src/predict.py` | Live demo: type a review and see both models' predictions. Options: `--text "..."`, `--examples`, `--selftest`, `--no-tags` |

## Repository layout

```
notebooks/   explore_data.ipynb: downloads FiReCS, cleans it, splits it
src/         the code (preprocessing, tagging, features, model, training, evaluation, analysis, demo)
walkthrough/ step1_data.py (shows the data), step2_reproduce.py (checks a stored run)
results/     development/ (validation runs used to choose the design), final/ (test runs)
data/        FiReCS and cached calamanCy tags (not in git)
models/      fastText vectors, vocabulary and saved weights (not in git)
```

## Notes

- `requirements.txt` lists the direct dependencies only. If you add one, add its line by hand (version from `pip show <package>`) and save the file as UTF-8. Do not paste `pip freeze` output, because it contains paths from your own computer.
- Never commit `data/` or `models/`.

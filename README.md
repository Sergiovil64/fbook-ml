# Training — Binary Cyberbullying Classifier

`train_classifier.ipynb` fine-tunes **`distilbert-base-uncased`** on the
[Cyberbullying Tweets dataset](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)
to produce a **binary** classifier:

| id | label |
|----|-------|
| 0  | `not_cyberbullying` |
| 1  | `cyberbullying` (age, ethnicity, gender, religion, other) |

### What the notebook does

1. **Preprocessing** — loads `cyberbullying_tweets.csv`, drops duplicate tweets
   (47,692 → 46,017), cleans text (unescapes HTML, strips URLs, normalizes
   mentions to `@user`, removes `#`, collapses whitespace), collapses the 6
   original classes into the binary label, and splits 80/10/10 stratified.
2. **Training** — tokenizes with `max_length=128`, trains for up to 5 epochs
   (`lr=2e-5`, `batch_size=16`, `warmup_ratio=0.1`, `weight_decay=0.01`) with
   `EarlyStoppingCallback(patience=2)` on validation F1. Mixed precision (`fp16`)
   is enabled automatically when a CUDA GPU is available.
3. **Evaluation** — accuracy / precision / recall / F1, `classification_report`
   and confusion matrix on the test split.
4. **Prediction** — `predict_binary_cyberbullying(text)` helper.
5. **Saving** — writes the model + tokenizer to `./cyberbullying_distilbert_BYNARY`.

Reference results on the test split (4,602 rows):

```
accuracy 0.8911 | precision 0.9114 | recall 0.9619 | f1 0.9360
```

### Files

| File | Description |
|------|-------------|
| `train_classifier.ipynb` | The training notebook |
| `cyberbullying_tweets.csv` | Raw input dataset (required) |
| `cyberbullying_clean_3.csv` | Cleaned dataset written by the notebook (output) |
| `results_binary/` | Trainer checkpoints (output) |
| `cyberbullying_distilbert_BYNARY/` | Final saved model + tokenizer (output) |

> ⚠️ The dataset is loaded from an **absolute path** hardcoded in the notebook.
> Change that cell to point at your own copy, or to a relative path:
> ```python
> df = pd.read_csv("cyberbullying_tweets.csv")
> ```

---

## Option A — Run locally with Jupyter Notebook (Anaconda)

### CREATE THE ENVIRONMENT IN ANACONDA

Open **Anaconda Prompt** and run the following commands:

```bash
conda create -n entornoGPU2 python=3.10 -y
conda activate entornoGPU2
```

Install PyTorch — **adapt this line to your own machine**. The command below is
for an NVIDIA GPU with CUDA 12.1 (it is the one used on the original PC and may
work on other setups too):

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

CPU-only machine? Use this instead (training will be much slower):

```bash
pip install torch torchvision torchaudio
```

Then install the rest of the stack:

```bash
pip install transformers datasets evaluate accelerate
pip install pandas numpy matplotlib scikit-learn jupyter ipykernel
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name entornoGPU2 --display-name "Python (GPU)"
```

### Launch the notebook

```bash
cd "path\to\fbook-api\ml\training"
jupyter notebook
```

Open `train_classifier.ipynb` and select the kernel **Python (GPU)**
(`Kernel → Change kernel`). In VS Code, pick the same kernel from the selector in
the top-right corner.

### Verify the GPU is visible

Run this before training — if it prints `False`, training will fall back to CPU:

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())      # should be True
print(torch.cuda.get_device_name(0))  # your GPU name
```

If it prints `False` on a machine that has an NVIDIA GPU, install/update the
NVIDIA driver and make sure the CUDA build of PyTorch matches it.

Then run all cells top to bottom (`Cell → Run All`).

---

## Option B — Run on Google Colab

Colab already ships with PyTorch + CUDA, so you only need the Hugging Face
libraries.

### 1. Enable the GPU

`Runtime → Change runtime type → Hardware accelerator: **T4 GPU** → Save`

### 2. Install the dependencies

In the first cell:

```python
!pip install -q -U transformers datasets evaluate accelerate
```

### 3. Check the GPU

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())      # should be True
print(torch.cuda.get_device_name(0))  # e.g. Tesla T4
```

### 4. Upload the notebook and the dataset

`File → Upload notebook…` and select `train_classifier.ipynb`.

For the dataset, pick one of these:

**a) Quick upload (session only — files are lost when the runtime restarts):**

```python
from google.colab import files
files.upload()   # select cyberbullying_tweets.csv
```

**b) Google Drive (recommended, persistent):**

```python
from google.colab import drive
drive.mount('/content/drive')
```

**c) Straight from Kaggle:**

```python
!pip install -q kaggle
from google.colab import files
files.upload()   # select your kaggle.json API token
!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle datasets download -d andrewmvd/cyberbullying-classification -p /content --unzip
```

### 5. Fix the dataset path

Replace the hardcoded Windows path in the loading cell with the Colab one:

```python
# Option (a) or (c)
df = pd.read_csv("/content/cyberbullying_tweets.csv")

# Option (b)
df = pd.read_csv("/content/drive/MyDrive/cyberbullying_tweets.csv")
```

### 6. Run all cells

`Runtime → Run all`. On a T4, the 5 epochs take roughly 15–25 minutes.

### 7. Download the trained model

Everything under `/content` is deleted when the runtime shuts down. Save the
model before you leave:

```python
# Zip and download
!zip -r cyberbullying_distilbert_BYNARY.zip cyberbullying_distilbert_BYNARY
from google.colab import files
files.download("cyberbullying_distilbert_BYNARY.zip")
```

Or copy it to Drive:

```python
!cp -r cyberbullying_distilbert_BYNARY /content/drive/MyDrive/
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `torch.cuda.is_available()` returns `False` | Install the NVIDIA driver, and reinstall PyTorch with the CUDA build matching it. Training still works on CPU, just slowly. |
| `RuntimeError: Found no NVIDIA driver on your system` | Same as above — or simply skip the GPU check cell; `fp16` is already gated on `torch.cuda.is_available()`. |
| `CUDA out of memory` | Lower `per_device_train_batch_size` to 8 or 4 in `TrainingArguments`. |
| Notebook can't find the CSV | Update the `pd.read_csv(...)` path (see the warning above). |
| `PermissionError` when writing `cyberbullying_clean_3.csv` | Comment out that cell — it is only a convenience export. |
| HF warning about unauthenticated requests | Harmless. To silence it, set an `HF_TOKEN` environment variable. |
| "Some weights were newly initialized" on model load | Expected — the classification head is new and is what gets trained. |

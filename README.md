# Digital Pathology Artifact Segmentation (GrandQC)

University course project for **Deep Learning for Computer Vision** — building a multi-class semantic segmentation pipeline for Quality Control (QC) in digital pathology using the **[GrandQC](https://zenodo.org/records/14039591)** dataset.

Our model acts as a gatekeeper before downstream diagnostic models (e.g., cancer detection) by segmenting artifacts such as tissue folds, air bubbles, out-of-focus regions, dark spots and foreign objects.

---

## Results

All three models use the same splits, loss, augmentations and training budget. Test set: 2,181 patches from 42 slides that were never used in training.

| | U-Net | DeepLabV3+ | SegFormer-B1 |
| :--- | ---: | ---: | ---: |
| **Test mIoU** | 0.835 | 0.866 | **0.892** |
| Mean Dice | 0.907 | 0.926 | **0.941** |
| Fold (IoU) | 0.766 | 0.868 | **0.920** |
| Darkspot & Foreign Object (IoU) | 0.693 | 0.741 | **0.757** |
| Edge & Air Bubble (IoU) | 0.928 | 0.940 | **0.953** |
| Out of Focus (IoU) | 0.819 | 0.807 | **0.854** |
| PASS / REJECT accuracy | 96.5% | 96.8% | **97.4%** |
| Parameters | **3.4M** | 26.7M | 13.7M |
| Images / second (T4, batch 8) | 88 | 95 | **127** |

**Limitations**
- The MPP20 version of the dataset has no Pen Marking or Background labels, so mIoU covers 5 classes and the models cannot detect pen marks.
- U-Net was trained from scratch; DeepLabV3+ and SegFormer started from ImageNet weights.
- Splits are by slide. Slide names do not contain a case ID, so slides from the same case may appear in different splits.
- Each model was trained once (one seed).

---

## Demo: Wezzoscope

Pick a slide, the three models check it, and Dr. Wezza decides PASS or REJECT.

```bash
uv sync
uv run streamlit run app/demo.py
```

It opens at http://localhost:8501. No GPU or dataset needed.

- **Without model weights** it uses saved predictions for the 12 slides (the page shows `SAVED`).
- **To run the models live**, put `unet_ce_best.pth`, `deeplab_ce_best.pth` and `segformer_ce_best.pth` in a `checkpoints/` folder in the project root (the page shows `LIVE`).

---

## Notebooks

| Notebook | Content |
| :--- | :--- |
| `01_eda.ipynb` | Data exploration, class imbalance, splits, preprocessing |
| `02_unet.ipynb` | U-Net, metrics, training loop, results |
| `03_deeplab.ipynb` | DeepLabV3+, losses, augmentations, results |
| `04_segformer.ipynb` | SegFormer, post-processing, speed benchmark, results |
| `05_comparison.ipynb` | Model comparison, error analysis, PASS / REJECT evaluation |

---

## Folder Structure

```text
GrandQC-Artifact-Segmentation/
├── app/
│   ├── demo.py              # Member 5: Wezzoscope demo (Streamlit)
│   ├── assets/              # Dr. Wezza sprites and fonts
│   └── gallery/             # 12 test slides with saved predictions
├── configs/config.yaml      # Shared hyperparameters
├── data/splits/             # Fixed train.csv, val.csv, test.csv used by everyone
├── notebooks/               # 01 to 05, one per member
├── results/                 # Training logs, test metrics and analysis files
├── src/
│   ├── dataset.py           # Member 1: Dataset, splits & DataLoaders
│   ├── train.py             # Member 2: Shared training & validation loop
│   ├── losses.py            # Member 3: CE, weighted CE, Focal, Dice
│   ├── augmentations.py     # Member 3: Pathology-safe augmentations
│   ├── models/              # unet.py, deeplab.py, segformer.py
│   ├── postprocess.py       # Member 4: TTA & small-region removal
│   ├── evaluate.py          # Member 5: IoU, Dice, confusion matrix, plots
│   ├── analyze.py           # Member 5: Final test-set analysis
│   └── report.py            # Helpers used by the notebooks
├── pyproject.toml
└── uv.lock
```

> **Note:** The raw GrandQC dataset is large, so `data/` is ignored in `.gitignore`. Download it locally or mount it via Google Drive/Colab. Only keep the fixed split files inside `data/splits/`.

---

## Team Division (5 Members)

| Member | Role | Branch Name | Main Deliverables |
| :--- | :--- | :--- | :--- |
| **Member 1** | Data Engineering & EDA | `feature/data-eda` | Download/inspect GrandQC, `01_eda.ipynb`, fixed train/val/test splits, `src/dataset.py` |
| **Member 2** | Baseline Model & Training Engine | `feature/baseline-unet` | Shared `src/train.py`, `configs/config.yaml`, Baseline U-Net (`src/models/unet.py`) |
| **Member 3** | Advanced CNN, Losses & Augmentations | `feature/cnn-deeplab` | DeepLabV3+ (`src/models/deeplab.py`), `src/losses.py`, `src/augmentations.py`, ablation experiments |
| **Member 4** | Transformer Model & Post-Processing | `feature/segformer` | SegFormer (`src/models/segformer.py`), efficiency benchmark (VRAM/latency), `src/postprocess.py` (TTA/morphology) |
| **Member 5 (Lead)** | Evaluation, Visualization, Demo & Integration | `feature/eval-demo` | `src/evaluate.py` (IoU/Dice/Confusion Matrix), model comparison plots, error analysis, `app/demo.py`, PR reviews & merges |

---

## Shared Contract (Keep Everything Compatible)

To make sure everyone's code plugs together smoothly:

1. **Same splits:** Everyone must train and evaluate using the exact same `data/splits/` files.
2. **Same class IDs & image size:** Defined once in `configs/config.yaml`.
3. **Model output format:** Every model must return logits of shape `(B, num_classes, H, W)`.

---

## Where to Run Your Code (Colab vs. VS Code)

- **VS Code (Local):** Great for writing/editing Python scripts, EDA, testing data loaders, evaluation scripts, building the demo, and doing Git operations.
- **Google Colab (T4 GPU):** Recommended whenever you need to train or fine-tune models (U-Net, DeepLabV3+, SegFormer) or run heavy inference. You can clone this repo directly inside a Colab cell, switch to your branch, install dependencies with `uv`, and save checkpoints to Google Drive.

---

## Getting Started & Git Workflow

> **Important Rule:** Do **NOT** push directly to `main`. Always work on your own branch.

This project uses **[uv](https://docs.astral.sh/uv/)** for fast Python environment and dependency management (no `requirements.txt` or manual `venv` needed).

### 1. Install `uv` (One-Time Setup)

**Windows (PowerShell):**
```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Clone the Repository

```bash
git clone https://github.com/nour-ayman/GrandQC-Artifact-Segmentation.git
cd GrandQC-Artifact-Segmentation
```

### 3. Sync Dependencies

`uv` automatically creates the `.venv` folder and installs everything locked in `uv.lock`:

```bash
uv sync
```

- **Adding a new library:** Use `uv add <package-name>` (automatically updates `pyproject.toml` and `uv.lock`).
- **Running scripts:** Use `uv run <command>` (e.g., `uv run python src/train.py` or `uv run streamlit run app/demo.py`).

### 4. Create & Switch to Your Branch

Replace `<your-branch-name>` with your assigned branch from the table above (e.g., `feature/data-eda`):

```bash
git checkout -b <your-branch-name>
```

*(If you already created your branch before, just run `git checkout <your-branch-name>`.)*

### 5. Stay Updated Before You Start Working

```bash
git pull origin main
uv sync
```

### 6. Do Your Work, Commit & Push

```bash
git add .
git commit -m "Short clear description of what you did"
git push -u origin <your-branch-name>
```

### 7. Review & Merge into `main`

Once you push your work:

1. Open a Pull Request (PR) on GitHub from your branch into `main` (or let the repo lead know your branch is ready).
2. The lead (Wezza) will review the code and check that everything integrates properly.
3. Once approved, it will be merged into `main`.

---

### Not Comfortable with Git? (Alternative Submission)

If you're having trouble with Git or GitHub, no worries at all! Just send your finished files (or notebooks) to our **WhatsApp group** and tag **Wezza**, and I'll handle reviewing and integrating your work into the repo for you.

> **Quick tip:** Please name your files to match the folder structure above (e.g., `dataset.py`, `unet.py`, `01_eda.ipynb`) so everything plugs in smoothly.

---

## Quick Colab Setup Snippet

If you're training on Google Colab with a T4 GPU:

```python
!git clone https://github.com/nour-ayman/GrandQC-Artifact-Segmentation.git
%cd GrandQC-Artifact-Segmentation
!git checkout <your-branch-name>
!pip install -q uv
!uv pip install --system .
```
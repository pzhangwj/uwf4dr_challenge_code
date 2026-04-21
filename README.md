# UWF4DR Challenge Code

---

This repository contains the training and evaluation scripts developed by the [LaTIM](https://latim.univ-brest.fr/) team for the **[UWF4DR 2024 Challenge](https://codalab.lisn.upsaclay.fr/competitions/18605)**, focusing on three tasks using ultra-widefield fundus images:

- Task 1 — Image Quality Assessment  
- Task 2 — Referable Diabetic Retinopathy Detection  
- Task 3 — Diabetic Macular Edema Detection  

---

## 🏆 Challenge Results

Our team achieved the following rankings:

- **6th place** — Task 1 (Image Quality)  
- **8th place** — Task 2 (Referable DR)  
- **5th place** — Task 3 (DME Detection)  

---

## 📄 Associated Publication

This work is based on the following paper:

Deep Learning-Based Detection of Referable Diabetic Retinopathy and Macular Edema Using Ultra-Widefield Fundus Imaging  
P. Zhang et al., MICCAI 2024  

🔗 [Read the paper](https://link.springer.com/chapter/10.1007/978-3-031-89388-9_9)

## Repository structure

```text
.
├── csv
│   ├── task1_data_resampling.csv
│   ├── task2_data_resampling.csv
│   ├── task3_data_resampling.csv
│   └── pseudo_labeling/
├── datasets
│   └── dataset.py
├── notebooks
│   ├── prepare_csv_task1.ipynb
│   ├── prepare_csv_task2.ipynb
│   ├── prepare_csv_task3.ipynb
├── test_files
│   ├── metrics.py
│   ├── test.py
│   └── visualization.py
├── utils
│   ├── logger.py
│   └── transforms.py
├── train.py
├── evaluate.py
├── pseudo_labeling.py
├── requirements.txt
└── README.md
```

---

## Main components

### `datasets/dataset.py`
Unified dataset class for the three challenge tasks:
- Task 1: image quality
- Task 2: referable DR
- Task 3: DME

The training task is selected with the `--task` argument.

### `train.py`
Main training script with:
- timm backbones
- fold-based train / validation / test split
- TensorBoard logging
- checkpointing on validation metrics

### `evaluate.py`
Standalone evaluation script for a saved checkpoint.

### `pseudo_labeling.py`
Pseudo-label generation script for external datasets such as **DeepDRiD**.

### `test_files/`
Evaluation utilities:
- metrics
- confusion matrix
- ROC / PR curves
- complete test reports

### `notebooks/`
Helper notebooks to:
- prepare fold-based CSV files
- generate pseudo-labeling CSVs
- inspect external datasets

---

## Installation

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## CSV preparation

The training script expects a CSV with:
- an `image` column
- a task-specific label column
- a `fold` column

The notebooks in `notebooks/` create these files:

- `prepare_csv_task1.ipynb`
- `prepare_csv_task2.ipynb`
- `prepare_csv_task3.ipynb`

Generated CSVs:
- `csv/task1_data_resampling.csv`
- `csv/task2_data_resampling.csv`
- `csv/task3_data_resampling.csv`

---

## Training

### Task 1
```bash
python train.py \
  --task 1 \
  --csv_path "csv/task1_data_resampling.csv" \
  --root_dir "/path/to/task1/images" \
  --backbone resnet50 \
  --epochs 50 \
  --batch_size 8 \
  --use_gpu
```

### Task 2
```bash
python train.py \
  --task 2 \
  --csv_path "csv/task2_data_resampling.csv" \
  --root_dir "/path/to/task23/images" \
  --backbone resnet50 \
  --epochs 50 \
  --batch_size 8 
```

### Task 3
```bash
python train.py \
  --task 3 \
  --csv_path "csv/task3_data_resampling.csv" \
  --root_dir "/path/to/task23/images" \
  --backbone resnet50 \
  --epochs 50 \
  --batch_size 8 
```

---

## Evaluation

```bash
python evaluate.py \
  --task 2 \
  --csv_path "csv/task2_data_resampling.csv" \
  --root_dir "/path/to/task23/images" \
  --checkpoint "/path/to/checkpoint.pth"
```

Outputs such as confusion matrices and ROC / PR curves are saved in `eval_output/`.

---

## Pseudo-labeling

This repository includes a pseudo-labeling pipeline to generate confident labels on external ultra-widefield images.

Example usage:

```bash
python pseudo_labeling.py \
  --task 2 \
  --csv_path "deepdrid_all_images.csv" \
  --checkpoint "/path/to/task2_best.pth" \
  --output_csv "csv/pseudo_labeling/pseudo_task2.csv"
```

## 🧑‍💻 Author

**Philippe Zhang**  
PhD – Medical Imaging & Deep Learning

---

## 🔗 References

- UWF4DR Challenge: https://codalab.lisn.upsaclay.fr/competitions/18605
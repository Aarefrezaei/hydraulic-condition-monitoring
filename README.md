# Hydraulic System Condition Monitoring

Predicting the condition of five hydraulic system components from sensor data, using three classification models: Random Forest, SVM, and XGBoost.

## What This Project Does

A hydraulic test rig has 17 sensors recording pressure, temperature, flow, vibration, and other signals across 60-second operating cycles. Each cycle gets a condition label for five components: Cooler, Valve, Internal Pump, Hydraulic Accumulator, and a Stable Flag indicating overall system health.

The goal: take those raw sensor readings and predict what state each component is in. That's the core of condition-based maintenance — catch degradation before it causes downtime.

## Dataset

**Source:** [UCI Machine Learning Repository — Condition Monitoring of Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems)

- 2,205 operating cycles (rows)
- 17 sensor channels: PS1–PS6 (pressure), FS1–FS2 (flow), TS1–TS4 (temperature), VS1 (vibration), CE (cooling efficiency), CP (cooling power), SE (efficiency factor), EPS1 (motor power)
- 5 prediction targets with different class counts

| Target | Classes | Labels |
|--------|---------|--------|
| Cooler | 3 | 3 (close to failure), 20 (reduced efficiency), 100 (full efficiency) |
| Valve | 4 | 73, 80, 90 (degradation levels), 100 (optimal) |
| Pump | 3 | 0 (severe leak), 1 (weak leak), 2 (no leak) |
| Accumulator | 4 | 90, 100, 115, 130 (pressure bar levels) |
| Stable Flag | 2 | 0 (not stable), 1 (stable) |

## Feature Extraction

Each sensor file contains one row per cycle with hundreds of time-series readings per row. Loading all of them raw would eat memory fast, so I extracted five statistical features per sensor:

- Mean, Standard Deviation, Min, Max, Range

That gives **17 sensors × 5 features = 85 features** per cycle. Much more manageable, and it keeps the signal that matters for classification.

## Models

Three classifiers, all from scikit-learn (plus XGBoost):

- **Random Forest** — 200 trees, works well on tabular data without much tuning
- **SVM (RBF kernel)** — good at finding non-linear boundaries, needs scaled features
- **XGBoost** — gradient-boosted trees, strong on structured data

All features were standardized with `StandardScaler` before training. Train/test split: 80/20, `random_state=56`.

XGBoost needs class labels starting from 0, so `LabelEncoder` was used for targets with non-zero labels (Cooler, Valve, Accumulator). Predictions were inverse-transformed back to original labels for evaluation.

## Results

| Target | Classes | Random Forest | SVM | XGBoost | Best |
|--------|---------|--------------|-----|---------|------|
| Cooler | 3 | **100.00%** | **100.00%** | **100.00%** | All tied |
| Valve | 4 | 97.73% | 61.45% | **98.64%** | XGBoost |
| Pump | 3 | **100.00%** | 97.96% | 99.55% | Random Forest |
| Accumulator | 4 | 98.19% | 84.13% | **98.41%** | XGBoost |
| Stable Flag | 2 | **98.19%** | 91.61% | 97.96% | Random Forest |

**Averages:** Random Forest 98.82% · SVM 87.03% · XGBoost 98.91%

A few things stand out:

- Cooler was easy for all three — the sensor signals separate the three classes cleanly.
- SVM struggled with Valve (61.45%). The confusion matrix shows it predicting almost everything as class 100 (the majority class at 51% of samples). The imbalanced distribution hit SVM hardest.
- Random Forest and XGBoost performed within 1–2% of each other across the board. Both handle class imbalance better out of the box.

## Project Structure

```
hydraulic-condition-monitoring/
├── EDA_01.ipynb          # Full analysis notebook: EDA, preprocessing, models, results
├── README.md
├── LICENSE
└── .gitignore
```

## How to Run

1. Clone the repo:
```bash
git clone https://github.com/Aarefrezaei/hydraulic-condition-monitoring.git
cd hydraulic-condition-monitoring
```

2. Install dependencies:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost
```

3. Download the dataset from [UCI](https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems) and extract it. Update `DATA_PATH` in the notebook to point to your local copy.

4. Open and run the notebook:
```bash
jupyter notebook EDA_01.ipynb
```

## Tools Used

Python 3, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, XGBoost, Jupyter Notebook

## Author

Aref Rezaei — M.Sc. Chemical Engineering, Politecnico di Milano

## License

MIT

# Sugarcane Bagasse AHP Treatment – Regression Models

This project explores machine learning models to predict the efficiency of alkaline hydrogen peroxide (AHP) pretreatment of sugarcane bagasse.
It is based on experimental data from my Master’s research and reimplemented here in Python to take advantage of modern, open-source ML tools.


[Master's thesis](https://www.maxwell.vrac.puc-rio.br/33950/33950.PDF "@embed")

[Research article](https://www.sciencedirect.com/science/article/pii/S0960852418310125?via%3Dihub "@embed")

---

## Project Structure

```bash
sugarcane_ahp_ann/
│
├── data/               # Experimental datasets (raw and processed)
├── notebooks/          # Jupyter notebooks with analysis and models
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_regression_models_mlp.ipynb
│   └── 03_new_regression_models.ipynb
│
├── src/                # Helper functions and model utilities
│   ├── models.py
│   └── utils_experiments.py
│
├── results/            # Saved models, metrics, and plots
│
├── requirements.txt    # Dependencies
└── README.md           # Project documentation
```

---

## What’s Inside
1. 01_exploratory_data_analysis

- Basic exploratory analysis of the experimental data.

- Checks how temperature and H₂O₂ concentration affect lignin, glucose, xylose, and oxidized lignin.

2. 02_regression_models_mlp

- Builds Multilayer Perceptron (MLP) models for lignin and glucose.

- Uses a grid search for hidden units, activation functions, and optimizers.

- Repeats training multiple times for statistical evaluation.

- Replicates the workflow originally done in MATLAB during the Master’s research.

3. 03_new_regression_models

- Extends the modeling by testing:

  - Cross-validation instead of simple train/test split

  - Feature interactions between input variables

  - Data augmentation (adding averages of duplicate experiments → dataset grows from 24 to 36 samples)

  - Alternative regressors: Ridge and Random Forest

---

## Key Results

- Only lignin and glucose were significantly affected by process variables.

- MLPs showed poor R² due to the very small dataset (24 samples).

- Improvements:

  - Averaging duplicates (data augmentation) boosted model stability.

  - Random Forest gave the best overall performance.

  - Ridge regression performed reasonably well as a simpler alternative.

---

## Requirements

Install the required packages:
 ```bash
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow
```
---

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/sugarcane_ahp_ann.git
cd sugarcane_ahp_ann
```
2. Install dependencies:

```bash
pip install -r requirements.txt
```
3. Open Jupyter Lab or Notebook:

```bash
jupyter lab
```
4. Run the notebooks in order:

```bash
01_exploratory_data_analysis.ipynb

02_regression_models_mlp.ipynb

03_new_regression_models.ipynb
```
---

## Notes

- Dataset size is very small (24 → 36 samples), so results are exploratory.

- The goal is to show how different regression approaches behave in low-data scenarios.

- Results are reproducible and models can be retrained directly from the notebooks.

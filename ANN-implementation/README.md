# Artificial Neural Network for Power Plant Energy Regression

This project demonstrates a small feed-forward artificial neural network built with PyTorch to predict electrical energy output from power plant operating conditions. It is an educational exercise in regression, data splitting, feature scaling, mini-batch training, validation-based checkpoint selection, and final model evaluation.

## Learning goals

- Prepare numeric features and a continuous regression target.
- Split data into training, validation, and held-out test sets.
- Fit feature scaling on training data only to avoid leakage.
- Build a feed-forward ANN with PyTorch and train it using mini-batches.
- Track training and validation loss and restore the best validation checkpoint.
- Evaluate predictions with MAE, RMSE, and R², then compare them with a simple mean-prediction baseline.

## Files

| File | Description |
| --- | --- |
| [`ANN_Regression.ipynb`](ANN_Regression.ipynb) | Guided end-to-end ANN regression workflow |
| [`powerplant_data.csv`](powerplant_data.csv) | 9,568 observations with four operating features and one energy output column |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Run locally

Use Python 3.10 or newer. Create and activate a virtual environment from this folder:

```bash
python -m venv .venv
```

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

Open `ANN_Regression.ipynb` and run cells from top to bottom. The notebook finds the CSV from this folder or when launched from the repository root. Training uses a fixed random seed for a repeatable split and initialization.

## Workflow

1. Inspect the dataset and identify ambient temperature (`AT`), exhaust vacuum (`V`), ambient pressure (`AP`), relative humidity (`RH`), and net energy output (`PE`).
2. Create separate training, validation, and test partitions.
3. Standardize input features using statistics learned from the training partition.
4. Train a two-hidden-layer ANN with ReLU activations and Adam optimization.
5. Use validation loss for early stopping and best-weight selection.
6. Report final test MAE, RMSE, and R², and compare against predicting the training-target mean.

## Scope

This is a learning project. Results depend on the chosen split, architecture, and training settings; a single held-out evaluation does not establish performance in a live power plant setting.

## Results from the saved run

The selected checkpoint was from epoch 114. On the held-out test set it achieved MAE 3.395, RMSE 4.272, and R-squared 0.936. A baseline that predicts the training-target mean had MAE 14.678 and RMSE 16.916. The actual-versus-predicted plot follows the perfect-prediction diagonal closely, with a few larger residuals. These are results from one split, not a guarantee for future operating conditions.

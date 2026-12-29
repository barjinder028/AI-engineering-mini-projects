# SmartCart Customer Clustering

An exploratory customer segmentation project built to practice an end-to-end unsupervised learning workflow. It prepares customer data, engineers interpretable features, compares cluster counts, and profiles the resulting customer groups.

## Learning goals

- Inspect and clean a real-world style customer dataset, including missing income values and unusual records.
- Engineer customer age, tenure, household size, and total product spending features.
- Encode categorical data and scale mixed features for distance-based clustering.
- Use the elbow curve and silhouette score to explore a useful number of clusters.
- Compare K-Means and agglomerative clustering, then interpret segments using customer and spending summaries.
- Use PCA to visualize high-dimensional customer profiles in two dimensions.

## Project files

| File | Description |
| --- | --- |
| [`assignment_code.ipynb`](assignment_code.ipynb) | Guided, reproducible notebook with the complete analysis |
| [`smartcart_customers.csv`](smartcart_customers.csv) | Customer dataset used in the analysis (2,240 rows, 22 columns) |
| [`Problem-statement.pdf`](Problem-statement.pdf) | Original project brief |
| [`requirements.txt`](requirements.txt) | Python dependencies |

## Run it locally

Use Python 3.10 or newer. From this folder, create and activate a virtual environment, then install the dependencies:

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

Open `assignment_code.ipynb` and run the cells from top to bottom. The notebook resolves the CSV path relative to its own location, so it can be launched from this folder or the repository root.

## Workflow

1. Load and inspect the data and fill missing income values with the median.
2. Engineer age, customer tenure, total spending, and number of children; group related education and household categories.
3. Remove identifier and redundant source columns, and apply documented age and income bounds to reduce the influence of extreme records.
4. Impute numeric and categorical values, one-hot encode categories, and standardize features with a scikit-learn preprocessing pipeline.
5. Explore K-Means cluster counts with inertia and silhouette scores. Fit K-Means and agglomerative clustering on the standardized features; use PCA only for visualization.
6. Compare cluster sizes and customer profiles to practice interpreting unsupervised results.

## Interpretation

Clustering is exploratory: cluster labels are arbitrary IDs, and the segments depend on feature choices and preprocessing. The notebook reports the selected cluster count and profiles the groups so the result can be assessed in context. It does not claim that the segments are objectively correct or production-ready.

In the saved run, silhouette selected **k = 2**. K-Means scored 0.2349, compared with 0.2193 for agglomerative clustering. The groups contain 56.5% and 43.5% of retained customers; their average total spending was about 166 and 1,179, respectively. The low silhouette scores and partial PCA view suggest useful exploratory differences but not sharply separated customer types. Read the profile table with the plots and treat these results as dependent on the chosen features and preprocessing.

This project is for learning and portfolio demonstration. Customer segmentation should be reviewed for data quality, privacy, fairness, and business fit before real-world use.

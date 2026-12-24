# Titanic Survival Prediction

A Python machine-learning project that predicts whether a Titanic passenger survived using passenger class, sex, age, family size, fare, and port of embarkation.

The project includes exploratory data analysis, a Logistic Regression model with an interactive passenger predictor, a Random Forest model, and a tuned Multi-Layer Perceptron (MLP) neural network. The Random Forest and MLP scripts also generate Kaggle-style submission files for the 418 passengers in the test dataset.

## Results

| Model | Evaluation | Accuracy |
| --- | --- | ---: |
| Logistic Regression | Stratified 80/20 validation split | 80.45% |
| Random Forest | 5-fold stratified cross-validation | 81.93% ± 1.58% |
| MLP neural network | 5-fold stratified cross-validation | **82.71% ± 1.54%** |

The MLP has the highest cross-validation score, but its lead over Random Forest is small and within the variation between folds. These are local validation results, not Kaggle leaderboard scores.

## Dataset

The project uses the Kaggle Titanic training and test datasets:

| File | Rows | Columns | Purpose |
| --- | ---: | ---: | --- |
| `data/titanic_train.csv` | 891 | 12 | Training data with known survival labels |
| `data/titanic_test.csv` | 418 | 11 | Passengers whose survival must be predicted |

Training columns include passenger ID, survival label, ticket class, name, sex, age, siblings/spouses aboard, parents/children aboard, ticket, fare, cabin, and port of embarkation.

In the training data:

- 342 passengers survived.
- 549 passengers did not survive.
- Overall survival rate: **38.38%**
- Female survival rate: **74.20%**
- Male survival rate: **18.89%**
- First-class survival rate: **62.96%**
- Second-class survival rate: **47.28%**
- Third-class survival rate: **24.24%**

Important missing values include 177 missing ages and 687 missing cabin values in the training set. The models in this project do not use the cabin, name, or ticket columns.

The `data/source-copies` folder contains duplicate copies of the training and test CSV files. The scripts use the copies directly inside `data`.

## Features used by the final models

The Random Forest and MLP scripts use these passenger features:

- `Pclass` — ticket class
- `Sex` — encoded as male `0`, female `1`
- `Age`
- `SibSp` — siblings/spouses aboard
- `Parch` — parents/children aboard
- `Fare`
- `Embarked` — one-hot encoded port of embarkation
- `FamilySize` — calculated as `SibSp + Parch + 1`

Missing ages and fares are filled with median values. Missing embarkation ports are filled with `S`, the most common port.

After one-hot encoding, the final models use nine input features.

## Scripts

### `titanic_survival_analysis.py`

This is the exploratory analysis and Logistic Regression script. It:

- Loads and inspects the training and test data
- Prints dataset shape, data types, missing values, and summary statistics
- Compares survival by sex, passenger class, and age group
- Displays survival charts, an age distribution chart, and a correlation heatmap
- Builds a preprocessing pipeline with median imputation, scaling, most-frequent imputation, and one-hot encoding
- Trains Logistic Regression using a stratified 80/20 split
- Prints validation accuracy, a confusion matrix, and a classification report
- Asks the user to enter passenger details and predicts whether that passenger would survive
- Displays the Logistic Regression feature coefficients

Validation result:

```text
Accuracy: 80.45%
Confusion matrix:
[[98 12]
 [23 46]]
```

### `titanic_random_forest.py`

This script:

- Cleans the training and test data with the shared `prep()` function
- One-hot encodes the embarkation port
- Evaluates a Random Forest with 300 trees using 5-fold stratified cross-validation
- Trains the final model on all 891 training passengers
- Predicts survival for the 418 test passengers
- Saves the predictions to `outputs/titanic_random_forest_submission.csv`

Cross-validation result:

```text
CV accuracy: 0.8193 (+/- 0.0158)
```

The generated submission predicts:

- 261 passengers did not survive
- 157 passengers survived

### `titanic_mlp.py`

This script uses the same cleaned features and trains a Multi-Layer Perceptron neural network.

Final tuned configuration:

```python
MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    alpha=2.0,
    max_iter=2000,
    random_state=42,
)
```

Features are standardized with `StandardScaler` before entering the neural network. The model is evaluated with 5-fold stratified cross-validation, retrained on all 891 passengers, and used to predict the test set.

Cross-validation result:

```text
Deep Learning CV accuracy: 0.8271 (+/- 0.0154)
```

Predictions are saved to:

```text
outputs/titanic_mlp_submission.csv
```

The generated submission predicts:

- 282 passengers did not survive
- 136 passengers survived

## Output files

| File | Description | Predicted survivors |
| --- | --- | ---: |
| `outputs/titanic_gender_baseline_submission.csv` | Simple gender-based baseline submission | 152 |
| `outputs/titanic_random_forest_submission.csv` | Random Forest predictions | 157 |
| `outputs/titanic_mlp_submission.csv` | MLP neural-network predictions | 136 |

Each submission contains 418 rows with `PassengerId` and `Survived` columns.

## Setup

Clone the repository and enter the project folder:

```bash
git clone https://github.com/softdevnoman/titanic-survival-prediction.git
cd titanic-survival-prediction
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Usage

Run the exploratory analysis and interactive Logistic Regression predictor:

```bash
python titanic_survival_analysis.py
```

This script displays charts and then asks for passenger class, gender, age, family information, fare, and embarkation port.

Train and evaluate the Random Forest model:

```bash
python titanic_random_forest.py
```

Train and evaluate the MLP neural network:

```bash
python titanic_mlp.py
```

The Random Forest and MLP scripts regenerate their submission files inside the `outputs` folder.

## Project structure

```text
titanic-survival-prediction/
├── data/
│   ├── titanic_train.csv
│   ├── titanic_test.csv
│   └── source-copies/
│       ├── titanic_train.csv
│       └── titanic_test.csv
├── outputs/
│   ├── titanic_gender_baseline_submission.csv
│   ├── titanic_random_forest_submission.csv
│   └── titanic_mlp_submission.csv
├── titanic_survival_analysis.py
├── titanic_random_forest.py
└── titanic_mlp.py
```

## Limitations and possible improvements

- The training dataset is small, with only 891 labelled passengers.
- Name, ticket, and cabin information are not used, even though titles, cabin decks, and ticket groups may contain useful signals.
- Missing ages are filled with a simple median. More detailed imputation by class, sex, or family group could improve the features.
- In the Random Forest and MLP scripts, median filling is performed before cross-validation. A full scikit-learn pipeline would calculate imputation values inside each training fold and provide a cleaner evaluation.
- The MLP result is only slightly better than Random Forest, so the difference should not be treated as proof that the neural network is always superior for this dataset.
- No trained model file is saved, and there is currently no API or web interface.
- The gender-baseline submission is included, but the script that generated it is not part of the repository.
- The duplicate files in `data/source-copies` are not used by the scripts.
- Future improvements could include title extraction from names, cabin-deck features, fare-per-person features, hyperparameter tuning, model ensembling, probability calibration, and a small prediction API or dashboard.

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).resolve().parent

# 1. Load data (same as Random Forest file)
train = pd.read_csv(DATA_DIR / 'data' / 'titanic_train.csv')
test = pd.read_csv(DATA_DIR / 'data' / 'titanic_test.csv')


# 2. Clean data (same prep() as before)
def prep(df):
    df = df.copy()
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())
    df['Embarked'] = df['Embarked'].fillna('S')
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
    return df[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch',
               'Fare', 'Embarked', 'FamilySize']]


X = prep(train)
y = train['Survived']
X_test = prep(test)

X = pd.get_dummies(X, columns=['Embarked'], drop_first=True)
X_test = pd.get_dummies(X_test, columns=['Embarked'], drop_first=True)
X_test = X_test.reindex(columns=X.columns, fill_value=0)

# 3. Deep learning model: neural network (MLP)
# 3. Final deep learning model (tuned: hidden=(32,16), alpha=2.0)
dl_model = Pipeline([
    ('scaler', StandardScaler()),
    ('mlp', MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation='relu',
        alpha=2.0,
        max_iter=2000,
        random_state=42,
    )),
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(dl_model, X, y, cv=cv, scoring='accuracy')
print(f"Deep Learning CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

# 4. Train on ALL 891 and predict Kaggle test set
dl_model.fit(X, y)
submission_dl = pd.DataFrame({
    'PassengerId': test['PassengerId'],
    'Survived': dl_model.predict(X_test).astype(int),
})
output_dir = DATA_DIR / 'outputs'
output_dir.mkdir(parents=True, exist_ok=True)
submission_dl.to_csv(output_dir / 'titanic_mlp_submission.csv', index=False)

print(submission_dl.shape)
print(submission_dl['Survived'].value_counts())
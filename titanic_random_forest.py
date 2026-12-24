from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

DATA_DIR = Path(__file__).resolve().parent

# 1. Load data
train = pd.read_csv(DATA_DIR / 'data' / 'titanic_train.csv')
test = pd.read_csv(DATA_DIR / 'data' / 'titanic_test.csv')


# 2. Clean data (same cleaning for train and test)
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

# One-hot encode Embarked, keep test columns identical to train
X = pd.get_dummies(X, columns=['Embarked'], drop_first=True)
X_test = pd.get_dummies(X_test, columns=['Embarked'], drop_first=True)
X_test = X_test.reindex(columns=X.columns, fill_value=0)

# 3. Check the model honestly with 5-fold cross-validation
model = RandomForestClassifier(n_estimators=300, random_state=42)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
print(f"CV accuracy: {scores.mean():.4f} (+/- {scores.std():.4f})")

# 4. Train on ALL 891 passengers and predict the Kaggle test set
model.fit(X, y)
submission = pd.DataFrame({
    'PassengerId': test['PassengerId'],
    'Survived': model.predict(X_test).astype(int),
})
output_dir = DATA_DIR / 'outputs'
output_dir.mkdir(parents=True, exist_ok=True)
submission.to_csv(output_dir / 'titanic_random_forest_submission.csv', index=False)

print(submission.shape)
print(submission['Survived'].value_counts())
print(submission.head())
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


csv_directory = Path(__file__).resolve().parent
train = pd.read_csv(csv_directory / "data" / "titanic_train.csv")
test = pd.read_csv(csv_directory / "data" / "titanic_test.csv")

print(train)
print(train.shape)
print("Data types: \n", train.dtypes)
print("Missing values: \n", train.isnull().sum())
print("Survived Pasenger: ",train["Survived"].value_counts())

avg_age = train["Age"].mean()
print(f"Average passenger Age: {avg_age:.2f}")
avg_fare = train["Fare"].mean()
print(f"Average passenger Fare: {avg_fare:.2f}")

min_age = train["Age"].min()
max_age = train["Age"].max()
print(min_age, max_age)
print(train.describe())
print(pd.crosstab(train["Sex"], train["Survived"]))
print(train.groupby("Pclass")["Survived"].sum())
print((train.groupby("Pclass")["Survived"].mean()*100).round(2))
print((pd.crosstab(train["Pclass"], train["Survived"] , normalize = "index")*100).round(2))
train["AgeGroup"] = pd.cut(train["Age"], bins=[0, 12, 18, 60, 100], labels=["Child", "Teen", "Adult", "Senior"])
print("\nSurvival rate (%) by Age Group:")
print((train.groupby("AgeGroup", observed=False)["Survived"].mean() * 100).round(2))


sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sns.countplot(data=train, x="Sex", hue="Survived", ax=axes[0], palette="Set2")
axes[0].set_title("Survival Count by Gender")
axes[0].set_xlabel("Gender")
axes[0].set_ylabel("Passenger Count")
axes[0].legend(title="Survived", labels=["No (0)", "Yes (1)"])

sns.countplot(data=train, x="Pclass", hue="Survived", ax=axes[1], palette="Set2")
axes[1].set_title("Survival Count by Passenger Class")
axes[1].set_xlabel("Passenger Class")
axes[1].set_ylabel("Passenger Count")
axes[1].legend(title="Survived", labels=["No (0)", "Yes (1)"])

sns.histplot(
    data=train,
    x="Age",
    hue="Survived",
    bins=25,
    kde=True,
    ax=axes[2],
    palette="Set2",
    element="step"
)
axes[2].set_title("Age Distribution by Survival Status")
axes[2].set_xlabel("Age (Years)")
axes[2].set_ylabel("Passenger Count")
axes[2].legend(title="Survived", labels=["Yes (1)", "No (0)"])

plt.tight_layout()
plt.show()

correlation = train.corr(numeric_only = True)
print(correlation)

plt.figure(figsize=(10, 6))
sns.heatmap(
    correlation,
    annot=True,        
    cmap="coolwarm",   
    fmt=".2f",        
    linewidths=0.5     
)

plt.title("Correlation Heatmap of Numerical Features")
plt.tight_layout()
plt.show()

features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

x = train[features]
y = train["Survived"]
numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
categorical_features = ["Sex", "Embarked"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

X_train, X_val, Y_train, Y_val = train_test_split(
    x,  y, test_size = 0.2, random_state = 42 , stratify = y
)
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

model.fit(X_train, Y_train)
predictions = model.predict(X_val)

accuracy = accuracy_score(Y_val, predictions)

print("Accuracy:", accuracy)
print("Confusion Matrix:")
print(confusion_matrix(Y_val, predictions))

print(classification_report(Y_val, predictions))

print("\n--- Titanic Survival Predictor ---")

pclass = int(input("Passenger Class (1, 2, 3): "))
sex = input("Gender (male/female): ").lower()
age = float(input("Age: "))
sibsp = int(input("Number of siblings/spouses aboard: "))
parch = int(input("Number of parents/children aboard: "))
fare = float(input("Ticket Fare: "))
embarked = input("Embarked (C, Q, S): ").upper()

new_passenger = pd.DataFrame([{
    "Pclass": pclass,
    "Sex": sex,
    "Age": age,
    "SibSp": sibsp,
    "Parch": parch,
    "Fare": fare,
    "Embarked": embarked
}])

prediction = model.predict(new_passenger)

if prediction[0] == 1:
    print("Prediction: SURVIVED! 🎉")
else:
    print("Prediction: DID NOT SURVIVE.")

# --------------------------------------------------------


# Get feature names and model coefficients
feature_names = model.named_steps["preprocessing"].get_feature_names_out()
coefficients = model.named_steps["classifier"].coef_[0]

# Create a DataFrame
coefficient_data = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

coefficient_data = coefficient_data.sort_values("Coefficient")

# Plot all feature coefficients
plt.figure(figsize=(10, 7))

sns.barplot(
    data=coefficient_data,
    x="Coefficient",
    y="Feature",
    hue="Coefficient",
    palette="coolwarm",
    legend=False
)

plt.axvline(0, color="black", linewidth=1)
plt.title("Logistic Regression - All Feature Coefficients")
plt.xlabel("Coefficient Value")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

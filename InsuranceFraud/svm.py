from sklearn.linear_model import LogisticRegression

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

df = pd.read_csv("insurance_dataset(1).csv")

y = df["FraudFound"].map({"No":0,"Yes":1})
X = df.drop(columns=["FraudFound"])


X = X.drop(columns=["PolicyNumber"], errors="ignore")


if "Age" in X.columns and "DriverRating" in X.columns:
    X["Age_DriverRating"] = X["Age"] * X["DriverRating"]

if "Deductible" in X.columns and "Age" in X.columns:
    X["Deductible_Age"] = X["Deductible"] / (X["Age"] + 1)

num_cols = X.select_dtypes(include=["int64","float64"]).columns
cat_cols = X.select_dtypes(include=["object"]).columns


numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, num_cols),
    ("cat", categorical_transformer, cat_cols)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = SVC(kernel="rbf", C=2, gamma="scale", class_weight="balanced")
pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])

pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)

print("Accuracy :", accuracy_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))
print("Recall   :", recall_score(y_test, pred))
print("F1 Score :", f1_score(y_test, pred))
print(classification_report(y_test, pred))

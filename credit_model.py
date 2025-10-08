import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# Load dataset with correct separator and strip column names
df = pd.read_csv("credit_data.csv", skiprows=1, sep='\s+')
df.columns = df.columns.str.strip()
print("Sample Data:\n", df.head())

# Encode categorical features
df = df.apply(lambda col: LabelEncoder().fit_transform(col) if col.dtypes == 'object' else col)

# Features and target
X = df.drop("target", axis=1)
y = df["target"]

# Train-test split with stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Scale numerical features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

# Train models
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name} trained successfully!")

# Evaluate models
for name, model in models.items():
    y_pred = model.predict(X_test)
    print("\n=============================")
    print(f"{name} Results:")
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_pred))

# Hyperparameter tuning for Decision Tree with cv=2 due to small dataset
param_grid = {"max_depth": [3, 5, 7, 10], "min_samples_split": [2, 5, 10]}
grid = GridSearchCV(DecisionTreeClassifier(), param_grid, cv=2, scoring="f1")
grid.fit(X_train, y_train)
print("\nBest Decision Tree Params:", grid.best_params_)

# Feature importance from Random Forest
rf = models["Random Forest"]
importances = rf.feature_importances_

plt.figure(figsize=(8,5))
plt.bar(range(len(importances)), importances)
plt.title("Feature Importance - Random Forest")
plt.xlabel("Feature Index")
plt.ylabel("Importance Score")
plt.show()

# Save the best model (Random Forest)
joblib.dump(rf, "credit_model.pkl")
print("\nModel saved as credit_model.pkl")

# ==========================================================
# AI Student Placement Prediction System
# Train Machine Learning Model
# ==========================================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# -------------------------------
# Step 1 : Read Dataset
# -------------------------------

data = pd.read_csv("placement.csv")

print("=" * 60)
print("Dataset Loaded Successfully")
print("=" * 60)
print(data.head())

# -------------------------------
# Step 2 : Dataset Information
# -------------------------------

print("\nDataset Shape")
print(data.shape)

print("\nMissing Values")
print(data.isnull().sum())

# -------------------------------
# Step 3 : Remove Salary Column
# -------------------------------
# Salary is unknown before placement -> would leak the target.

if "salary" in data.columns:
    data.drop("salary", axis=1, inplace=True)

# -------------------------------
# Step 4 : Fill Missing Values
# -------------------------------

data.ffill(inplace=True)

print("\nMissing Values After Cleaning")
print(data.isnull().sum())

# -------------------------------
# Step 5 : Label Encoding
# -------------------------------
# We keep a separate encoder per column so app.py can encode
# new user input the exact same way the model was trained on.

encoders = {}
categorical_columns = ["gender", "workex", "specialisation", "status"]

for column in categorical_columns:
    le = LabelEncoder()
    data[column] = le.fit_transform(data[column])
    encoders[column] = le

print("\nCategorical Columns Encoded Successfully")
for column, le in encoders.items():
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    print(f"  {column}: {mapping}")

# -------------------------------
# Step 6 : Features & Target
# -------------------------------

X = data.drop("status", axis=1)
y = data["status"]

print("\nFeatures Shape :", X.shape)
print("Target Shape :", y.shape)

# -------------------------------
# Step 7 : Train Test Split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("\nTraining Samples :", X_train.shape)
print("Testing Samples :", X_test.shape)

# -------------------------------
# Step 8 : Create & Train Model
# -------------------------------

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("\nModel Training Completed")

# -------------------------------
# Step 9 : Evaluate
# -------------------------------

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy")
print(round(accuracy * 100, 2), "%")

print("\nConfusion Matrix")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report")
print(classification_report(y_test, predictions))

# -------------------------------
# Step 10 : Save Model + Encoders
# -------------------------------
# Saving the encoders alongside the model means app.py never has
# to hardcode "Male -> 1" style mappings -- it just reuses these.

joblib.dump(model, "placement_model.pkl")
joblib.dump(encoders, "label_encoders.pkl")

print("\nModel Saved Successfully")
print("Files: placement_model.pkl, label_encoders.pkl")
print("=" * 60)

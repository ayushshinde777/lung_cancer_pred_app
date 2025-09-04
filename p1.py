# p1.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
data = pd.read_csv("lung_cancer.csv")  # <-- save your dataset as lung_cancer.csv

# Encode categorical variables
data["GENDER"] = data["GENDER"].map({"M": 1, "F": 0})
data["LUNG_CANCER"] = data["LUNG_CANCER"].map({"YES": 1, "NO": 0})

X = data.drop("LUNG_CANCER", axis=1)
y = data["LUNG_CANCER"]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Save model
with open("lung_cancer_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained and saved as lung_cancer_model.pkl")

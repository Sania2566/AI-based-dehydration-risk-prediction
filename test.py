import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

# Load and clean data
df = pd.read_excel("risk_filled.xlsx")
df.columns = df.columns.str.strip()
df = df.dropna(how="all")
df = df.dropna(subset=["Risk"])

# Pick only key features for user input
features = ["Temperature", "Water Intake", "Humidity"]
df = df[features + ["Risk"]]

# Add controlled noise
df["Temperature"] += np.random.normal(0, 0.5, size=len(df))
df["Water Intake"] += np.random.normal(0, 0.4, size=len(df))
df["Humidity"] += np.random.normal(0, 3, size=len(df))

# Split features and target
X = df[features]
y = df["Risk"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=30,
    max_depth=5,
    min_samples_leaf=10,
    class_weight="balanced",
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
print("Accuracy:", accuracy_score(y_test, model.predict(X_test)))
print("\nClassification Report:\n", classification_report(y_test, model.predict(X_test)))

# Feature importance
plt.figure(figsize=(8, 5))
plt.barh(features, model.feature_importances_)
plt.title("Feature Importance - Dehydration Risk")
plt.xlabel("Importance")
plt.show()

# Interactive user-friendly prediction
print("\n--- Interactive Risk Prediction ---")
while True:
    try:
        temp = float(input("Enter Temperature (°C): "))
        water = float(input("Enter Water Intake (liters): "))
        humidity = float(input("Enter Humidity (%): "))

        new_person = pd.DataFrame({
            "Temperature": [temp],
            "Water Intake": [water],
            "Humidity": [humidity],
        })

        pred = model.predict(new_person)[0]
        prob = model.predict_proba(new_person)[0]

        print(f"\nPredicted Risk Level: {pred}")
        for label, p in zip(model.classes_, prob):
            print(f"Probability of {label}: {p:.2f}")


        cont = input("\nDo you want to predict for another person? (yes/no): ").strip().lower()
        if cont != "yes":
            break

    except Exception as e:
        print("Invalid input. Please enter valid numbers.", e)

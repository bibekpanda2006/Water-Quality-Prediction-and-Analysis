
# WATER QUALITY PREDICTION AND ANALYSIS

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# 1. Create folders
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# 2. Load dataset
df = pd.read_csv("water_potability.csv")

print("Dataset loaded successfully!")
print("Shape:", df.shape)
print(df.head())

# 3. Dataset information
print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# 4. Remove duplicate rows
df = df.drop_duplicates()

# 5. Separate features and target
X = df.drop("Potability", axis=1)
y = df["Potability"]

print("\nFeatures:", list(X.columns))

# 6. Target distribution
print("\nTarget Distribution:")
print(y.value_counts())

y.value_counts().plot(kind="bar")
plt.title("Water Potability Distribution")
plt.xlabel("Potability")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/target_distribution.png")
plt.show()

# 7. Missing value visualization
df.isnull().sum().plot(kind="bar")
plt.title("Missing Values")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/missing_values.png")
plt.show()

# 8. Correlation heatmap
numeric_df = df.select_dtypes(include=np.number)
corr = numeric_df.corr()

plt.figure(figsize=(10, 7))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=90
)

plt.yticks(
    range(len(corr.columns)),
    corr.columns
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()

# 9. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 10. Create machine learning pipelines
def make_pipeline(model, scale=False):

    steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale:
        steps.append(("scaler", StandardScaler()))

    steps.append(("classifier", model))

    return Pipeline(steps)

# 11. Define models
models = {
    "Logistic Regression": make_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        scale=True
    ),

    "Decision Tree": make_pipeline(
        DecisionTreeClassifier(
            random_state=42,
            class_weight="balanced"
        )
    ),

    "Random Forest": make_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced"
        )
    )
}

# 12. Train and evaluate models
results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    # Save individual models
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{filename}_pipeline.joblib"
    )

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions
    )

    plt.title(name + " Confusion Matrix")
    plt.tight_layout()
    plt.savefig(
        f"outputs/{filename}_confusion_matrix.png"
    )
    plt.show()

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

# 13. Model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nMODEL COMPARISON")
print(results_df)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

# 14. Select best model using F1 score
best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]

joblib.dump(
    best_model,
    "models/best_water_potability_model.joblib"
)

print("\nBest Model:", best_name)

# 15. Random Forest feature importance
rf_model = models["Random Forest"]

importance = rf_model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df)

importance_df.to_csv(
    "outputs/random_forest_feature_importance.csv",
    index=False
)

importance_df.plot(
    x="Feature",
    y="Importance",
    kind="bar",
    legend=False
)

plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png")
plt.show()

# 16. Sample prediction
sample_data = X_test.iloc[[0]]

prediction = best_model.predict(sample_data)

print("\nSample Prediction:", prediction[0])

if prediction[0] == 1:
    print("Predicted Class: Potable")
else:
    print("Predicted Class: Non-potable")

# 17. Save model information
metadata = {
    "best_model": best_name,
    "features": list(X.columns),
    "target": "Potability",
    "random_state": 42
}

with open("models/model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("\nAll models and outputs saved successfully!")

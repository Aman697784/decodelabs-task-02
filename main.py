import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# 1. Create output folder
os.makedirs("outputs", exist_ok=True)

# 2. Load Iris dataset
iris = load_iris(as_frame=True)

X = iris.data
y = iris.target

print("\n===== IRIS DATASET =====")
print("Dataset shape:", X.shape)
print("\nFirst 5 records:")
print(X.head())

print("\nFlower categories:")
print(iris.target_names)

# 3. Split dataset: 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Create machine learning pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])

# 5. Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Evaluate model
accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL EVALUATION =====")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

# 8. Generate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

disp.plot(cmap="Blues")
plt.title("Iris Classification - Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# 9. Save trained model
joblib.dump(model, "outputs/iris_model.pkl")

print("\nModel saved successfully!")

# 10. Predict a new flower
print("\n===== NEW FLOWER PREDICTION =====")

sample = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
    columns=X.columns
)

prediction = model.predict(sample)[0]
probabilities = model.predict_proba(sample)[0]

print("Input measurements:", sample.iloc[0].to_numpy())
print("Predicted flower:", iris.target_names[prediction])

print("\nPrediction probabilities:")
for name, probability in zip(
    iris.target_names, probabilities
):
    print(name, ":", round(probability * 100, 2), "%")
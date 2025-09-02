# Importing necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, 
    ConfusionMatrixDisplay, roc_curve, auc
)
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
import numpy as np

# --- Data Loading and Preprocessing ---
try:
    df = pd.read_csv('blood.csv')
    print("Dataset loaded successfully. First 5 rows:")
    print(df.head())
    print("\nDataset Info:")
    df.info()
except FileNotFoundError:
    print("Error: 'blood.csv' not found. Please ensure the CSV file is in the correct path.")
    exit()

# Encode categorical features using LabelEncoder
label_encoders = {}
for column in df.columns:
    if df[column].dtype == 'object':
        print(f"Encoding categorical column: {column}")
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# --- Feature and Target Definition ---
target_column_name = df.columns[-1]  # Assume last column is target
X = df.drop(target_column_name, axis=1)
y = df[target_column_name]

# --- Re-encode target to 0 and 1 if it's not already
unique_labels = sorted(y.unique())
if len(unique_labels) != 2:
    print("Error: ROC curve and binary classification require exactly two unique target classes.")
    exit()

# Store original labels for display purposes
label_map = {unique_labels[0]: 0, unique_labels[1]: 1}
inverse_label_map = {v: k for k, v in label_map.items()}
y = y.map(label_map)

# Class names for confusion matrix display
class_names = [str(inverse_label_map[0]), str(inverse_label_map[1])]

# --- Train-Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# --- Model Training ---
print("\nTraining Logistic Regression Model...")
model = LogisticRegression(solver='liblinear', max_iter=200, random_state=42)
model.fit(X_train, y_train)
print("Model training complete.")

# --- Model Prediction and Evaluation ---
y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Accuracy
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# Classification Report
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=class_names))

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:\n", cm)

plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix for Logistic Regression")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
plt.show()

# --- ROC Curve ---
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

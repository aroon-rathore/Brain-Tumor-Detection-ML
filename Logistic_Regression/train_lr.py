# train_lr.py
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib
from feature_extraction import extract_features_labels

TRAIN_DIR = "dataset/Training"
TEST_DIR = "dataset/Testing"

# Extract features
X_train, y_train = extract_features_labels(TRAIN_DIR)
X_test, y_test = extract_features_labels(TEST_DIR)

# Train Logistic Regression
lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train, y_train)

# Evaluate
y_pred = lr_model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save the trained model
import os
if not os.path.exists("models"):
    os.makedirs("models")
joblib.dump(lr_model, "models/logistic_model.pkl")
print("Model saved successfully!")

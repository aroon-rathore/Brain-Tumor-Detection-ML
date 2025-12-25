import utils
import joblib
from sklearn.metrics import classification_report, accuracy_score

TEST_PATH = "dataset/Testing"

print("Loading test data...")
X_test, y_test = utils.load_data(TEST_PATH)

print("Loading trained model...")
model = joblib.load("model_dt.pkl")

print("Predicting...")
pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)
print(f"Test Accuracy: {acc*100:.2f}%")

print("Classification Report:")
print(classification_report(y_test, pred))

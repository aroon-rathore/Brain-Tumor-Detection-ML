from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import utils

TRAIN_PATH = "dataset/Training"

print("Loading training data...")
X, y = utils.load_data(TRAIN_PATH)

print("Splitting dataset...")
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training Decision Tree Classifier...")
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=None,
    splitter="best",
    random_state=42
)
model.fit(X_train, y_train)

print("Validating model...")
pred = model.predict(X_val)
acc = accuracy_score(y_val, pred)

print(f"Validation Accuracy: {acc*100:.2f}%")

print("Saving model...")
joblib.dump(model, "model_dt.pkl")

print("Training complete!")

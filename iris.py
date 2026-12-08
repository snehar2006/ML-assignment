import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load Dataset
# -----------------------------
iris = load_iris()

X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# -----------------------------
# Step 2: Split Dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -----------------------------
# Step 3: ID3 Classifier
# -----------------------------
id3 = DecisionTreeClassifier(criterion="entropy", random_state=42)
id3.fit(X_train, y_train)

y_pred_id3 = id3.predict(X_test)

# -----------------------------
# Step 4: CART Classifier
# -----------------------------
cart = DecisionTreeClassifier(criterion="gini", random_state=42)
cart.fit(X_train, y_train)

y_pred_cart = cart.predict(X_test)

# -----------------------------
# Step 5: Evaluation Function
# -----------------------------
def evaluate_model(name, y_test, y_pred):
    print("\n" + "="*50)
    print(f"{name} Performance")
    print("="*50)

    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred,
                                target_names=iris.target_names))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# Evaluate both models
evaluate_model("ID3 (Entropy)", y_test, y_pred_id3)
evaluate_model("CART (Gini)", y_test, y_pred_cart)

# -----------------------------
# Step 6: Visualize ID3 Tree
# -----------------------------
plt.figure(figsize=(12,6))
plot_tree(id3,
          feature_names=iris.feature_names,
          class_names=iris.target_names,
          filled=True)
plt.title("ID3 Decision Tree")
plt.show()

# -----------------------------
# Step 7: Visualize CART Tree
# -----------------------------
plt.figure(figsize=(12,6))
plot_tree(cart,
          feature_names=iris.feature_names,
          class_names=iris.target_names,
          filled=True)
plt.title("CART Decision Tree")
plt.show()

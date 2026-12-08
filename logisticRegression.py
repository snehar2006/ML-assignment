import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

# Step 1: Create a binary classification dataset
X = np.array([
    [1, 2],
    [2, 3],
    [2, 1],
    [3, 2],
    [3, 3],
    [4, 4],
    [5, 5],
    [5, 6],
    [6, 5],
    [7, 7],
    [8, 8],
    [8, 6]
])

# Class labels
# 0 = Class A
# 1 = Class B
y = np.array([
    0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1
])

# Step 2: Create Logistic Regression model
model = LogisticRegression()

# Step 3: Train the model
model.fit(X, y)

# Step 4: Make predictions
y_pred = model.predict(X)

# Step 5: Display results
print("Predicted Classes:")
print(y_pred)

print("\nModel Coefficients:")
print(model.coef_)

print("\nIntercept:")
print(model.intercept_)

print("\nAccuracy:")
print(model.score(X, y))

# Step 6: Create a grid for plotting decision boundary
x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

# Step 7: Predict class for every point in the grid
Z = model.predict(
    np.c_[xx.ravel(), yy.ravel()]
)

Z = Z.reshape(xx.shape)

# Step 8: Plot decision boundary
plt.contourf(xx, yy, Z, alpha=0.3)

# Plot the original data points
plt.scatter(
    X[y == 0, 0],
    X[y == 0, 1],
    label="Class 0"
)

plt.scatter(
    X[y == 1, 0],
    X[y == 1, 1],
    label="Class 1"
)

# Labels and title
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Logistic Regression Decision Boundary")
plt.legend()
plt.grid(True)

# Display graph
plt.show()

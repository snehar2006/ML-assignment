import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
# X = Study Hours
# Y = Exam Marks

X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)
Y = np.array([35, 40, 50, 55, 60, 65, 70, 78, 85, 90])

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X, Y)

# Predict values
Y_pred = model.predict(X)

# Display model parameters
print("Slope (Coefficient):", model.coef_[0])
print("Intercept:", model.intercept_)
print("R² Score:", model.score(X, Y))

# Visualize the data and regression line
plt.scatter(X, Y, color='blue', label='Actual Data')
plt.plot(X, Y_pred, color='red', label='Regression Line')

plt.xlabel("Study Hours")
plt.ylabel("Exam Marks")
plt.title("Linear Regression")
plt.legend()
plt.grid(True)

plt.show()

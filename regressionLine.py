import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression #Imports the Pandas library.

# Sample Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8],
    'Score': [15, 25, 35, 45, 55, 65, 75, 85]
}

df = pd.DataFrame(data)
#Converts the dictionary into a Pandas DataFrame.
# Independent and Dependent variables
X = df[['Hours']]
y = df['Score']

# Create Linear Regression model
model = LinearRegression()
model.fit(X, y)

# Predict values
predicted = model.predict(X)

# Print equation
print("Slope (m):", model.coef_[0])
print("Intercept (c):", model.intercept_)
print(f"Regression Equation: y = {model.coef_[0]:.2f}x + {model.intercept_:.2f}")
#coef_ stores the slope of the regression line.

# Visualization
plt.figure(figsize=(7,5))
plt.scatter(X, y, label='Actual Data')
plt.plot(X, predicted, linewidth=2, label='Regression Line')

plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Linear Regression")
plt.legend()
plt.grid(True)

plt.show()


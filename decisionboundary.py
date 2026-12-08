import numpy as np
import matplotlib.pyplot as plt #Imports Matplotlib for plotting graphs.

#plt is used to draw scatter plots and decision boundaries.

from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
#Imports Matplotlib for plotting graphs.

# Create a binary classification dataset
X, y = make_classification(n_samples=100,
                           n_features=2,
                           n_redundant=0,
                           n_clusters_per_class=1,
                           random_state=42) #This creates a dataset with:

#n_samples=100 → 100 data points

#n_features=2 → Two input features

#n_redundant=0 → No unnecessary features

#n_clusters_per_class=1 → One cluster for each class

#random_state=42 → Produces the same dataset every time

# Create Logistic Regression model
model = LogisticRegression()

# Train the model
model.fit(X, y)  #Trains the model.

#It learns the best decision boundary that separates the two classes.

# Create mesh grid for decision boundary
x_min, x_max = X[:,0].min()-1, X[:,0].max()+1
y_min, y_max = X[:,1].min()-1, X[:,1].max()+1

xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                     np.arange(y_min, y_max, 0.02))

# Predict for every grid point
Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.figure(figsize=(8,6))
plt.contourf(xx, yy, Z, alpha=0.3)

# Plot actual data
plt.scatter(X[:,0], X[:,1], c=y, edgecolors='k')

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Logistic Regression Decision Boundary")

plt.show()






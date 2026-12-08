import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import SVC

# Two linearly separable classes. Replace X and y with your own data.
X = np.array([
    [1.0, 1.0], [1.5, 2.0], [2.2, 1.4], [2.0, 2.5], [2.8, 2.0],
    [4.5, 4.0], [5.0, 4.5], [5.5, 3.8], [6.0, 5.0], [4.8, 5.2],
], dtype=float)
y = np.array([0] * 5 + [1] * 5)

if X.ndim != 2 or X.shape[1] != 2 or len(y) != len(X):
    raise ValueError("X must have two features per row and one label per row")

# A large C approximates the hard-margin solution on separable data.
model = SVC(kernel="linear", C=1_000_000)
model.fit(X, y)
accuracy = model.score(X, y)
w = model.coef_[0]
margin_width = 2 / np.linalg.norm(w)
print(f"Training accuracy: {accuracy:.2%}")
print(f"Support vectors:\n{model.support_vectors_}")
print(f"Distance between margins: {margin_width:.3f}")

x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                     np.linspace(y_min, y_max, 400))
Z = model.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(8, 6))
for label, color in [(0, "tab:blue"), (1, "tab:orange")]:
    group = X[y == label]
    ax.scatter(group[:, 0], group[:, 1], s=90, c=color,
               label=f"Class {label}", edgecolors="black")
contours = ax.contour(xx, yy, Z, levels=[-1, 0, 1],
                      colors="black", linestyles=["--", "-", "--"],
                      linewidths=[1.5, 2.2, 1.5])
ax.clabel(contours, fmt={-1: "Margin -1", 0: "Boundary", 1: "Margin +1"},
         fontsize=9)
ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1],
           s=250, facecolors="none", edgecolors="red", linewidths=2,
           label="Support vectors")
ax.set(xlim=(x_min, x_max), ylim=(y_min, y_max), xlabel="Feature 1",
       ylabel="Feature 2", title="Linear SVM: decision boundary and margins")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("svm_linear_margin.png", dpi=150)
plt.show()


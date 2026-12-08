import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Replace these coordinates with your own (x, y) points if needed.
points = np.array([
    [1.0, 1.0], [1.2, 1.5], [1.8, 1.2], [2.1, 1.8], [1.5, 2.0],
    [5.0, 5.0], [5.5, 5.2], [6.0, 5.0], [5.8, 5.8], [5.1, 6.0],
    [9.0, 1.0], [9.5, 1.5], [10.0, 1.2], [9.8, 2.0], [8.9, 2.1],
], dtype=float)

k = 3
model = KMeans(n_clusters=k, random_state=42, n_init=10)
labels = model.fit_predict(points)

print("Point assignments:")
for point, label in zip(points, labels):
    print(f"({point[0]:.1f}, {point[1]:.1f}) -> Cluster {label + 1}")

print("\nCentroids:")
for i, center in enumerate(model.cluster_centers_, start=1):
    print(f"Cluster {i}: ({center[0]:.2f}, {center[1]:.2f})")

print(f"\nInertia (within-cluster sum of squares): {model.inertia_:.3f}")
print(f"Silhouette score (higher is better): {silhouette_score(points, labels):.3f}")
print(f"Davies-Bouldin index (lower is better): {davies_bouldin_score(points, labels):.3f}")

fig, ax = plt.subplots(figsize=(8, 6))
for i in range(k):
    group = points[labels == i]
    ax.scatter(group[:, 0], group[:, 1], s=75, label=f"Cluster {i + 1}")

ax.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
           c="black", marker="X", s=250, label="Centroids")
ax.set(title="K-means clustering of 2D points", xlabel="X", ylabel="Y")
ax.legend()
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("kmeans_clusters.png", dpi=150)
plt.show()

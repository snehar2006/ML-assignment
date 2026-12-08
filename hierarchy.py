import matplotlib.pyplot as plt
import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score

# Replace with your own [x, y] points.
points = np.array([
    [1.0, 1.0], [1.5, 2.0], [2.0, 1.5], [1.2, 1.8], [2.2, 2.0],
    [7.0, 7.0], [8.0, 7.5], [7.5, 8.0], [8.2, 8.2], [7.2, 8.3],
    [1.0, 8.0], [2.0, 8.5], [1.5, 7.2], [2.3, 7.8], [1.2, 9.0],
], dtype=float)

n_clusters = 3
if points.ndim != 2 or points.shape[1] != 2:
    raise ValueError("points must have exactly two coordinates per row")
if not 2 <= n_clusters < len(points):
    raise ValueError("n_clusters must be between 2 and the number of points minus 1")

# Ward linkage merges groups to minimize within-cluster variance.
model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
labels = model.fit_predict(points)

print("Point -> Cluster")
for point, label in zip(points, labels):
    print(f"{point.tolist()} -> {label + 1}")
print(f"\nSilhouette score (higher is better): {silhouette_score(points, labels):.3f}")
print(f"Davies-Bouldin index (lower is better): {davies_bouldin_score(points, labels):.3f}")
print("Cluster sizes:", [int(np.sum(labels == i)) for i in range(n_clusters)])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
linkage_matrix = linkage(points, method="ward", metric="euclidean")
dendrogram(linkage_matrix, ax=axes[0], labels=[str(i + 1) for i in range(len(points))])
axes[0].set(title="Hierarchical clustering dendrogram", xlabel="Point number",
            ylabel="Ward linkage distance")

for i in range(n_clusters):
    cluster_points = points[labels == i]
    axes[1].scatter(cluster_points[:, 0], cluster_points[:, 1], s=75,
                    label=f"Cluster {i + 1} (n={len(cluster_points)})")
    for point in cluster_points:
        index = np.where(np.all(points == point, axis=1))[0][0]
        axes[1].annotate(str(index + 1), point, xytext=(5, 5),
                         textcoords="offset points", fontsize=8)
axes[1].set(title="Agglomerative clusters (Ward linkage)",
            xlabel="X coordinate", ylabel="Y coordinate")
axes[1].grid(alpha=0.3)
axes[1].legend()
fig.tight_layout()
fig.savefig("hierarchical_clusters.png", dpi=150)
plt.show()

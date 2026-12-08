import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

# Replace these [x, y] rows with your own point dataset.
points = np.array([
    [1.0, 1.0], [1.5, 2.0], [2.0, 1.5], [1.2, 1.8], [2.2, 2.0],
    [7.0, 7.0], [8.0, 7.5], [7.5, 8.0], [8.2, 8.2], [7.2, 8.3],
    [1.0, 8.0], [2.0, 8.5], [1.5, 7.2], [2.3, 7.8], [1.2, 9.0],
    [4.5, 4.5], [9.5, 1.5],  # Isolated points expected to be noise
], dtype=float)

if points.ndim != 2 or points.shape[1] != 2:
    raise ValueError("points must have two coordinates per row")

# eps: neighborhood radius; min_samples: points required for a core point.
eps = 1.3
min_samples = 3
model = DBSCAN(eps=eps, min_samples=min_samples)
labels = model.fit_predict(points)  # Noise receives label -1.
cluster_ids = sorted(set(labels) - {-1})
noise_count = int(np.sum(labels == -1))

print("Point -> Cluster")
for point, label in zip(points, labels):
    print(f"{point.tolist()} -> {'Noise' if label == -1 else f'Cluster {label + 1}'}")
print(f"\nClusters found: {len(cluster_ids)}")
print(f"Noise points: {noise_count}")

# Exclude noise when evaluating how well the discovered clusters separate.
clustered = labels != -1
if len(cluster_ids) >= 2 and clustered.sum() > len(cluster_ids):
    score = silhouette_score(points[clustered], labels[clustered])
    print(f"Silhouette score (excluding noise; higher is better): {score:.3f}")
else:
    print("Silhouette score unavailable: at least two non-noise clusters are needed.")

fig, ax = plt.subplots(figsize=(8, 6))
for label in cluster_ids:
    group = points[labels == label]
    ax.scatter(group[:, 0], group[:, 1], s=85, label=f"Cluster {label + 1}")
if noise_count:
    noise = points[labels == -1]
    ax.scatter(noise[:, 0], noise[:, 1], s=110, marker="x", c="black",
               linewidths=2, label="Noise")
for index, point in enumerate(points, start=1):
    ax.annotate(str(index), point, xytext=(5, 5), textcoords="offset points", fontsize=8)
ax.set(title=f"DBSCAN clustering (eps={eps}, min_samples={min_samples})",
       xlabel="X coordinate", ylabel="Y coordinate")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("dbscan_clusters.png", dpi=150)
plt.show()


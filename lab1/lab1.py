import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import cdist

def kmeans_det(X, k=3, max_iter=300, tol=1e-4, seed=42):
    np.random.seed(seed)
    centroids = X[np.random.choice(len(X), k, replace=False)]
    for i in range(max_iter):
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        my_labels = np.argmin(distances, axis=1)
        new_centroids = np.array([X[my_labels == i].mean(axis=0) for i in range(k)])

        if np.max(np.linalg.norm(new_centroids - centroids, axis=1)) < tol:
            break
        centroids = new_centroids
    inertia = np.sum((X - new_centroids[my_labels]) ** 2)
    return my_labels, centroids, inertia

def clustering(X, bandwidth=2.5, max_iter=30, tol=1e-3):
    shifted_X = X.copy()
    for _ in range(max_iter):
        dists_sq = cdist(shifted_X, shifted_X, metric='sqeuclidean')
        weights = np.exp(-dists_sq / (2 * (bandwidth ** 2)))
        new_X = np.dot(weights, shifted_X) / weights.sum(axis=1, keepdims=True)

        if np.max(np.linalg.norm(new_X - shifted_X, axis=1)) < tol:
            shifted_X = new_X
            break
        shifted_X = new_X
    final_dists = cdist(shifted_X, shifted_X, metric='euclidean')
    visited = np.zeros(len(X), dtype=bool)
    labels = np.full(len(X), -1, dtype=int)
    cluster_id = 0
    for i in range(len(X)):
        if not visited[i]:
            members = np.where(final_dists[i] < 0.5)[0]
            visited[members] = True
            labels[members] = cluster_id
            cluster_id += 1
    return labels, shifted_X, cluster_id

clean_f = pd.read_csv("city.csv").dropna(subset=['geo_lat', 'geo_lon'])
n_user = int(input(f"Количество городов для кластеризации (всего {len(clean_f)}) - "))
X = clean_f.sample(n=n_user, random_state=42)[['geo_lon', 'geo_lat']].to_numpy()
my_inertias = []
k_range = range(1, 21)
t_elbow = time.perf_counter()


for k in k_range:
    _, _, ink = kmeans_det(X, k=k)
    my_inertias.append(ink)

p0 = np.array([k_range[0], my_inertias[0]])
pm = np.array([k_range[-1], my_inertias[-1]])
line_v = pm - p0
point_v = np.column_stack([k_range, my_inertias]) - p0
dis = np.abs(np.cross(line_v, point_v)) / np.linalg.norm(line_v)
opt_k = k_range[np.argmax(dis)]

elbow_time = time.perf_counter() - t_elbow
print(f"Оптимальное число кластеров по методу локтя: k = {opt_k} (время подбора: {elbow_time:.5f} сек)")

plt.figure(figsize=(7, 4))
plt.plot(k_range, my_inertias, 'bo-', linewidth=2, label='Инерция (WCSS)')
plt.axvline(x=opt_k, color='red', linestyle='--', label=f'Локоть (k={opt_k})')
plt.title("Метод локтя для выбора k")
plt.xlabel("Число кластеров k")
plt.ylabel("Инерция")
plt.xticks(k_range)
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.show()

start_t = time.perf_counter()
my_labels, centroids, inertia = kmeans_det(X, k=opt_k)
myKmeans_t = time.perf_counter() - start_t

t0 = time.perf_counter()
sk_model = KMeans(n_clusters=opt_k, init='random', n_init=1, random_state=42).fit(X)
sk_time = time.perf_counter() - t0

print("\n" + "=" * 47)
print(f"{'Метрика':<20} | {'Ручной метод':<11} | {'Scikit-learn':<11}")
print("=" * 47)
print(f"{'Время (сек)':<20} | {myKmeans_t:<11.5f} | {sk_time:<11.5f}")
print(f"{'Инерция (WCSS)':<20} | {inertia:<11.1f} | {sk_model.inertia_:<11.1f}")
print(f"{'Silhouette Score':<20} | {silhouette_score(X, my_labels):<11.3f} | {silhouette_score(X, sk_model.labels_):<11.3f}")
print("=" * 47)

plt.figure(figsize=(9, 5))
plt.scatter(X[:, 0], X[:, 1], c=my_labels, cmap='tab10', s=70, edgecolors='k')
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, label='Центроиды')
plt.title("Кластеризация городов методом k-средних")
plt.xlabel("Долгота (°E)")
plt.ylabel("Широта (°N)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()

t3 = time.perf_counter()
labels_drift, attractors, found_k = clustering(X, bandwidth=2.2)
clu_time = time.perf_counter() - t3

total_kmeans_t = elbow_time + myKmeans_t
print("\n" + "=" * 47)
print(f"Городов проанализировано:               {len(X)}")
print(f"k-средних (1 запуск, k={opt_k}):             {myKmeans_t:.5f} сек")
print(f"k-средних (полный цикл с локтем):       {total_kmeans_t:.5f} сек")
print(f"Авторский метод (k={found_k}, без перебора): {clu_time:.5f} сек")
print("=" * 47)

plt.figure(figsize=(11, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels_drift, cmap='turbo', s=35, edgecolors='k', linewidth=0.5, alpha=0.8)
unique_attractors = np.unique(np.round(attractors, 1), axis=0)
plt.scatter(unique_attractors[:, 0], unique_attractors[:, 1], c='red', marker='+', s=100, label='Аттракторы')
plt.title(f"Количество кластеров (k={found_k})")
plt.xlabel("Долгота (°E)")
plt.ylabel("Широта (°N)")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.4)
plt.tight_layout()
plt.show()
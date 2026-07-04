import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA

def find_optimal_k(scaled_data, max_k=10):
    """
    Computes KMeans inertias and silhouette scores for k in range 2 to max_k.
    Automatically determines the optimal number of clusters using the maximum Silhouette Score.
    
    Returns:
        k_values (list): Range of k values.
        inertias (list): Within-cluster sum of squares (Inertia).
        sil_scores (list): Silhouette scores.
        optimal_k (int): K value that maximizes Silhouette Score.
    """
    k_values = list(range(2, max_k + 1))
    inertias = []
    sil_scores = []
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        labels = kmeans.fit_predict(scaled_data)
        
        inertias.append(kmeans.inertia_)
        sil_scores.append(silhouette_score(scaled_data, labels))
        
    # Auto-detect optimal K (highest silhouette score)
    best_idx = np.argmax(sil_scores)
    optimal_k = k_values[best_idx]
    
    print(f"Optimal cluster count automatically selected based on Silhouette Score: k={optimal_k} (score: {sil_scores[best_idx]:.4f})")
    
    return k_values, inertias, sil_scores, optimal_k

def fit_kmeans(scaled_data, n_clusters):
    """
    Fits K-Means clustering model.
    Returns:
        kmeans (KMeans): Fitted KMeans object.
        labels (np.ndarray): Cluster labels.
    """
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_data)
    print(f"K-Means clustering completed with {n_clusters} clusters.")
    return kmeans, labels

def fit_dbscan(scaled_data, eps=0.5, min_samples=5):
    """
    Fits DBSCAN clustering model.
    Returns:
        dbscan (DBSCAN): Fitted DBSCAN object.
        labels (np.ndarray): Cluster labels (noise is marked as -1).
    """
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(scaled_data)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = list(labels).count(-1)
    print(f"DBSCAN clustering completed. Detected {n_clusters} clusters and {n_noise} noise points.")
    return dbscan, labels

def fit_hierarchical(scaled_data, n_clusters=5, linkage='ward'):
    """
    Fits Hierarchical (Agglomerative) clustering model.
    Returns:
        agg (AgglomerativeClustering): Fitted agglomerative model.
        labels (np.ndarray): Cluster labels.
    """
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = agg.fit_predict(scaled_data)
    print(f"Hierarchical Clustering completed with {n_clusters} clusters using linkage='{linkage}'.")
    return agg, labels

def apply_pca(scaled_data, n_components=2):
    """
    Applies Principal Component Analysis (PCA) to reduce dimensionality of scaled data.
    Returns:
        pca_data (np.ndarray): Transformed data.
        pca (PCA): Fitted PCA object.
    """
    pca = PCA(n_components=n_components, random_state=42)
    pca_data = pca.fit_transform(scaled_data)
    explained_var = pca.explained_variance_ratio_
    print(f"PCA completed. Explained variance ratio for first {n_components} components: {explained_var}")
    return pca_data, pca

def evaluate_clustering_metrics(scaled_data, labels):
    """
    Evaluates clustering quality using various metrics:
    - Silhouette Score (closer to 1 is better, measures cluster cohesion and separation)
    - Davies-Bouldin Index (lower is better, measures average similarity between clusters)
    - Calinski-Harabasz Index (higher is better, measures ratio of between-cluster to within-cluster variance)
    
    If labels contain only 1 cluster or only noise, returns default negative values.
    """
    unique_labels = set(labels)
    # Check if we have valid clustering labels (excluding case where all points are marked noise -1, or only one cluster exists)
    n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
    
    if n_clusters < 2:
        return {
            "silhouette": -1.0,
            "davies_bouldin": -1.0,
            "calinski_harabasz": -1.0
        }
        
    sil = silhouette_score(scaled_data, labels)
    db = davies_bouldin_score(scaled_data, labels)
    ch = calinski_harabasz_score(scaled_data, labels)
    
    return {
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch
    }

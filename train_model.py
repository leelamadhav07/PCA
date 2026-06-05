import pandas as pd

from sklearn.datasets import load_iris

from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA

# -----------------------------
# LOAD DATASET
# -----------------------------

iris = load_iris()

X = iris.data

# -----------------------------
# SCALING
# -----------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# PCA
# -----------------------------

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

# -----------------------------
# OUTPUT
# -----------------------------

print("Original Shape:", X.shape)

print("Reduced Shape:", X_pca.shape)

print("Explained Variance Ratio:")

print(pca.explained_variance_ratio_)

import streamlit as st

import pandas as pd

import matplotlib.pyplot as plt

from sklearn.datasets import load_iris

from sklearn.preprocessing import StandardScaler

from sklearn.decomposition import PCA

# -----------------------------
# LOAD DATA
# -----------------------------

iris = load_iris()

X = iris.data

# -----------------------------
# SCALING
# -----------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# -----------------------------
# PAGE
# -----------------------------

st.title("Principal Component Analysis")

st.write("Dimensionality Reduction using PCA")

# -----------------------------
# COMPONENT SELECTION
# -----------------------------

n_components = st.slider("Select Components", 1, 4, 2)

# -----------------------------
# PCA
# -----------------------------

pca = PCA(n_components=n_components)

X_pca = pca.fit_transform(X_scaled)

# -----------------------------
# EXPLAINED VARIANCE
# -----------------------------

st.subheader("Explained Variance Ratio")

st.write(pca.explained_variance_ratio_)

# -----------------------------
# VISUALIZATION
# -----------------------------

if n_components >= 2:
    fig, ax = plt.subplots()

    ax.scatter(X_pca[:, 0], X_pca[:, 1])

    ax.set_xlabel("PC1")

    ax.set_ylabel("PC2")

    ax.set_title("PCA Projection")

    st.pyplot(fig)

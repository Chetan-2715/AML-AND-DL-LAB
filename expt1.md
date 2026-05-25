# Lab 1: Implementing K-means Clustering

## Aim
To Study of Implementation of K-means Clustering Algorithm.

## Short Explanation
k-means clustering is a method of vector quantization that partitions $n$ observations into $k$ clusters. Each observation belongs to the cluster with the nearest mean (cluster center or centroid), which serves as a prototype of the cluster. The algorithm minimizes within-cluster variances (squared Euclidean distances).

---

## Jupyter Notebook Cells

### Cell 1: Load Dataset and Imports
```python
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Load the Iris dataset
iris = load_iris()
X = iris.data
```

### Cell 2: Instantiate and Fit KMeans Model
```python
# Instantiate the K-means clustering model with 3 clusters
kmeans = KMeans(n_clusters=3, random_state=42)

# Fit the model to the data
kmeans.fit(X)
```

### Cell 3: Cluster Assignments and Visualization
```python
# Get the cluster assignments for each data point
labels = kmeans.labels_

# Visualize the clusters (assuming we can plot two features at a time for simplicity)
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis')
plt.title('K-means Clustering on Iris Dataset')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()
```

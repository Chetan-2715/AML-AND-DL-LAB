# Lab 2: Implementing Hierarchical Clustering

## Aim
Study of Implementation of Hierarchical Clustering Algorithm.

## Short Explanation
Hierarchical clustering is a method used for grouping similar data points into clusters, forming a hierarchy or tree-like structure known as a dendrogram. It does not require the number of clusters to be specified beforehand. It can be agglomerative (bottom-up, where clusters are merged iteratively) or divisive (top-down, where clusters are recursively split).

---

## Jupyter Notebook Cells

### Cell 1: Load Dataset and Imports
```python
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt

# Load the Iris dataset
iris = load_iris()
X = iris.data
```

### Cell 2: Instantiate and Fit Agglomerative Clustering
```python
# Instantiate the Agglomerative Hierarchical Clustering model with 3 clusters
agg_cluster = AgglomerativeClustering(n_clusters=3)

# Fit the model to the data
agg_labels = agg_cluster.fit_predict(X)
```

### Cell 3: Dendrogram Visualization
```python
# Visualize the dendrogram
linkage_matrix = linkage(X, method='ward') # Ward linkage is used to minimize variance within clusters
dendrogram(linkage_matrix)
plt.title('Hierarchical Clustering Dendrogram')
plt.xlabel('Sample Index')
plt.ylabel('Distance')
plt.show()
```

### Cell 4: Scatter Plot Visualization
```python
# Visualize the clusters (assuming we can plot two features at a time for simplicity)
plt.scatter(X[:, 0], X[:, 1], c=agg_labels, cmap='viridis')
plt.title('Hierarchical Clustering on Iris Dataset')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.show()
```

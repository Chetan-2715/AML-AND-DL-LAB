# Lab 7: Boosting

## Aim
To Study Boosting - Cross Validation, AdaBoost Algorithm implementation.

## Short Explanation
* **Cross-Validation:** A model validation technique for assessing how the results of a statistical analysis will generalize to an independent dataset. It splits the dataset into folds to evaluate performance robustly.
* **AdaBoost (Adaptive Boosting):** An ensemble learning method that combines multiple weak classifiers (usually decision trees of depth 1) to build a strong classifier by adjusting sample weights based on classification errors in each iteration.

---

## Jupyter Notebook Cells

### Cell 1: Cross Validation
```python
from sklearn.model_selection import cross_val_score, KFold
from sklearn.ensemble import RandomForestClassifier
import numpy as np

# Example with Random Forest Classifier and k-fold cross-validation
X, y = ... # Your feature matrix X and target vector y

# Create a Random Forest Classifier
rf_classifier = RandomForestClassifier()

# Perform k-fold cross-validation
kf = KFold(n_splits=5, shuffle=True, random_state=42)
cross_val_scores = cross_val_score(rf_classifier, X, y, cv=kf)

# Display cross-validation scores
print("Cross-Validation Scores:", cross_val_scores)
print("Mean Cross-Validation Score:", np.mean(cross_val_scores))
```

### Cell 2: AdaBoost Classifier
```python
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Example with AdaBoost Classifier
X, y = ... # Your feature matrix X and target vector y

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a base weak learner (e.g., Decision Tree)
base_classifier = DecisionTreeClassifier(max_depth=1)

# Create an AdaBoost Classifier
adaboost_classifier = AdaBoostClassifier(base_classifier, n_estimators=50, random_state=42)

# Train the AdaBoost Classifier
adaboost_classifier.fit(X_train, y_train)

# Make predictions on the test set
y_pred = adaboost_classifier.predict(X_test)

# Evaluate the accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
```

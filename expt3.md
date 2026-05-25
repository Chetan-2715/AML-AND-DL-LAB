# Lab 3: Implementation of Apriori Algorithm

## Aim
Study of Implementation of Apriori Algorithm.

## Short Explanation
The Apriori algorithm is used for frequent itemset mining and association rule learning over relational databases. It utilizes a bottom-up approach, where frequent subsets are extended one item at a time (a step known as candidate generation), and groups of candidates are tested against the data. It uses the "join" and "prune" steps iteratively to reduce the search space based on support threshold.

---

## Jupyter Notebook Cells

### Cell 1: Load Dataset and Imports
```python
# Install mlxtend library if not already installed
# !pip install mlxtend

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Sample dataset (list of transactions)
dataset = [['Milk', 'Bread', 'Eggs'],
 ['Milk', 'Apple', 'Eggs', 'Cheese'],
 ['Bread', 'Apple', 'Cheese'],
 ['Bread', 'Eggs'],
 ['Milk', 'Bread', 'Apple', 'Cheese']]
```

### Cell 2: One-Hot Encode Transactions
```python
# Convert the dataset to a one-hot encoded format
te = TransactionEncoder()
te_ary = te.fit(dataset).transform(dataset)
df = pd.DataFrame(te_ary, columns=te.columns_)
```

### Cell 3: Find Frequent Itemsets using Apriori
```python
# Apply Apriori algorithm to find frequent itemsets
frequent_itemsets = apriori(df, min_support=0.2, use_colnames=True)
```

### Cell 4: Generate Rules and Print Results
```python
# Generate association rules
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.7)

# Display the results
print("Frequent Itemsets:")
print(frequent_itemsets)
print("\nAssociation Rules:")
print(rules)
```

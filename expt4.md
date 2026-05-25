# Lab 4: Implementation of Market Basket Analysis

## Aim
Study of Implementation of Market Basket Analysis.

## Short Explanation
Market basket analysis is a data mining technique used by retailers to increase sales by better understanding customer purchasing patterns. It involves analyzing large data sets, such as purchase history, to reveal product groupings and products that are likely to be purchased together. It relies on association rules generated using frequent itemsets (like the Apriori algorithm).

---

## Jupyter Notebook Cells

### Cell 1: Load Dataset and Imports
```python
# Install mlxtend library if not already installed
# !pip install mlxtend

import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# Example dataset (list of transactions with different items)
dataset = [['Coffee', 'Bread', 'Butter'],
 ['Tea', 'Coffee', 'Sugar', 'Bread'],
 ['Milk', 'Sugar', 'Butter'],
 ['Tea', 'Coffee', 'Milk'],
 ['Tea', 'Bread', 'Butter']]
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

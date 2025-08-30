import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import accuracy, precision, recall
from sklearn.model_selection import train_test_split, KFold
from sklearn.datasets import make_classification

np.random.seed(42)


X, y = make_classification(
    n_features=2, n_redundant=0, n_informative=2,
    random_state=1, n_clusters_per_class=2, class_sep=0.5
)
X = pd.DataFrame(X, columns=['X1', 'X2'])
y = pd.Series(y, dtype='category')


plt.scatter(X['X1'], X['X2'], c=y)
plt.title("Generated Classification Data")
plt.xlabel("X1")
plt.ylabel("X2")
plt.show()

# Q2 a)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

tree = DecisionTree(criterion="information_gain", max_depth=5)
tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)

print("   Test Metrics   ")
print("Accuracy:", accuracy(y_pred, y_test))
for cls in y_test.unique():
    print(f"Class {cls} - Precision:", precision(y_pred, y_test, cls))
    print(f"Class {cls} - Recall:", recall(y_pred, y_test, cls))

plt.scatter(X_test['X1'], X_test['X2'], c=y_pred, marker='o')
plt.title("Decision Tree Predictions on Test Data")
plt.xlabel("X1")
plt.ylabel("X2")
plt.show()

# Q2 b) 
kf = KFold(n_splits=5, shuffle=True, random_state=42)
depth_values = [1, 2, 3, 4, 5, 6]
depth_mean_accuracy = {}

for depth in depth_values:
    fold_accuracies = []
    for train_idx, val_idx in kf.split(X):
        X_train_cv, X_val_cv = X.iloc[train_idx], X.iloc[val_idx]
        y_train_cv, y_val_cv = y.iloc[train_idx], y.iloc[val_idx]

        tree_cv = DecisionTree(criterion="information_gain", max_depth=depth)
        tree_cv.fit(X_train_cv, y_train_cv)
        y_val_pred = tree_cv.predict(X_val_cv)
        fold_accuracies.append(accuracy(y_val_pred, y_val_cv))
    
    depth_mean_accuracy[depth] = np.mean(fold_accuracies)

opt_depth = max(depth_mean_accuracy, key=depth_mean_accuracy.get)

print("   5-Fold Cross-Validation Results   ")
print("Mean Accuracy per Depth:", depth_mean_accuracy)
print("Optimal Tree Depth:", opt_depth)

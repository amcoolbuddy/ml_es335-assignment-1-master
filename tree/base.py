from dataclasses import dataclass
import numpy as np
from typing import Literal
import pandas as pd
from tree.utils import *

np.random.seed(42)

@dataclass
class DecisionTree:
    criterion: Literal["information_gain", "gini_index"]  # criterion won't be used for regression
    max_depth: int  # The maximum depth the tree can grow to
    min_samples_split: int
    min_samples_leaf: int

    def __init__(self, criterion="information_gain", max_depth=5,min_samples_split=2, min_samples_leaf=1):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.root = None

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Train the decision tree"""
        self.root = self._grow_tree(X, y, depth=0)

    def _grow_tree(self, X: pd.DataFrame, y: pd.Series, depth=0):
        n_samples = X.shape[0]
        n_labels = len(y.unique())

        # Stopping criteria
        if (self.max_depth is not None and depth >= self.max_depth) \
            or n_labels == 1 \
            or n_samples < self.min_samples_split:
            return y.mode()[0] if not check_ifreal(y) else y.mean()

        criterion = "mse" if check_ifreal(y) else self.criterion
        best_feature = opt_split_attribute(X, y, criterion, X.columns)
        if best_feature is None:
            return y.mode()[0] if not check_ifreal(y) else y.mean()

        threshold = X[best_feature].median() if pd.api.types.is_numeric_dtype(X[best_feature]) else None
        X_left, y_left, X_right, y_right = split_data(X, y, best_feature, threshold)

        # Stop if child nodes too small
        if len(y_left) < self.min_samples_leaf or len(y_right) < self.min_samples_leaf:
            return y.mode()[0] if not check_ifreal(y) else y.mean()

        left_subtree = self._grow_tree(X_left, y_left, depth + 1)
        right_subtree = self._grow_tree(X_right, y_right, depth + 1)

        return {
            "feature": best_feature,
            "threshold": threshold,
            "left": left_subtree,
            "right": right_subtree,
            "value": None
        }

    def predict(self, X: pd.DataFrame):
        return X.apply(self._predict_row, axis=1)

    def _predict_row(self, row, node=None):
        if node is None:
            node = self.root

        if not isinstance(node, dict):
            return node

        if node["threshold"] is not None:
            if row[node["feature"]] <= node["threshold"]:
                return self._predict_row(row, node["left"])
            else:
                return self._predict_row(row, node["right"])
        else:
            # For categorical features
            left_features = node.get("left_features", [row[node["feature"]]])
            if row[node["feature"]] in left_features:
                return self._predict_row(row, node["left"])
            else:
                return self._predict_row(row, node["right"])

    def plot(self):
        self._print_tree(self.root, "")

    def _print_tree(self, node, indent):
        if not isinstance(node, dict):
            print(indent + "Leaf: " + str(node))
            return
        if node['threshold'] is not None:
            print(indent + f"?({node['feature']} <= {node['threshold']:.4f})")
        else:
            print(indent + f"?({node['feature']} == category)")
        print(indent + "  Y--->", end="")
        self._print_tree(node["left"], indent + "    ")
        print(indent + "  N--->", end="")
        self._print_tree(node["right"], indent + "    ")

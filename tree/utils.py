import pandas as pd
import numpy as np



def one_hot_encoding(X: pd.DataFrame) -> pd.DataFrame:
    """
    Convert categorical/discrete columns into one-hot encoded columns.
    """
    return pd.get_dummies(X)


def check_ifreal(y: pd.Series) -> bool:
    """
    Returns True if the series contains real-valued outputs, else False.
    """
    return pd.api.types.is_numeric_dtype(y)

def entropy(Y: pd.Series) -> float:
    counts = Y.value_counts()
    probabilities = counts / len(Y)
    return -np.sum(probabilities * np.log2(probabilities + 1e-9))  


def gini_index(Y: pd.Series) -> float:
    counts = Y.value_counts()
    probabilities = counts / len(Y)
    return 1 - np.sum(probabilities ** 2)


def mse(Y: pd.Series) -> float:
    return np.mean((Y - Y.mean()) ** 2)


def information_gain(Y: pd.Series, attr: pd.Series, criterion: str) -> float:
    """
    Computes information gain of splitting Y by attribute attr
    criterion: 'information_gain', 'gini_index', or 'mse'
    """
    if criterion == "information_gain":
        
        H_before = entropy(Y)
        
        values = attr.unique()
        H_after = 0
        for v in values:
            subset = Y[attr == v]
            H_after += len(subset) / len(Y) * entropy(subset)
        return H_before - H_after

    elif criterion == "gini_index":
        G_before = gini_index(Y)
        values = attr.unique()
        G_after = 0
        for v in values:
            subset = Y[attr == v]
            G_after += len(subset) / len(Y) * gini_index(subset)
        return G_before - G_after

    elif criterion == "mse":
        if pd.api.types.is_numeric_dtype(attr):
            mse_before = mse(Y)
            threshold = attr.median()
            left = Y[attr <= threshold]
            right = Y[attr > threshold]
            mse_after = len(left)/len(Y)*mse(left) + len(right)/len(Y)*mse(right)
            return mse_before - mse_after
        else:
            return 0  


    else:
        raise ValueError("Unknown criterion: " + str(criterion))



def opt_split_attribute(X: pd.DataFrame, y: pd.Series, criterion, features: pd.Series):
    """
    Finds the best attribute to split on based on the criterion
    """
    best_gain = -np.inf
    best_feature = None

    for feature in features:
        gain = information_gain(y, X[feature], criterion)
        if gain > best_gain:
            best_gain = gain
            best_feature = feature

    return best_feature



def split_data(X: pd.DataFrame, y: pd.Series, attribute, value):
    """
    Split X and y based on attribute threshold.
    For real-valued features, threshold is median; for discrete, split by equality.
    Returns: X_left, y_left, X_right, y_right
    """
    if pd.api.types.is_numeric_dtype(X[attribute]):
        left_mask = X[attribute] <= value
        right_mask = X[attribute] > value
    else:
        
        categories = X[attribute].unique()
        if len(categories) > 1:
            left_mask = X[attribute] == categories[0]
            right_mask = X[attribute] != categories[0]
        else:
            left_mask = X[attribute] == categories[0]
            right_mask = X[attribute] != categories[0]

    return X[left_mask], y[left_mask], X[right_mask], y[right_mask]

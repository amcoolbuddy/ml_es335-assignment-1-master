from typing import Union
import pandas as pd
import numpy as np

# -----------------------------
# Accuracy
# -----------------------------
def accuracy(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate the accuracy
    """
    assert isinstance(y_hat, pd.Series) and isinstance(y, pd.Series), "Inputs must be pandas Series"
    assert y_hat.size == y.size, "Predicted and true values must have same length"
    return (y_hat == y).sum() / y.size

# -----------------------------
# Precision
# -----------------------------
def precision(y_hat: pd.Series, y: pd.Series, cls: Union[int, str]) -> float:
    """
    Function to calculate precision for a specific class
    """
    assert isinstance(y_hat, pd.Series) and isinstance(y, pd.Series), "Inputs must be pandas Series"
    assert y_hat.size == y.size, "Predicted and true values must have same length"

    tp = ((y_hat == cls) & (y == cls)).sum()
    fp = ((y_hat == cls) & (y != cls)).sum()
    return tp / (tp + fp) if (tp + fp) > 0 else 0.0

# -----------------------------
# Recall
# -----------------------------
def recall(y_hat: pd.Series, y: pd.Series, cls: Union[int, str]) -> float:
    """
    Function to calculate recall for a specific class
    """
    assert isinstance(y_hat, pd.Series) and isinstance(y, pd.Series), "Inputs must be pandas Series"
    assert y_hat.size == y.size, "Predicted and true values must have same length"

    tp = ((y_hat == cls) & (y == cls)).sum()
    fn = ((y_hat != cls) & (y == cls)).sum()
    return tp / (tp + fn) if (tp + fn) > 0 else 0.0

# -----------------------------
# Root Mean Squared Error
# -----------------------------
def rmse(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate root-mean-squared-error (RMSE)
    """
    assert isinstance(y_hat, pd.Series) and isinstance(y, pd.Series), "Inputs must be pandas Series"
    assert y_hat.size == y.size, "Predicted and true values must have same length"
    return np.sqrt(np.mean((y_hat - y) ** 2))

# -----------------------------
# Mean Absolute Error
# -----------------------------
def mae(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Function to calculate mean-absolute-error (MAE)
    """
    assert isinstance(y_hat, pd.Series) and isinstance(y, pd.Series), "Inputs must be pandas Series"
    assert y_hat.size == y.size, "Predicted and true values must have same length"
    return np.mean(np.abs(y_hat - y))

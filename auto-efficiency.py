import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import rmse, mae
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split

np.random.seed(42)

data_link = 'https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data'
cols = ["mpg", "cylinders", "displacement", "horsepower", "weight",
        "acceleration", "model year", "origin", "car name"]
data = pd.read_csv(data_link, sep=r'\s+', names=cols, na_values='?')

data = data.drop(columns=["car name"])
data = data.dropna()
data.reset_index(drop=True, inplace=True)

X = data.drop(columns=["mpg"])
y = data["mpg"]

for col in ["cylinders", "model year", "origin"]:
    X[col] = X[col].astype('category')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

### Q a) 
tri = DecisionTree(criterion="information_gain", max_depth=5)
tri.fit(X_train, y_train)
y_pred = tri.predict(X_test)

print("Implemented Decision Tree Performance ")
print("RMSE:", rmse(y_pred, y_test))
print("MAE:", mae(y_pred, y_test))

### Q b)
dt = DecisionTreeRegressor(criterion="squared_error", max_depth=5, random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

print("\n scikit-learn DecisionTreeRegressor Performance ")
print("RMSE:", rmse(pd.Series(y_pred_dt), y_test))
print("MAE:", mae(pd.Series(y_pred_dt), y_test))

### Comparison through visualization
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6, label='Implemented Decision Tree')
plt.scatter(y_test, y_pred_dt, alpha=0.6, label='scikit-learn Decision Tree Regressor')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label='Perfect Prediction')
plt.title('Comparison of Actual vs. Predicted MPG')
plt.xlabel('Actual MPG')
plt.ylabel('Predicted MPG')
plt.legend()
plt.grid(True)
plt.show()
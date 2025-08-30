import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tree.base import DecisionTree

np.random.seed(42)

def generate_binary_dataset(N, M):
    """Generate a dataset with N samples and M binary features"""
    X = np.random.randint(0, 2, size=(N, M))
    y_class = np.random.randint(0, 2, size=N)        
    y_real = np.random.rand(N)                       
    return pd.DataFrame(X, columns=[f"F{i}" for i in range(M)]), y_class, y_real

def measure_time(N_values, M_values, case_type):
    """
    Measure training and prediction time for different N and M
    case_type: "discrete-discrete", "discrete-real", "real-discrete", "real-real"
    """
    train_times = np.zeros((len(N_values), len(M_values)))
    predict_times = np.zeros((len(N_values), len(M_values)))

    for i, N in enumerate(N_values):
        for j, M in enumerate(M_values):
            X, y_class, y_real = generate_binary_dataset(N, M)

            
            if case_type.endswith("discrete"):
                y = pd.Series(y_class)
                criterion = "gini_index"
            else:
                y = pd.Series(y_real)
                criterion = "information_gain"

            tree = DecisionTree(criterion=criterion, max_depth=5)

            
            start = time.time()
            tree.fit(X, y)
            train_times[i, j] = time.time() - start

            
            start = time.time()
            tree.predict(X)
            predict_times[i, j] = time.time() - start

    return train_times, predict_times

def plot_results(N_values, M_values, train_times, predict_times, case_type):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    for i, N in enumerate(N_values):
        plt.plot(M_values, train_times[i], label=f"N={N}")
    plt.xlabel("Number of Features (M)")
    plt.ylabel("Training Time (s)")
    plt.title(f"Training Time - {case_type}")
    plt.legend()


    plt.subplot(1, 2, 2)
    for i, N in enumerate(N_values):
        plt.plot(M_values, predict_times[i], label=f"N={N}")
    plt.xlabel("Number of Features (M)")
    plt.ylabel("Prediction Time (s)")
    plt.title(f"Prediction Time - {case_type}")
    plt.legend()

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    N_values = [100, 500, 1000]   
    M_values = [5, 10, 20, 50]    

    cases = ["discrete-discrete", "discrete-real", "real-discrete", "real-real"]

    for case in cases:
        print(f"Running experiments for {case}...")
        train_times, predict_times = measure_time(N_values, M_values, case)
        plot_results(N_values, M_values, train_times, predict_times, case)

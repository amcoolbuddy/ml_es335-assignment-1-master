# Classification-exp 

## Main-objective
In classification-exp we generated the data , using that data we trained our implemented model and Calculated Test Metrics, finds the optimum depth of the tree using 5 fold cross validation.   

### Code
- Code is written in classification-exp.py file.

### Generated Data

<br>

<p align="center">
  <img src="gen-data.png" alt="Generated Classification Data" width="45%"/>
  <img src="pred.png" alt="Decision tree prediction on test data." width="45%"/>
</p>


## 1. Show the usage of your decision tree on the above dataset. The first 70% of the data should be used for training purposes and the remaining 30% for test purposes. Show the accuracy, per-class precision and recall of the decision tree you implemented on the test dataset. [0.5 mark]

#### Test Metrics   
- Accuracy: 0.9333333333333333
- Class 1 - Precision: 1.0
- Class 1 - Recall: 0.8666666666666667
- Class 0 - Precision: 0.8823529411764706
- Class 0 - Recall: 1.0


## 2. Use 5 fold cross-validation on the dataset. Using nested cross-validation find the optimum depth of the tree. [1 mark]

#### 5-Fold Cross-Validation Results
- Mean Accuracy per Depth: {1: np.float64(0.9), 2: np.float64(0.9), 3: np.float64(0.9), 4: np.float64(0.89), 5: np.float64(0.8800000000000001), 6: np.float64(0.8)}
- Optimal Tree Depth: 1



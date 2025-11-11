import copy
import os
import sys

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# Compute the cost function
def compute_cost(X, y, w, b):
    m = X.shape[0]

    f_wb = np.dot(X, w) + b
    cost = np.sum(np.power(f_wb - y, 2))

    total_cost = 1 / (2 * m) * cost

    return total_cost


# Compute the gradient of the cost function
def compute_gradient(X, y, w, b):
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.

    err = (np.dot(X, w) + b) - y
    dj_dw = np.dot(X.T, err)    # dimension: (n,m)*(m,1)=(n,1)
    dj_db = np.sum(err)

    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_db, dj_dw

# Iteratively updates w and b to minimize the cost function, stopping after num_iters iterations
def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters):
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        cost = cost_function(X, y, w, b)
        J_history.append(cost)

        if i % math.ceil(num_iters/10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

    return w, b, J_history

def plot_cost(data, cost_type):
    plt.figure(figsize=(4,2))
    plt.plot(data)
    plt.xlabel("Iteration Step")
    plt.ylabel(cost_type)
    plt.title("Cost vs. Iteration")
    plt.show()

# Obtain prediction results
def predict(X, w, b):
    p = np.dot(X, w) + b
    return p
# Compute MSE between the predicted and actual values
def compute_mse(y1, y2):
    return np.mean(np.power((y1 - y2),2))

def plot_pred_actual(y_actual, y_pred):
    x_ul = int(math.ceil(max(y_actual.max(), y_pred.max()) / 10.0)) * 10
    y_ul = x_ul

    plt.figure(figsize=(4,4))
    plt.scatter(y_actual, y_pred)
    plt.xlim(0, x_ul)
    plt.ylim(0, y_ul)
    plt.xlabel("Actual values")
    plt.ylabel("Predicted values")
    plt.title("Predicted vs Actual values")
    plt.show()

# Regularized cost function
def compute_cost_ridge(X, y, w, b, lambda_ = 1):
    m = X.shape[0]

    f_wb = np.dot(X, w) + b
    cost = np.sum(np.power(f_wb - y, 2))

    reg_cost = np.sum(np.power(w, 2))

    total_cost = 1 / (2 * m) * cost + (lambda_ / (2 * m)) * reg_cost

    return total_cost

# Regularized gradient function
def compute_gradient_ridge(X, y, w, b, lambda_):
    m = X.shape[0]

    err = np.dot(X, w) + b - y
    dj_dw = np.dot(X.T, err) / m + (lambda_ / m) * w
    dj_db = np.sum(err) / m

    return dj_db, dj_dw

# Gradient Descent function for Ridge Regression
def gradient_descent_2(X, y, w_in, b_in, cost_function, gradient_function, alpha, lambda_=0.7, num_iters=1000):
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in

    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w, b, lambda_)

        w = w - alpha * dj_dw
        b = b - alpha * dj_db

        cost = cost_function(X, y, w, b, lambda_)
        J_history.append(cost)

        if i % math.ceil(num_iters/10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

    return w, b, J_history

# Soft threshold function
def soft_threshold(rho, lamda_):
    if rho < - lamda_:
        return (rho + lamda_)
    elif rho >  lamda_:
        return (rho - lamda_)
    else:
        return 0

# Calculate the residuals of the prediction
def compute_residuals(X, y, w, b):
    return y - (np.dot(X, w) + b)

# Use the residual to calculate rho
def compute_rho_j(X, y, w, b, j):
    X_k = np.delete(X, j, axis=1)    # remove the jth element
    w_k = np.delete(w, j)    # remove the jth element

    err = compute_residuals(X_k, y, w_k, b)

    X_j = X[:,j]
    rho_j = np.dot(X_j, err)

    return rho_j

# LASSO regularized cost function
def compute_cost_lasso(X, y, w, b, lambda_):
    """
    Compute the LASSO cost function:
    J(w, b) = (1 / (2m)) * Σ (Xw + b - y)^2 + (λ / (2m)) * Σ |w_j| + (λ / (2m)) * |b|

    Args:
        X       : (m, n) array, features
        y       : (m,) or (m,1) array, targets
        w       : (n,) array, weights
        b       : scalar, bias
        lambda_ : regularization strength

    Returns:
        cost (float): the computed LASSO cost
    """
    m = X.shape[0]
    y_pred = np.dot(X, w) + b
    residuals = y_pred - np.ravel(y)

    mse_term = (1 / (2 * m)) * np.sum(residuals ** 2)
    reg_term = (lambda_ / (2 * m)) * (np.sum(np.abs(w)) + np.abs(b))

    return mse_term + reg_term

# Coordinate Descent algorithm for LASSO Regression
def coordinate_descent_lasso(X, y, w_in, b_in, cost_function, lambda_, num_iters=1000, tolerance=1e-4):
    J_history = []
    w = copy.deepcopy(w_in)
    b = b_in
    n = X.shape[1]

    for i in range(num_iters):
        # Update weights
        for j in range(n):
            X_j = X[:,j]
            rho_j = compute_rho_j(X, y, w, b, j)
            w[j] = soft_threshold(rho_j, lambda_) / np.sum(X_j ** 2)

        # Update bias
        b = np.mean(y - np.dot(X, w))
        err = compute_residuals(X, y, w, b)

        # Calculate total cost
        cost = cost_function(X, y, w, b, lambda_)
        J_history.append(cost)

        if i % math.ceil(num_iters/10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")

        # Check convergence
        if np.max(np.abs(err)) < tolerance:
            break

    return w, b, J_history
# Define the Custom Lasso Model Wrapper Class
class LassoModel:
    def __init__(self, w, b):
        self.w = w
        self.b = b

    def predict(self, X):
        return np.dot(X, self.w) + self.b

sys.modules['__main__'] = sys.modules[__name__]

if __name__ == "__main__":
    # 1. Load data
    print("Loading data...")
    data = pd.read_excel("../resources/Boston_Housing.xlsx")

    # 2. Split up predictors and target
    print("Split up predictors and target...")
    y = data['MEDV']
    X = data.drop(columns=['MEDV'])

    # 3. Distribution of predictors and relationship with target
    # for col in X.columns:
    #     fig, ax = plt.subplots(1, 2, figsize=(6, 2))
    #     ax[0].hist(X[col])
    #     ax[1].scatter(X[col], y)
    #     fig.suptitle(col)
    #     plt.show()

    # 4. Split the dataset into training and validation sets
    print("Splitting the dataset into training and validation sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4.1 Normalize the dataset
    print("Normalizing the dataset...")
    standard_scaler = StandardScaler()
    X_train_norm = standard_scaler.fit_transform(X_train)
    X_test_norm = standard_scaler.transform(X_test)

    # 5. Initialize training parameters
    print("Initializing training parameters...")
    w_init = np.zeros((13,))
    b_init = 0.0

    # 6. Initialize iteration parameters
    print("Initializing iteration parameters...")
    # iterations = 1000 # number of iteration
    # alpha = 1.0e-2 # learning rate
    # lambda_ = 1

    iterations = 1000
    lambda_ = 1e-4
    tolerance = 1e-4

    # 7. Start iterative training
    print("Starting iterative training...")
    #w_out, b_out, J_hist = gradient_descent(X_train_norm, y_train, w_init, b_init, compute_cost, compute_gradient, alpha, iterations)
    #w_out, b_out, J_hist = gradient_descent_2(X_train_norm, y_train, w_init, b_init, compute_cost_ridge,
                                        #compute_gradient_ridge, alpha, lambda_, iterations)
    w_out, b_out, J_hist = coordinate_descent_lasso(X_train_norm, y_train, w_init, b_init, compute_cost_lasso, lambda_,
                                                    iterations, tolerance)

    # 8. Make predictions using the trained parameters
    print("Making predictions with trained parameters...")
    y_pred = predict(X_test_norm, w_out, b_out)

    # 9. Compute MSE between predicted and actual values
    print("Computing MSE between predicted and actual values...")
    mse = compute_mse(y_test, y_pred)
    print(f"MSE: {mse}")


    # Create the model instance using trained parameters
    lasso_model = LassoModel(w_out, b_out)

    # Save the model
    joblib.dump(lasso_model, "model.joblib")

    print("Model successfully saved to local files:")
    print("- model.joblib (trained model)")
    print("- training_info.joblib (training parameters)")
    print(f"Final MSE: {mse}")








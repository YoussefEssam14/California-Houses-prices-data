import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class BatchGDRegressor(BaseEstimator, RegressorMixin):

    def __init__(self, learning_rate=0.01, n_iter=1000, alpha=0.0, tol=1e-6):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.alpha = alpha
        self.tol = tol

    def fit(self, X, y):

        X, y = check_X_y(X, y, y_numeric=True)

        n_samples, n_features = X.shape

        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0

        previous_loss = float("inf")
        history = []
        iters = 0
        for i in range(self.n_iter):
            iters+=1
            # Predictions and error
            y_pred = X @ self.coef_ + self.intercept_
            error = y_pred - y

            # Gradients
            dw = (X.T @ error) / n_samples
            db = np.mean(error)

            # Update parameters
            self.coef_ -= self.learning_rate * dw
            self.intercept_ -= self.learning_rate * db

            # L1 regularization
            threshold = self.learning_rate * self.alpha

            self.coef_ = np.sign(self.coef_) * np.maximum(
                np.abs(self.coef_) - threshold, 0
            )

            # Calculate updated loss
            y_pred = X @ self.coef_ + self.intercept_
            error = y_pred - y

            loss = (
                0.5 * np.mean(error ** 2)
                + self.alpha * np.sum(np.abs(self.coef_))
            )
            history.append(loss)
            # Check convergence
            if abs(previous_loss - loss) < self.tol:
                break

            previous_loss = loss

        self.n_iter_ = iters
        self.n_features_ = n_features
        self.loss_history_ = history

        return self

    def predict(self, X):

        check_is_fitted(self, "coef_")
        X = check_array(X)

        return X @ self.coef_ + self.intercept_

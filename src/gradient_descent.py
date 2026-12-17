import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


class BatchGDRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, learning_rate=0.01, n_iter=10_000, alpha=0.0, tol=1e-6):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.alpha = alpha
        self.tol = tol

    def _validate_hyperparameters(self):
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be a positive finite number")
        if self.n_iter < 0:
            raise ValueError("n_iter must be non-negative")
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be a non-negative finite number")
        if self.tol is not None and (not np.isfinite(self.tol) or self.tol < 0):
            raise ValueError("tol must be a non-negative finite number or None")

    def fit(self, X, y):
        self._validate_hyperparameters()
        X, y = check_X_y(X, y, y_numeric=True)

        n_samples, n_features = X.shape
        self.n_features_in_ = n_features

        self.coef_ = np.zeros(n_features)
        self.intercept_ = 0.0

        y_pred = X @ self.coef_ + self.intercept_
        error = y_pred - y
        previous_loss = (
            0.5 * np.mean(error ** 2)
            + self.alpha * np.sum(np.abs(self.coef_))
        )

        history = []
        iters = 0
        converged = False

        for _ in range(self.n_iter):
            iters += 1

            dw = (X.T @ error) / n_samples
            db = np.mean(error)

            self.coef_ -= self.learning_rate * dw
            self.intercept_ -= self.learning_rate * db

            if self.alpha > 0:
                threshold = self.learning_rate * self.alpha
                self.coef_ = np.sign(self.coef_) * np.maximum(
                    np.abs(self.coef_) - threshold, 0.0
                )

            y_pred = X @ self.coef_ + self.intercept_
            error = y_pred - y

            loss = (
                0.5 * np.mean(error ** 2)
                + self.alpha * np.sum(np.abs(self.coef_))
            )
            history.append(loss)

            if not np.isfinite(loss):
                raise FloatingPointError(
                    "Training diverged (loss is NaN or Inf). "
                    "Reduce learning_rate and/or standardize the features."
                )

            if self.tol is not None:
                rel_decrease = (
                    previous_loss - loss
                ) / max(abs(previous_loss), 1e-12)

                if 0.0 <= rel_decrease <= self.tol:
                    converged = True
                    break

            previous_loss = loss

        self.n_iter_ = iters
        self.converged_ = converged
        self.loss_history_ = history

        return self

    def predict(self, X):
        check_is_fitted(self, ["coef_", "intercept_"])
        X = check_array(X)

        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[1]} features, but BatchGDRegressor is "
                f"expecting {self.n_features_in_} features as input."
            )

        return X @ self.coef_ + self.intercept_
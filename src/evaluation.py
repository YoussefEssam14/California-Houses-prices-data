import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import  mean_absolute_error , mean_squared_error , r2_score

def regression_metrics(y_true,y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MSE" : mse,
        "RMSE": np.sqrt(mse),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }
def evaluate_pipeline(name,fitted_pipeline,splits,fit_time=None) -> pd.DataFrame:
    rows = []
    for split , X , y in [
        ("train",splits.X_train,splits.y_train),
        ("test",splits.X_test,splits.y_test),
        ("val",splits.X_val,splits.y_val)
    ]:
        rows.append(
            {
                "model" : name,
                "split" : split,
                **regression_metrics(y,fitted_pipeline.predict(X)),
                "fit_time_s" : fit_time
            }
        )
    return pd.DataFrame(rows)

def plot_pred_vs_actual(ax, y_true, y_pred, title=""):
    ax.scatter(y_true, y_pred, s=4, alpha=0.3)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=1)
    ax.set(xlabel="Actual", ylabel="Predicted", title=title)
def plot_loss_curves(histories: dict, ax=None, title="Training loss"):
    """histories: {label: array_of_losses}"""
    ax = ax or plt.gca()
    for label, h in histories.items():
        ax.plot(h, label=label)
    ax.set(xlabel="Iteration", ylabel="Loss (scaled-target units)", title=title, yscale="log")
    ax.legend()

def plot_coefficients(coef_df: pd.DataFrame, ax=None):
    ax = ax or plt.gca()
    coef_df.plot.barh(ax=ax, width=0.85)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(title="Coefficients (standardised features and target)")
    ax.legend(fontsize=8)

from sklearn.compose import  TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
from .preprocessing import  build_preprocessor

def build_pipeline(estimator , scale_target:bool = True):
    pipe = Pipeline([
        ("prep" , build_preprocessor()),
        ("model" , estimator),
    ])
    if scale_target:
        return TransformedTargetRegressor(regressor=pipe,transformer=StandardScaler())
    return pipe
def get_estimator(fitted_pipeline):
    """Pull the bare fitted model (with coef_, loss_history_, ...) out of a pipeline."""
    inner = getattr(fitted_pipeline,"regressor_",fitted_pipeline)
    return inner.named_steps["model"]

def get_coefficients(fitted_pipeline)-> np.ndarray:
    est = get_estimator(fitted_pipeline)
    if hasattr(est , "coef_"):
        return np.ravel(est.coef_)
    return est.coef_[0].ravel()

def get_loss_curve(fitted_pipeline):
    est = get_estimator(fitted_pipeline)
    for attr in ("loss_curve_" , "loss_history_"):
        if hasattr(est,attr):
            return np.asarray(getattr(est,attr))
    return None

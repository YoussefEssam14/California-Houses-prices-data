from sklearn.compose import  TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
from .preprocessing import  build_preprocessor

def build_pipeline(estimator , scale_target:bool = True):
    """preprocessor -> model, optionally wrapped so the target is standardised too.
        Why scale the target? House values are around 200 000, which makes gradient
        descent crawl (the intercept has to climb a long way). Wrapping in
        TransformedTargetRegressor scales y for training and automatically converts
        predictions back to dollars, so MSE is still reported in real units.
    """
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

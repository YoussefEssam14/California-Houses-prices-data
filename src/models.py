from sklearn.linear_model import Lasso , LinearRegression , SGDRegressor
from .config import  RANDOM_SEED
from .gradient_descent import  BatchGDRegressor

MODELS = [
    "Linear Regression",
    "Lasso (L1)",
    "Batch GD",
    "Batch GD + L1",
    "SGD",
    "SGD + L1"
]
def get_models(alpha : float = .01 , lr:float = 0.1,sgd_eta0:float = 0.01) -> dict:
    sgc_common = dict(
        max_iter = 1000 , tol = 1e-4 , learning_rate = "invscaling",
        eta0 = sgd_eta0 , random_state = RANDOM_SEED
    )
    return {
        "Linear Regression" : LinearRegression(),
        "Lasso (L1)" : Lasso(alpha=alpha,max_iter=10_000),
        "Batch GD" : BatchGDRegressor(learning_rate=lr,alpha=0.0) ,
        "Batch GD + L1" : BatchGDRegressor(learning_rate=lr,alpha=alpha) ,
        "SGD" : SGDRegressor(penalty=None,**sgc_common),
        "SGD + L1" : SGDRegressor(penalty="l1",alpha=alpha,**sgc_common),
    }


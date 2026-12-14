from dataclasses import dataclass
import pandas as pd
from sklearn.model_selection import train_test_split

from . import  config


@dataclass
class DataSplits:
    X_train: pd.DataFrame
    X_val : pd.DataFrame
    X_test : pd.DataFrame
    y_train: pd.DataFrame
    y_val: pd.DataFrame
    y_test: pd.DataFrame



    def size(self) -> dict:
        n = len(self.X_train) + len(self.X_val) + len(self.X_test)
        return {
            "train" : (len(self.X_train) , len(self.X_train) / n),
            "val" : (len(self.X_val) , len(self.X_val) / n) ,
            "test" : (len(self.X_test) , len(self.X_test) / n)
        }

def load_data(path=config.DATA_DIR) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}"
        )
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if config.TARGET not in df.columns:
        raise KeyError(
            f"Target not found at {config.TARGET}"
        )
    return df
def split_data(df: pd.DataFrame,
               train_size: float = config.TRAIN_SIZE,
               test_size: float = config.TEST_SIZE,
               random_state: int = config.RANDOM_SEED) -> DataSplits:
    val_size = 1.0 - train_size - test_size
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET]

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, train_size=train_size, random_state=random_state
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=test_size / (val_size + test_size),
        random_state=random_state
    )
    return DataSplits(X_train, X_val, X_test, y_train, y_val, y_test)
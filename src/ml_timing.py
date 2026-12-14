"""Machine learning: predict the green time needed for a vehicle count."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.config import DATA_DIR, MODELS_DIR
from src.controllers import MAX_GREEN, MIN_GREEN
from src.data_gen import write_all

MODEL_PATH = MODELS_DIR / "timing_model.joblib"
DATA_PATH = DATA_DIR / "timing_data.csv"
FEATURES = ["vehicles", "arrival_rate"]


def train_model(df):
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=3, random_state=0, n_jobs=-1).fit(
        df[FEATURES].values, df["green_s"].values
    )


def load_or_train():
    """Load models/timing_model.joblib; if missing, generate data, train and save it."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    if not DATA_PATH.exists():
        write_all()
    model = train_model(pd.read_csv(DATA_PATH))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


def predict_green(model, vehicles, arrival_rate=0.1):
    t = float(model.predict([[vehicles, arrival_rate]])[0])
    return int(round(min(max(t, MIN_GREEN), MAX_GREEN)))

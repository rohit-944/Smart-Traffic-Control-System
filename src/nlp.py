"""NLP: classify text reports (e.g. radio or app messages) as emergency or normal."""
import re

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from src.config import DATA_DIR, MODELS_DIR
from src.data_gen import write_all

MODEL_PATH = MODELS_DIR / "nlp_model.joblib"
DATA_PATH = DATA_DIR / "reports.csv"
SIDE_RE = re.compile(r"\b(north|east|south|west)")
SIDE_CODE = {"north": "N", "east": "E", "south": "S", "west": "W"}


def train_classifier(df):
    pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), lowercase=True), LogisticRegression(max_iter=1000))
    return pipe.fit(df["text"], df["is_emergency"])


def load_or_train():
    """Load models/nlp_model.joblib; if missing, generate data, train and save it."""
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    if not DATA_PATH.exists():
        write_all()
    model = train_classifier(pd.read_csv(DATA_PATH))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    return model


def parse_report(model, text):
    """Return (is_emergency, side or None) for a text report."""
    is_emergency = bool(model.predict([text])[0])
    m = SIDE_RE.search(text.lower())
    return is_emergency, SIDE_CODE[m.group(1)] if m else None

"""TF-IDF + linear models (the original paper's approach, rebuilt correctly).

Word (1-2)-grams + character (3-5)-grams, sublinear TF. Character n-grams make the model robust
to spelling tricks ("vacc1ne", "F.B.I") and capture stylistic cues.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer

from verilens.config import MODELS_DIR
from verilens.features.clean import clean_for_tfidf

WORD_CHARS = 6000   # cap per document for the word vectorizer (lead of an article carries most signal)
CHAR_CHARS = 1500   # cap for the char vectorizer (keeps memory in check on 8 GB machines)


def prep(texts) -> list[str]:
    return [clean_for_tfidf(t[:WORD_CHARS]) for t in texts]


class TfidfFeaturizer:
    def __init__(self, word_max: int = 250_000, char_max: int = 150_000, min_df: int = 3, use_char: bool = True):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_df=0.9, max_features=word_max,
                                    sublinear_tf=True, dtype=np.float32, token_pattern=r"(?u)\b\w[\w']*\b")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, max_features=char_max,
                                    sublinear_tf=True, dtype=np.float32) if use_char else None

    def fit_transform(self, cleaned: list[str]):
        Xw = self.word.fit_transform(cleaned)
        if self.char is None:
            return Xw
        Xc = self.char.fit_transform([t[:CHAR_CHARS] for t in cleaned])
        return hstack([Xw, Xc]).tocsr()

    def transform(self, cleaned: list[str]):
        Xw = self.word.transform(cleaned)
        if self.char is None:
            return Xw
        return hstack([Xw, self.char.transform([t[:CHAR_CHARS] for t in cleaned])]).tocsr()

    @property
    def feature_names(self) -> np.ndarray:
        names = list(self.word.get_feature_names_out())
        if self.char is not None:
            names += [f"[c]{n}" for n in self.char.get_feature_names_out()]
        return np.array(names)


@dataclass
class ClassicalModel:
    """Featurizer + calibrated linear classifier. predict_proba returns P(real)."""

    featurizer: TfidfFeaturizer
    clf: object            # calibrated (has predict_proba)
    linear: object         # the underlying linear model (has coef_) for explanations
    name: str = "linear_svm"

    def predict_proba(self, texts) -> np.ndarray:
        X = self.featurizer.transform(prep(texts))
        return self.clf.predict_proba(X)[:, 1]

    def explain(self, text: str, top_k: int = 8) -> dict:
        """Feature-weight explanation (as in the original report): weight x tf-idf value per term."""
        X = self.featurizer.transform(prep([text]))
        coef = np.asarray(self.linear.coef_).ravel()
        idx = X.indices
        contrib = X.data * coef[idx]
        names = getattr(self.featurizer, "feature_names_cache", None)
        if names is None:
            names = self.featurizer.feature_names_cache = self.featurizer.feature_names
        order = np.argsort(contrib)
        fake = [(names[idx[i]], float(contrib[i])) for i in order[:top_k] if contrib[i] < 0 and not names[idx[i]].startswith("[c]")]
        real = [(names[idx[i]], float(contrib[i])) for i in order[::-1][:top_k] if contrib[i] > 0 and not names[idx[i]].startswith("[c]")]
        return {"toward_fake": fake, "toward_real": real}

    def save(self, path=MODELS_DIR / "classical" / "model.joblib"):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=MODELS_DIR / "classical" / "model.joblib") -> ClassicalModel:
        m = joblib.load(path)
        m.featurizer.feature_names_cache = m.featurizer.feature_names
        return m


def calibrate(estimator, X, y, method: str = "sigmoid", cv: int = 3):
    t = time.time()
    cal = CalibratedClassifierCV(estimator, method=method, cv=cv)
    cal.fit(X, y)
    return cal, time.time() - t

import re
from collections import Counter
from typing import Iterable, List, Sequence

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin


class LexicalCueTransformer(BaseEstimator, TransformerMixin):
    """Compute engineered lexical cue features from raw text."""

    def __init__(
        self,
        cue_sets: Sequence[dict],
        lowercase: bool = True,
        smoothing: float = 1.0,
    ) -> None:
        if not cue_sets:
            raise ValueError("cue_sets must contain at least one cue definition.")
        self.cue_sets = cue_sets
        self.lowercase = lowercase
        self.smoothing = smoothing
        self._pattern = re.compile(r"[a-z]+")
        self._prepared_cues: List[dict] = []
        self._feature_names: List[str] = []

    def fit(self, X: Iterable[str], y=None):  # type: ignore[override]
        self._prepared_cues = []
        for cue in self.cue_sets:
            name = cue.get("name")
            if not name:
                raise ValueError("Each cue definition must include a 'name'.")
            tokens = tuple(cue.get("tokens", ()))
            mode = cue.get("mode", "density")
            self._prepared_cues.append({"name": name, "tokens": tokens, "mode": mode})
        self._feature_names = [cue["name"] for cue in self._prepared_cues]
        return self

    def transform(self, X: Iterable[str]):  # type: ignore[override]
        texts = list(X)
        features = np.zeros((len(texts), len(self._prepared_cues)), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = self._tokenize(text)
            total_tokens = max(len(tokens), 1)
            counts = Counter(tokens)
            for j, cue in enumerate(self._prepared_cues):
                token_list = cue["tokens"]
                if not token_list:
                    continue
                count = sum(counts[token] for token in token_list)
                mode = cue["mode"]
                if mode == "density":
                    features[i, j] = count / (total_tokens + self.smoothing)
                elif mode == "count":
                    features[i, j] = float(count)
                elif mode == "binary":
                    features[i, j] = 1.0 if count > 0 else 0.0
                else:
                    raise ValueError(f"Unsupported mode '{mode}' in cue '{cue['name']}'.")
        return sparse.csr_matrix(features)

    def get_feature_names_out(self, input_features=None):  # type: ignore[override]
        return np.asarray(self._feature_names, dtype=object)

    def _tokenize(self, text: str) -> List[str]:
        processed = text
        if self.lowercase:
            processed = processed.lower()
        processed = processed.replace("'", "")
        return self._pattern.findall(processed)

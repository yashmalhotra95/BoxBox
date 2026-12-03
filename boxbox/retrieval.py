"""Hybrid retrieval over the race reports.

Three signals, combined with reciprocal rank fusion (RRF):
  * BM25          - exact keyword matching (names, places, "safety car")
  * LSA vectors   - TF-IDF reduced with truncated SVD: a dense embedding that
                    matches related wording ("retired" vs "did not finish")
  * metadata      - years, races, circuits and drivers recognised in the query
                    narrow the candidate set before ranking

`eval/retrieval_eval.py` measures what each part adds.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from . import config

RRF_K = 60


def fold(text: str) -> str:
    """Lowercase and strip accents so 'Hülkenberg' matches 'hulkenberg'."""
    t = unicodedata.normalize("NFKD", text)
    return "".join(c for c in t if not unicodedata.combining(c)).lower()


def _doc_text(d: dict) -> str:
    return f"{d['title']}. {d['circuit']}, {d['location']}, {d['country']}. {d['text']}"


@dataclass
class Hit:
    doc: dict
    score: float
    rank_bm25: int | None
    rank_dense: int | None


class Retriever:
    def __init__(self, docs: list[dict], n_components: int = 192):
        self.docs = docs
        texts = [fold(_doc_text(d)) for d in docs]

        # BM25
        self.cv = CountVectorizer(token_pattern=r"(?u)\b\w[\w'-]*\b")
        tf = self.cv.fit_transform(texts).tocsc().astype(np.float32)
        n = tf.shape[0]
        df = np.diff(tf.indptr)
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        dl = np.asarray(tf.sum(axis=1)).ravel()
        self.tf, self.dl, self.avgdl = tf.tocsr(), dl, dl.mean()

        # Dense (LSA)
        self.tfidf = TfidfVectorizer(sublinear_tf=True, min_df=2, ngram_range=(1, 2),
                                     token_pattern=r"(?u)\b\w[\w'-]*\b")
        x = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(n_components, x.shape[1] - 1), random_state=0)
        self.emb = normalize(self.svd.fit_transform(x)).astype(np.float32)

        # Metadata aliases -> doc indices
        self.alias: dict[str, set[int]] = {}
        self.driver_alias: dict[str, set[int]] = {}
        for i, d in enumerate(docs):
            race_short = d["race"].replace(" Grand Prix", "")
            for a in {d["race"], race_short, d["circuit"], d["location"], d["country"]}:
                a = fold(a).strip()
                if len(a) >= 4 and a not in {"grand prix", "united"}:
                    self.alias.setdefault(a, set()).add(i)
            for name in d["drivers"]:
                surname = fold(name.split()[-1])
                if len(surname) >= 4:
                    self.driver_alias.setdefault(surname, set()).add(i)
        self.years = np.array([d["year"] for d in docs])

    # -------------------------------------------------------------- scoring
    def bm25(self, query: str, k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        q = self.cv.transform([fold(query)])
        scores = np.zeros(self.tf.shape[0], dtype=np.float32)
        norm = k1 * (1 - b + b * self.dl / self.avgdl)
        for j in q.indices:
            col = self.tf[:, j].toarray().ravel()
            scores += self.idf[j] * col * (k1 + 1) / (col + norm)
        return scores

    def dense(self, query: str) -> np.ndarray:
        v = normalize(self.svd.transform(self.tfidf.transform([fold(query)])))
        return (self.emb @ v.ravel()).astype(np.float32)

    def detect(self, query: str) -> dict:
        """Find years, races/places and drivers mentioned in the query."""
        q = fold(query)
        years = {int(y) for y in re.findall(r"\b(19[5-9]\d|20[0-3]\d)\b", q)}
        places = [a for a in self.alias if re.search(rf"\b{re.escape(a)}\b", q)]
        # keep the most specific matches (drop 'abu' if 'abu dhabi' matched)
        places = [a for a in places if not any(a != b and a in b for b in places)]
        drivers = [s for s in self.driver_alias if re.search(rf"\b{re.escape(s)}\b", q)]
        return {"years": sorted(years), "places": places, "drivers": drivers}

    def candidates(self, found: dict, use_drivers: bool = False) -> np.ndarray | None:
        mask = np.ones(len(self.docs), dtype=bool)
        used = False
        if found["years"]:
            mask &= np.isin(self.years, found["years"]); used = True
        if found["places"]:
            m = np.zeros(len(self.docs), dtype=bool)
            for a in found["places"]:
                m[list(self.alias[a])] = True
            mask &= m; used = True
        if use_drivers and found["drivers"]:
            m = np.zeros(len(self.docs), dtype=bool)
            for s in found["drivers"]:
                m[list(self.driver_alias[s])] = True
            mask &= m; used = True
        if not used or not mask.any():
            return None
        return mask

    # --------------------------------------------------------------- search
    def search(self, query: str, k: int = 5, method: str = "hybrid", use_filters: bool = True,
               year: int | None = None) -> list[Hit]:
        found = self.detect(query)
        if year:
            found["years"] = sorted(set(found["years"]) | {int(year)})
        mask = self.candidates(found) if use_filters else None

        s_bm = self.bm25(query) if method in ("hybrid", "bm25") else None
        s_de = self.dense(query) if method in ("hybrid", "dense") else None

        def ranks(scores):
            s = scores.copy()
            if mask is not None:
                s[~mask] = -np.inf
            order = np.argsort(-s)
            r = np.empty_like(order)
            r[order] = np.arange(len(order))
            return r, s

        fused = np.zeros(len(self.docs))
        r_bm = r_de = None
        if s_bm is not None:
            r_bm, sb = ranks(s_bm)
            fused += np.where(np.isfinite(sb), 1 / (RRF_K + r_bm + 1), 0)
        if s_de is not None:
            r_de, sd = ranks(s_de)
            fused += np.where(np.isfinite(sd), 1 / (RRF_K + r_de + 1), 0)
        if mask is not None:
            fused[~mask] = -1
        top = np.argsort(-fused)[:k]
        return [Hit(self.docs[i], float(fused[i]),
                    int(r_bm[i]) + 1 if r_bm is not None else None,
                    int(r_de[i]) + 1 if r_de is not None else None)
                for i in top if fused[i] > 0]

    def save(self, path=config.INDEX_PATH):
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=config.INDEX_PATH) -> "Retriever":
        return joblib.load(path)

# -*- coding: utf-8 -*-
"""
Baseline for comparison: the SAME pipeline as Nasik (same day-extraction rules,
same knowledge base, same cosine ranking, same threshold protocol) but with the
usual WORD-level TF-IDF instead of character n-grams.
Only the retrieval representation differs, so any difference in results is
caused by it.
"""
import math
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from hajj_kb import KNOWLEDGE_BASE
from hajj_nlp import HajjAssistant


class WordTfidfRetriever:
    """Baseline retriever: word-level TF-IDF (the default analyzer)."""
    def __init__(self):
        self.docs = [d["text"] for d in KNOWLEDGE_BASE]
        self.vectorizer = TfidfVectorizer(analyzer="word")
        self.doc_vectors = self.vectorizer.fit_transform(self.docs)


class CharNgramRetriever:
    """Nasik retriever (re-uses the real class so we test the real code)."""
    def __init__(self):
        a = HajjAssistant()
        self.vectorizer, self.doc_vectors = a.vectorizer, a.doc_vectors


def rank(retriever, query):
    """(ids sorted best-first, scores) for a query, no threshold applied."""
    ids = [d["id"] for d in KNOWLEDGE_BASE]
    sc = cosine_similarity(retriever.vectorizer.transform([query]), retriever.doc_vectors)[0]
    order = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
    return [ids[i] for i in order], [float(sc[i]) for i in order]


def choose_threshold(retriever, dev_ood_queries):
    """Same rule for both models: smallest value (2 decimals) above the
    highest score of any dev out-of-domain query."""
    top = max(rank(retriever, q)[1][0] for q in dev_ood_queries)
    return math.floor(top * 100 + 1e-9) / 100 + 0.01, top

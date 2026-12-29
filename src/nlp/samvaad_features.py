"""SAMVAAD full feature representations. Fit on training texts only."""
import math
import unicodedata as ud
from collections import Counter
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from src.nlp.samvaad_normalization import tokenize, negation_count

REPRESENTATIONS = ("bow", "word_tfidf", "char_tfidf", "statistical", "hybrid")
STAT_NAMES = ("characters", "tokens", "mean_token_length", "unique_token_ratio",
              "character_entropy", "latin_letter_ratio", "devanagari_letter_ratio",
              "gurmukhi_letter_ratio", "digit_ratio", "punctuation_ratio",
              "latin_vowel_ratio", "adjacent_repeat_ratio", "negation_count")

def statistical_features(texts):
    rows = []
    for text in texts:
        tokens = tokenize(text)
        n = max(1, len(text))
        letters = [c for c in text if ud.category(c).startswith("L")]
        latin = [c for c in letters if "LATIN" in ud.name(c, "")]
        den = max(1, len(letters))
        freq = Counter(text)
        entropy = -sum((v/n)*math.log2(v/n) for v in freq.values())
        rows.append([len(text), len(tokens),
                     sum(map(len,tokens))/max(1,len(tokens)),
                     len(set(tokens))/max(1,len(tokens)), entropy,
                     len(latin)/den,
                     sum(0x0900 <= ord(c) <= 0x097f for c in letters)/den,
                     sum(0x0a00 <= ord(c) <= 0x0a7f for c in letters)/den,
                     sum(c.isdigit() for c in text)/n,
                     sum(ud.category(c).startswith("P") for c in text)/n,
                     sum(c.casefold() in "aeiou" for c in latin)/max(1,len(latin)),
                     sum(a == b for a,b in zip(text,text[1:]))/max(1,len(text)-1),
                     negation_count(text)])
    return np.asarray(rows, dtype=np.float64).reshape(-1,len(STAT_NAMES))

def fit_features(train_texts, min_df=2, word_limit=15000, char_limit=25000):
    """Caller must supply only the current training partition/fold's texts."""
    texts = list(train_texts)
    if not texts or not all(isinstance(t,str) and t.strip() for t in texts):
        raise ValueError("Expected nonempty training text strings.")
    word_args = dict(tokenizer=tokenize, token_pattern=None, lowercase=False,
                     stop_words=None, min_df=min_df, max_features=word_limit)
    bundle = {
        "bow": CountVectorizer(**word_args, ngram_range=(1,2), dtype=np.int32),
        "word_tfidf": TfidfVectorizer(**word_args, ngram_range=(1,2), dtype=np.float32),
        "char_tfidf": TfidfVectorizer(analyzer="char", lowercase=False,
                                    ngram_range=(1,4), min_df=min_df,
                                    max_features=char_limit, dtype=np.float32),
        "statistical": MinMaxScaler(clip=True)
    }
    for key in ("bow", "word_tfidf", "char_tfidf"):
        bundle[key].fit(texts)
    bundle["statistical"].fit(statistical_features(texts))
    return bundle

def transform_features(bundle, texts):
    texts = list(texts)
    blocks = {key: bundle[key].transform(texts).tocsr()
              for key in ("bow", "word_tfidf", "char_tfidf")}
    blocks["statistical"] = bundle["statistical"].transform(
        statistical_features(texts)).astype(np.float32)
    blocks["hybrid"] = sparse.hstack(
        [blocks["word_tfidf"], blocks["char_tfidf"], sparse.csr_matrix(blocks["statistical"])],
        format="csr", dtype=np.float32)
    return blocks

def feature_names(bundle):
    names = {key: bundle[key].get_feature_names_out().tolist()
             for key in ("bow", "word_tfidf", "char_tfidf")}
    names["statistical"] = list(STAT_NAMES)
    names["hybrid"] = (["word:"+s for s in names["word_tfidf"]]
                       + ["char:"+s for s in names["char_tfidf"]]
                       + ["stat:"+s for s in names["statistical"]])
    return names

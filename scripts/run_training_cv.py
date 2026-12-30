"""Training-only checks. This script never scores a test split or saves a classifier."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ml.baselines import make_cv_splitter
from src.nlp.samvaad_features import fit_features, statistical_features, transform_features

DATA = ROOT / "handover/data/processed"
SEED = 42


def training_rows(task):
    rows = pd.read_csv(DATA / "features" / task / "rows_train.csv")
    nlp = pd.read_csv(DATA / "nlp" / f"{task}_nlp.csv", usecols=[
        "sample_id", "partition", "text_universal", "paraphrase_group", "cv_fold",
        "language_id" if task == "language" else "department_id",
    ], low_memory=False)
    train = nlp[nlp.partition == "train"].set_index("sample_id", verify_integrity=True)
    if not rows.sample_id.is_unique or set(train.index) != set(rows.sample_id):
        raise ValueError("Training IDs do not match the frozen matrix rows")
    train = train.loc[rows.sample_id].reset_index()
    y = np.load(DATA / "features" / task / "y_train.npy", allow_pickle=False)
    target = "language_id" if task == "language" else "department_id"
    if not np.array_equal(y, train[target]) or not rows.partition.eq("train").all():
        raise ValueError("Mismatched training labels or partition")
    for col in ("cv_fold", "paraphrase_group", target):
        if not train[col].equals(rows[col]):
            raise ValueError(f"Metadata mismatch in {col}")
    if set(train.cv_fold) != {0, 1, 2} or train.groupby("paraphrase_group").cv_fold.nunique().max() != 1:
        raise ValueError("Invalid shared training folds")
    return train, y


def grouped_search(task):
    """Small, separate Task 4 search. No change to the previously frozen winners."""
    train, y = training_rows(task)
    if task == "language":
        # Row-local counts require no fitting. Scaling is learned within the pipeline.
        X = statistical_features(train.text_universal)
        transform = MinMaxScaler(clip=True)
        representation = "statistical"
        metric = "euclidean"
    else:
        X = train.text_universal
        transform = TfidfVectorizer(analyzer="char", lowercase=False, ngram_range=(1, 4),
                                    min_df=2, max_features=25000, dtype=np.float32)
        representation = "char_tfidf"
        metric = "cosine"
    folds = PredefinedSplit(train.cv_fold.to_numpy())
    candidates = [
        ("KNN", KNeighborsClassifier(metric=metric, weights="distance"), "n_neighbors", [3, 5]),
        ("DecisionTree", DecisionTreeClassifier(random_state=SEED), "max_depth", [10, 25]),
        ("RandomForest", RandomForestClassifier(n_estimators=50, random_state=SEED, n_jobs=2),
         "max_depth", [10, 25]),
        ("MultinomialNB", MultinomialNB(), "alpha", [0.1, 1.0]),
    ]
    scores = []
    for name, model, param, values in candidates:
        key = "model__" + param
        search = GridSearchCV(Pipeline([("features", transform), ("model", model)]),
                              {key: values}, cv=folds, scoring="f1_macro", refit=False,
                              error_score="raise")
        search.fit(X, y)
        cv = search.cv_results_
        for i, config in enumerate(cv["params"]):
            scores.append(dict(task=task, representation=representation, model=name,
                               parameter=param, value=config[key], selected=i == search.best_index_,
                               mean_f1=cv["mean_test_score"][i],
                               **{f"fold_{k}": cv[f"split{k}_test_score"][i] for k in range(3)}))
    return pd.DataFrame(scores).round(6)


def matched_chi2():
    """Compare historical and fold-local transforms on the original B search folds."""
    train, y = training_rows("grievance")
    features = DATA / "features"
    hybrid = sparse.load_npz(features / "grievance/hybrid/X_train.npz")
    exported = sparse.load_npz(features / "reduced/grievance/hybrid/chi2/X_train.npz")
    groups = train.paraphrase_group.to_numpy()
    cv = make_cv_splitter(y, groups=groups, n_splits=3, seed=SEED)
    scores = []
    for fold, (tr, va) in enumerate(cv.split(hybrid, y, groups)):
        if set(groups[tr]).intersection(groups[va]):
            raise ValueError("Group overlap in diagnostic fold")
        texts = train.text_universal
        fitted = fit_features(texts.iloc[tr])
        local_train = transform_features(fitted, texts.iloc[tr])["hybrid"]
        local_valid = transform_features(fitted, texts.iloc[va])["hybrid"]
        for mode, X, V in [
            ("exported_leaked", exported[tr], exported[va]),
            ("selector_only", hybrid[tr], hybrid[va]),
            ("fold_features_and_selector", local_train, local_valid),
        ]:
            if mode != "exported_leaked":
                selector = SelectKBest(chi2, k=512).fit(X, y[tr])
                X, V = selector.transform(X), selector.transform(V)
            # Keep original internal calibration protocol fixed in this diagnostic.
            for name, model in [
                ("MultinomialNB", MultinomialNB(alpha=0.1)),
                ("LinearSVC", CalibratedClassifierCV(
                    LinearSVC(C=1.0, max_iter=3000, random_state=SEED), cv=3)),
                ("RandomForest", RandomForestClassifier(
                    n_estimators=200, max_features="sqrt", n_jobs=2, random_state=SEED)),
            ]:
                pred = model.fit(X, y[tr]).predict(V)
                scores.append(dict(model=name, procedure=mode, fold=fold,
                                   macro_f1=f1_score(y[va], pred, average="macro", zero_division=0)))
    table = pd.DataFrame(scores).pivot(index=["model", "procedure"], columns="fold", values="macro_f1")
    table.columns = [f"fold_{i}" for i in table.columns]
    table["mean_f1"] = table.mean(axis=1)
    return table.reset_index().round(6)


if __name__ == "__main__":
    out = ROOT / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    matched_chi2().to_csv(out / "chi2_matched_train_cv.csv", index=False)
    pd.concat([grouped_search(t) for t in ("grievance", "language")]).to_csv(
        out / "grouped_train_cv.csv", index=False)

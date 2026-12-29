"""SAMVAAD sparse-safe reducers. Caller must fit only on the current training fold."""
import numpy as np
from scipy import sparse
from sklearn.feature_selection import chi2
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits


def presence_mi(X,y):
    # Counts for 2 x class tables, vectorized over features.
    X = sparse.csr_matrix(X,copy=True)
    X.sum_duplicates()
    X.eliminate_zeros()
    X.data = np.ones(X.nnz,dtype=np.int32)
    y = np.asarray(y)
    classes = np.unique(y)
    present = np.vstack([np.asarray(X[y==c].sum(axis=0,dtype=np.int64)).ravel() for c in classes])
    class_n = np.array([(y==c).sum() for c in classes])[:,None]
    absent = class_n-present
    n = len(y)
    score = np.zeros(X.shape[1],dtype=np.float64)
    for observed in (present,absent):
        expected = class_n*observed.sum(axis=0)[None,:]/n
        valid = (observed>0)&(expected>0)
        ratio = np.divide(observed,expected,out=np.ones_like(expected,dtype=float),where=valid)
        score += np.sum((observed/n)*np.log2(ratio),axis=0)
    return np.maximum(score,0)


def fit_reducer(X,y,method,k=None,seed=42):
    y = np.asarray(y)
    if X.shape[0]!=len(y): raise ValueError('X/y row mismatch')
    n,d = X.shape
    if method in ('chi2','mi_presence'):
        if k is None: k=512
        values = X.data if sparse.issparse(X) else X
        if not np.isfinite(values).all() or (values<0).any():
            raise ValueError('Nonnegative finite features required')
        scores = chi2(X,y)[0] if method=='chi2' else presence_mi(X,y)
        scores = np.nan_to_num(scores,nan=0.0,posinf=0.0,neginf=0.0)
        # Stable tie-break: original column index. Preserve original feature order.
        selected = np.sort(np.argsort(-scores,kind='stable')[:min(k,d)])
        return {'method':method,'input_dim':d,'output_dim':len(selected),'indices':selected,'scores':scores}
    if method=='svd':
        if k is None: k=128
        k=min(k,n-1,d-1)
        if k<1: raise ValueError('Not enough rows/features for SVD')
        model=TruncatedSVD(n_components=k,n_iter=5,random_state=seed)
    elif method=='pca':
        if sparse.issparse(X): raise ValueError('PCA only for compact dense features here')
        if k is None: k=8
        model=PCA(n_components=min(k,n-1,d),svd_solver='full')
    elif method=='lda':
        if sparse.issparse(X): raise ValueError('LDA only for compact dense features here')
        model=LinearDiscriminantAnalysis(n_components=min(len(np.unique(y))-1,d),solver='svd')
    else: raise ValueError(method)
    with threadpool_limits(limits=2):
        model.fit(X,y) if method=='lda' else model.fit(X)
        width=model.transform(X[:1]).shape[1]
    if width<1: raise ValueError('Degenerate projection')
    return {'method':method,'input_dim':d,'output_dim':width,'model':model}


def transform_reducer(bundle,X):
    if X.shape[1]!=bundle['input_dim']: raise ValueError('Feature dimension mismatch')
    if 'indices' in bundle:
        Z=X[:,bundle['indices']]
        return Z.tocsr() if sparse.issparse(Z) else Z
    with threadpool_limits(limits=2):
        return np.asarray(bundle['model'].transform(X),dtype=np.float32)

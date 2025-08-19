# advanced.py

import pandas as pd
import numpy as np
from scipy import stats
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN


def outlier_removal(df, method="zscore", threshold=3):
    df = df.copy()
    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) == 0:
        return df
    if method == "zscore":
        z_scores = np.abs(stats.zscore(df[numeric_cols]))
        return df[(z_scores < threshold).all(axis=1)]
    elif method == "isolationforest":
        iso_forest = IsolationForest(contamination=0.05)
        preds = iso_forest.fit_predict(df[numeric_cols])
        return df[preds != -1]
    elif method == "dbscan":
        clusterer = DBSCAN(eps=3, min_samples=5)
        preds = clusterer.fit_predict(df[numeric_cols])
        return df[clusterer.labels_ != -1]
    else:
        raise ValueError(f"Unknown outlier detection method: {method}")


def encode_labels(df, obj_cols):
    df = df.copy()
    le = LabelEncoder()
    for col in obj_cols:
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def smote_balance(df, target_col):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    return pd.concat([X_res, y_res], axis=1)


def apply_pca(df, n_components=2):
    df = df.copy()
    pca = PCA(n_components=n_components)
    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns found for PCA.")
    principal_components = pca.fit_transform(df[numeric_cols])
    return pd.DataFrame(principal_components, columns=[f"PC{i+1}" for i in range(n_components)])
import pandas as pd


def get_outlier_mask(df, features, k=1.5):
    mask = pd.Series(False, index=df.index)

    for f in features:
        q1, q3 = df[f].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        feature_mask = (df[f] < lower) | (df[f] > upper)
        mask = mask | feature_mask

    return mask

def get_outliers(df, features, k=1.5):
    mask = get_outlier_mask(df, features, k)
    return df[mask]

def get_outliers_by_label(df, features, k=1.5, label_col="Label"):
    outlier_indices = []

    for _, group in df.groupby(label_col):
        mask = get_outlier_mask(group, features, k)
        outlier_indices.extend(group[mask].index)

    return df.loc[outlier_indices]
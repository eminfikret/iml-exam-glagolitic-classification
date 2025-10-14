import numpy as np
import pandas as pd

def get_unique_sample(df, random=False):
    samples = []
    for lbl in df["Label"].unique():
        indices = df.index[df["Label"] == lbl].to_numpy()
        idx = np.random.choice(indices) if random else indices[0]
        samples.append(df.loc[idx])
    return pd.DataFrame(samples)
# .reset_index(drop=True)
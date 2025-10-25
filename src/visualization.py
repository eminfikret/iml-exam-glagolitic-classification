import math
import numpy as np
import seaborn as sns

from matplotlib import pyplot as plt
from skimage.measure import find_contours

from src.measure import get_max_region
from src.preprocessing import get_outlier_mask
from src.utils import get_unique_sample


# TODO: break downn methods

# TODO: simplify this method, unique sample can be done outside
def show_sample(df, col="Image", overlay_fn=None, unique_sample=True, show_index=False):
    if unique_sample:
        df = get_unique_sample(df)

    n = len(df)
    cols, rows = 6, int(np.ceil(n / 6))
    fig, axes = plt.subplots(rows, cols, figsize=(2*cols, 2*rows))
    axes = axes.ravel()

    for i, row in enumerate(df.itertuples()):
        ax = axes[i]
        ax.imshow(getattr(row, col), cmap="gray")
        
        if show_index:
            ax.set_title(f"{row.Index}: {row.Label}")
        else:
            ax.set_title(row.Label)

        if overlay_fn:
            overlay_fn(ax, getattr(row, col), row.Label)

    for j in range(i+1, rows*cols):
        axes[j].axis("off")

    plt.tight_layout(); plt.show()

# TODO: remove this method, use get_outliers and show_sample separately
def show_outliers(df, feature_cols=None, overlay_fn=None, k=1.5):
    mask = get_outlier_mask(df, feature_cols, k)
    outliers = df[mask]
    print(f"Found {len(outliers)} total outliers across {len(feature_cols)} features")
    if len(outliers) > 0:
        show_sample(outliers, overlay_fn=overlay_fn, unique_sample=False, show_index=True)


# ref chatgpt
def overlay_features(ax, image, label):
    region = get_max_region(image)

    ax.imshow(image, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xlim([0, image.shape[1]])
    ax.set_ylim([image.shape[0], 0])

    if region is None:
        ax.set_title(f"{label} (empty)", fontsize=8, color="red")
        return

    minr, minc, maxr, maxc = region.bbox
    r_height = maxr - minr
    r_width  = maxc - minc

    rect = plt.Rectangle(
        (minc, minr),
        r_width,
        r_height,
        fill=False,
        edgecolor="red",
        linewidth=1.5
    )
    ax.add_patch(rect)

    for contour in find_contours(region.image, 0.5):
        ax.plot(contour[:, 1] + minc, contour[:, 0] + minr, color="yellow", linewidth=1)

    aspect_ratio = r_width / r_height if r_height > 0 else 0
    ax.set_title(
        f"{label}\n"
        f"Area={region.area}, Perim={int(region.perimeter)}\n"
        f"Ext={region.extent:.2f}, AR={aspect_ratio:.2f}",
        fontsize=7,
        color="blue"
    )


def plot_feature_differences(df, feature_cols, label_col="Label", agg="mean"):
    rows, cols = math.ceil(len(feature_cols) / 2), 2
    fig, axes = plt.subplots(rows, cols, figsize=(12, 15))
    axes = axes.ravel()

    grouped = getattr(df.groupby(label_col)[feature_cols], agg)()

    for idx, fname in enumerate(feature_cols):
        values = grouped[fname].values
        axes[idx].bar(range(len(values)), values, tick_label=grouped.index)
        axes[idx].set_title(fname)
        axes[idx].tick_params(axis="x", rotation=90)

    for j in range(len(feature_cols), rows*cols):
        axes[j].axis("off")

    plt.tight_layout()
    plt.show()

def plot_feature_distributions(df, feature_cols=None, label_col="Label", kind="strip"):
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in ["Image", label_col]]

    for col in feature_cols:
        plt.figure(figsize=(12, 5))
        
        if kind == "strip":
             # suggested by chatgpt
            sns.stripplot(x=label_col, y=col, data=df)
        elif kind == "box":
            sns.boxplot(x=label_col, y=col, data=df)
        else:
            raise ValueError(f"Unknown kind: {kind}")
        
        plt.title(f"{col} per {label_col}")
        plt.ylabel(col)
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.show()

def plot_feature_histograms(df, feature_cols=None, label_col="Label", kind="hist"):
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in ["Image", label_col]]

    for col in feature_cols:
        plt.figure(figsize=(12, 5))

        if kind == "hist":
            sns.histplot(data=df, x=col, hue=label_col, kde=False, bins=20)
        elif kind == "kde":
            # suggested by chatgpt
            sns.kdeplot(data=df, x=col, hue=label_col, fill=True)
        else:
            raise ValueError(f"Unknown kind: {kind}")
        
        plt.title(f"{col} distribution by {label_col}")
        plt.xlabel(col)
        plt.tight_layout()
        plt.show()

def plot_feature_pairplot(df, feature_cols=None, label_col="Label"):
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in ["Image", label_col]]

    # suggested by teacher
    sns.pairplot(df[feature_cols + [label_col]], hue=label_col, corner=True)
    plt.suptitle("Pairplot of Feature Relationships", y=1.02)
    plt.show()

def plot_feature_correlation(df, feature_cols=None):
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in ["Image", "Label"]]

    corr = df[feature_cols].corr()
    plt.figure(figsize=(12, 5))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.show()
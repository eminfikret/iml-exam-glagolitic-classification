# TODO: refactor and clean up the code
import json
import os
import numpy as np
import pandas as pd
from joblib import load
from skimage.io import imread
from skimage.color import rgb2gray
from skimage.filters import gaussian, threshold_otsu
from skimage.morphology import (
    remove_small_objects, opening, closing, disk, convex_hull_image
)
from skimage.util import invert
from skimage.measure import label as skilabel, regionprops
from skimage.measure import perimeter as sk_perimeter
from skimage.transform import resize


class GlagoliticModel:
    def __init__(self):
        base_dir = os.path.dirname(__file__)
        models_dir = os.path.join(base_dir, "..", "models")
        self.model = load(os.path.join(models_dir, "best_model.joblib"))
        self.scaler = load(os.path.join(models_dir, "scaler.joblib"))

        self.top_features = [
            "Holes", "Perimeter", "Convexity", "CentroidYRel", "CentroidXRel",
            "SymmetryTB", "Eccentricity", "SymmetryLR", "AspectRatio", "Area"
        ]

    def get_max_region(self, image):
        labeled_img = skilabel(image)

        if labeled_img.max() == 0:
            return None
        
        return max(regionprops(labeled_img), key=lambda region: region.area)

    def preprocess_image(self, img):
        if img.shape[-1] == 4:
            rgb, alpha = img[..., :3], img[..., 3]
            alpha = alpha / 255 if alpha.max() > 1 else alpha
            white_bg = np.ones_like(rgb)
            img = rgb * alpha[..., np.newaxis] + white_bg * (1 - alpha[..., np.newaxis])
        else:
            img = img[..., :3]

        img = rgb2gray(img)
        img = gaussian(img, sigma=1)
        img = img > threshold_otsu(img)
        img = remove_small_objects(img)
        img = opening(img, disk(2))
        img = closing(img, disk(2))
        img = invert(img)
        return img.astype(bool)

    def center_and_resize(self, img, target_size=(128, 128), max_symbol_size=96):
        r = self.get_max_region(img)
        if r is None:
            return img
        minr, minc, maxr, maxc = r.bbox
        cropped = img[minr:maxr, minc:maxc]

        h, w = cropped.shape
        scale = max_symbol_size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        resized = resize(cropped, (new_h, new_w))

        canvas = np.zeros(target_size)
        top = (target_size[0] - new_h) // 2
        left = (target_size[1] - new_w) // 2
        canvas[top:top+new_h, left:left+new_w] = resized
        return canvas > 0.5


    def extract_features(self, img):
        r = self.get_max_region(img)
        if r is None:
            return pd.Series({k: 0 for k in self.top_features})

        minr, minc, maxr, maxc = r.bbox
        height, width = maxr - minr, maxc - minc
        aspect_ratio = width / height if height > 0 else 0
        holes = 1 - r.euler_number
        centroidy_rel = (r.centroid[0] - height / 2) / height
        centroidx_rel = (r.centroid[1] - width / 2) / width
        img_flip_lr = np.fliplr(img)
        img_flip_tb = np.flipud(img)
        symmetry_lr = 1 - np.sum(np.logical_xor(img, img_flip_lr)) / np.sum(img)
        symmetry_tb = 1 - np.sum(np.logical_xor(img, img_flip_tb)) / np.sum(img)
        region_mask = img[minr:maxr, minc:maxc]
        convex_mask = convex_hull_image(region_mask)
        convex_perimeter = sk_perimeter(convex_mask)
        convexity = r.perimeter / convex_perimeter if convex_perimeter > 0 else 0

        feats = {
            "Holes": holes,
            "Perimeter": r.perimeter,
            "Convexity": convexity,
            "CentroidYRel": centroidy_rel,
            "CentroidXRel": centroidx_rel,
            "SymmetryTB": symmetry_tb,
            "Eccentricity": r.eccentricity,
            "SymmetryLR": symmetry_lr,
            "AspectRatio": aspect_ratio,
            "Area": r.area
        }

        return pd.Series(feats)


    def predict_image(self, file):
        img = imread(file)
        img = self.preprocess_image(img)
        img = self.center_and_resize(img)
        feats = self.extract_features(img)
        X = pd.DataFrame([feats[self.top_features]], columns=self.top_features)
        X_scaled = pd.DataFrame(self.scaler.transform(X), columns=self.top_features)

        label = self.model.predict(X_scaled)[0]

        # in case the model is also traing with probability=True
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X_scaled)
            confidence = float(np.max(proba))
        elif hasattr(self.model, "decision_function"):
            score = self.model.decision_function(X_scaled)
            if isinstance(score, np.ndarray):
                score = np.array(score).flatten()
                score = np.max(np.abs(score))
            confidence = float(1 / (1 + np.exp(-score)))
        else:
            confidence = 1.0

        return json.dumps({
            "label": str(label),
            "accuracy": confidence
        })
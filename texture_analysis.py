"""
texture_analysis.py
Computes texture descriptors (GLCM-based) for the lesion patch.
"""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops


def texture_features(img_rgb, mask):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return {}
    minx, maxx = xs.min(), xs.max()
    miny, maxy = ys.min(), ys.max()
    patch = gray[miny:maxy + 1, minx:maxx + 1]
    # Quantize to 8 levels
    patch_q = (patch / 32).astype(np.uint8)
    distances = [1]
    angles = [0]
    glcm = graycomatrix(patch_q, distances=distances, angles=angles, levels=8, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    return {'contrast': float(contrast), 'homogeneity': float(homogeneity), 'energy': float(energy)}
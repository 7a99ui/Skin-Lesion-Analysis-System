"""
shape_analysis.py
Preprocessing, hair removal, lesion segmentation and shape features.
"""
import cv2
import numpy as np
import imutils
from skimage import morphology
from sklearn.cluster import KMeans


def load_and_preprocess(path, max_dim=1024):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = imutils.resize(img, width=min(max_dim, img.shape[1]))
    return img


def remove_hairs(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, th = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    th = cv2.dilate(th, None, iterations=1)
    inpaint = cv2.inpaint(
        cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR),
        th,
        3,
        cv2.INPAINT_TELEA
    )
    return cv2.cvtColor(inpaint, cv2.COLOR_BGR2RGB)


def segment_lesion(img_rgb, k=2, min_size=500):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    X = lab.reshape((-1, 3)).astype(np.float32)

    km = KMeans(n_clusters=k, random_state=42).fit(X)
    labels = km.labels_.reshape(img_rgb.shape[:2])

    cluster_means = []
    for i in range(k):
        mask_i = (labels == i)
        if mask_i.sum() > 0:
            cluster_means.append(lab[:, :, 0][mask_i].mean())
        else:
            cluster_means.append(999)

    lesion_label = int(np.argmin(cluster_means))
    mask = (labels == lesion_label).astype(bool)

    mask = morphology.remove_small_objects(mask, min_size=min_size)
    mask = morphology.remove_small_holes(mask, area_threshold=min_size)
    mask = (mask.astype('uint8') * 255)

    return mask


def compute_shape_features(mask):
    cnts = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    if not cnts:
        return {}

    c = max(cnts, key=cv2.contourArea)

    area = cv2.contourArea(c)
    perimeter = cv2.arcLength(c, True)
    circularity = 4 * np.pi * area / (perimeter * perimeter + 1e-8)

    (x, y, w, h) = cv2.boundingRect(c)
    diameter_px = max(w, h)

    ys = c[:, :, 1].flatten()
    xs = c[:, :, 0].flatten()
    cx, cy = xs.mean(), ys.mean()

    cov = np.cov(xs - cx, ys - cy)
    eigvals, eigvecs = np.linalg.eig(cov)
    angle = np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0]))

    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    h_mask, w_mask = mask.shape
    rotated = cv2.warpAffine(
        mask, M, (w_mask, h_mask),
        flags=cv2.INTER_NEAREST,
        borderValue=0
    )

    ys_nonzero, xs_nonzero = np.where(rotated > 0)
    if len(xs_nonzero) == 0:
        asym_score = 0.0
    else:
        minx, maxx = xs_nonzero.min(), xs_nonzero.max()
        miny, maxy = ys_nonzero.min(), ys_nonzero.max()
        crop = rotated[miny:maxy+1, minx:maxx+1]

        mid = crop.shape[1] // 2
        left = crop[:, :mid]
        right = crop[:, -mid:] if mid > 0 else np.zeros_like(left)

        if left.shape != right.shape:
            minw = min(left.shape[1], right.shape[1])
            left = left[:, :minw]
            right = right[:, -minw:]

        diff = np.sum(np.abs(left.astype(int) - np.fliplr(right).astype(int)))
        asym_score = diff / max(1, crop.size)

    return {
        'area_px': float(area),
        'perimeter_px': float(perimeter),
        'circularity': float(circularity),
        'diameter_px': int(diameter_px),
        'asymmetry': float(asym_score)
    }

"""
color_analysis.py
Functions to describe color composition inside a binary mask.
"""
import numpy as np
from sklearn.cluster import KMeans
import webcolors


def get_css3_names_to_hex():
    """Build a dictionary of CSS3 color names to hex values."""
    # In newer webcolors versions, use the names() function
    try:
        # Try the old way first
        return webcolors.CSS3_NAMES_TO_HEX
    except AttributeError:
        # Build it manually for newer versions
        color_dict = {}
        for name in webcolors.names('css3'):
            try:
                color_dict[name] = webcolors.name_to_hex(name, spec='css3')
            except ValueError:
                pass
        return color_dict


CSS3_NAMES_TO_HEX = get_css3_names_to_hex()


def rgb_to_name(rgb_triplet):
    try:
        return webcolors.rgb_to_name(
            tuple(int(x) for x in rgb_triplet),
            spec='css3'
        )
    except ValueError:
        min_dist = None
        min_name = None
        r, g, b = rgb_triplet
        for name, hexv in CSS3_NAMES_TO_HEX.items():
            rn, gn, bn = webcolors.hex_to_rgb(hexv)
            d = (r - rn) ** 2 + (g - gn) ** 2 + (b - bn) ** 2
            if min_dist is None or d < min_dist:
                min_dist = d
                min_name = name
        return min_name


def analyze_colors(img_rgb, mask, n_colors=4):
    # img_rgb: HxWx3 RGB, mask: HxW uint8 0/255
    pts = img_rgb[mask > 0].reshape(-1, 3)
    if pts.shape[0] == 0:
        return []

    n_clusters = min(n_colors, 6, pts.shape[0])
    km = KMeans(n_clusters=n_clusters, random_state=42).fit(pts)

    labels = km.labels_
    centers = km.cluster_centers_.astype(int)
    counts = np.bincount(labels)

    order = np.argsort(-counts)
    results = []
    total = labels.size

    for idx in order:
        rgb = tuple(int(x) for x in centers[idx].tolist())
        name = rgb_to_name(rgb)
        pct = 100.0 * counts[idx] / total
        results.append({
            'rgb': rgb,
            'name': name,
            'pct': float(pct)
        })

    return results
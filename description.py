"""
description.py
Assembles human-readable English description (clinical-style) from extracted features.
"""


def make_description(color_info, shape_info, texture_info, mask=None):
    lines = []

    if color_info:
        color_lines = []
        for c in color_info:
            color_lines.append(f"{c['pct']:.1f}% {c['name']} (RGB{c['rgb']})")
        lines.append("Color composition: " + "; ".join(color_lines) + ".")
        if len(color_info) >= 3:
            lines.append(f"Color variegation: multiple distinct color components detected ({len(color_info)} clusters).")
        else:
            lines.append("Color variegation: limited (few color clusters).")

    if shape_info:
        lines.append(f"Shape: area ≈ {shape_info['area_px']:.0f} px, diameter ≈ {shape_info['diameter_px']} px.")
        lines.append(f"Border/circularity: circularity={shape_info['circularity']:.3f} (1.0 means perfect circle).")
        asym = shape_info['asymmetry']
        lines.append(f"Asymmetry score (mirror-difference normalized) = {asym:.4f}.")

    if texture_info:
        lines.append(f"Texture (GLCM): contrast={texture_info['contrast']:.3f}, homogeneity={texture_info['homogeneity']:.3f}.")

    clinical = []
    if color_info and len(color_info) >= 3:
        clinical.append("color variegation (concern)")
    if shape_info and shape_info.get('asymmetry', 0) > 0.02:
        clinical.append("noticeable asymmetry")
    if shape_info and shape_info.get('circularity', 1.0) < 0.5:
        clinical.append("irregular border")

    if clinical:
        lines.append("Clinical-style summary: Lesion shows " + ", ".join(clinical) + ".")
    else:
        lines.append("Clinical-style summary: Lesion appears relatively symmetric and uniform in color.")

    return " ".join(lines)

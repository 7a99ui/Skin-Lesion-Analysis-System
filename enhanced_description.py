"""
enhanced_description.py
Generate detailed dermatological descriptions for LLM analysis
"""
import numpy as np
import cv2

def classify_dermatological_color(rgb):
    """Map RGB to dermatological color terms"""
    r, g, b = rgb
    
    # Light colors
    if r > 200 and g > 180 and b > 180:
        return "white/depigmented"
    
    # Pink/Red tones
    if r > 150 and g < 100 and b < 100:
        return "red/erythematous"
    if r > 180 and g > 120 and b > 120:
        return "pink"
    
    # Brown tones (most common in pigmented lesions)
    if r > 100 and g > 60:
        if r > 150 and g > 100:
            return "light brown/tan"
        elif r > 100 and g > 60:
            return "medium brown"
        else:
            return "dark brown"
    
    # Very dark/black
    if r < 60 and g < 60 and b < 60:
        return "black/very dark brown"
    
    # Blue-gray (concerning for melanoma)
    if b > r and b > g and r < 100:
        return "blue-gray (regression)"
    
    return "brown"

def analyze_color_distribution(img_rgb, mask, centers, labels):
    """Analyze spatial distribution of colors"""
    # Get lesion center
    ys, xs = np.where(mask > 0)
    center_y, center_x = ys.mean(), xs.mean()
    
    # Calculate radial distance for each pixel
    y_coords, x_coords = np.where(mask > 0)
    distances = np.sqrt((y_coords - center_y)**2 + (x_coords - center_x)**2)
    max_dist = distances.max()
    
    # Classify as central (inner 50%) or peripheral
    distribution = {}
    for i, center_rgb in enumerate(centers):
        color_mask = (labels == i)
        color_distances = distances[color_mask]
        
        central_count = np.sum(color_distances < max_dist * 0.5)
        peripheral_count = np.sum(color_distances >= max_dist * 0.5)
        
        total = central_count + peripheral_count
        if total > 0:
            distribution[i] = {
                'central_pct': 100 * central_count / total,
                'peripheral_pct': 100 * peripheral_count / total
            }
    
    return distribution

def assess_border_quality(mask):
    """Assess border definition and characteristics"""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {}
    
    contour = max(contours, key=cv2.contourArea)
    
    # Analyze border smoothness by looking at curvature changes
    perimeter = cv2.arcLength(contour, True)
    
    # Approximate polygon to measure irregularity
    epsilon = 0.02 * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True)
    
    # More vertices = more irregular
    irregularity_score = len(approx) / perimeter * 1000
    
    # Analyze border blur by checking gradient at edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    dilated = cv2.dilate(mask, kernel, iterations=1)
    eroded = cv2.erode(mask, kernel, iterations=1)
    border_zone = dilated - eroded
    
    # Count pixels in transition zone (indicates blur)
    border_width = np.sum(border_zone > 0) / perimeter
    
    border_definition = "well-defined" if border_width < 3 else "poorly-defined"
    border_regularity = "regular" if irregularity_score < 5 else "irregular"
    if irregularity_score > 10:
        border_regularity = "highly irregular/notched"
    
    return {
        'definition': border_definition,
        'regularity': border_regularity,
        'irregularity_score': float(irregularity_score),
        'border_width': float(border_width)
    }

def analyze_texture_patterns(img_rgb, mask):
    """Analyze surface texture patterns"""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    lesion_patch = gray[mask > 0]
    
    # Variance indicates texture complexity
    texture_variance = float(np.var(lesion_patch))
    
    # Edge detection within lesion for network/pattern analysis
    edges = cv2.Canny(gray, 50, 150)
    lesion_edges = edges[mask > 0]
    edge_density = float(np.sum(lesion_edges > 0) / len(lesion_edges))
    
    # Interpret patterns
    if edge_density > 0.15:
        pattern = "reticular/network pattern visible"
    elif edge_density > 0.05:
        pattern = "irregular pigmentation pattern"
    else:
        pattern = "homogeneous pigmentation"
    
    if texture_variance > 1000:
        surface = "highly textured/varied"
    elif texture_variance > 500:
        surface = "moderately textured"
    else:
        surface = "smooth/uniform"
    
    return {
        'pattern': pattern,
        'surface': surface,
        'texture_variance': texture_variance,
        'edge_density': edge_density
    }

def calculate_abcde_risk(colors, shape, border, size_mm):
    """Calculate ABCDE melanoma risk factors"""
    risk_factors = []
    
    # A - Asymmetry
    if shape['asymmetry'] > 30:
        risk_factors.append("A: Significant asymmetry detected")
    
    # B - Border irregularity
    if border['irregularity_score'] > 8:
        risk_factors.append("B: Highly irregular border")
    elif shape['circularity'] < 0.3:
        risk_factors.append("B: Irregular border shape")
    
    # C - Color variegation
    if len(colors) >= 4:
        risk_factors.append("C: Multiple colors present (≥4 distinct tones)")
    
    # Check for concerning color combinations
    color_names = [classify_dermatological_color(c['rgb']) for c in colors]
    if any('black' in c for c in color_names):
        risk_factors.append("C: Black pigmentation present")
    if any('blue-gray' in c for c in color_names):
        risk_factors.append("C: Blue-gray areas (possible regression)")
    
    # D - Diameter
    if size_mm and size_mm > 6:
        risk_factors.append(f"D: Diameter > 6mm ({size_mm:.1f}mm)")
    
    return risk_factors

def make_enhanced_description(colors, shape, texture, mask, border_info, 
                              color_distribution, pixels_per_mm=None):
    """
    Generate enhanced dermatological description for LLM analysis
    
    Args:
        pixels_per_mm: Calibration factor (if known). Default assumes ~10 pixels/mm
    """
    if pixels_per_mm is None:
        pixels_per_mm = 10  # Default assumption
    
    # Calculate size in mm
    diameter_mm = shape['diameter_px'] / pixels_per_mm
    area_mm2 = shape['area_px'] / (pixels_per_mm ** 2)
    
    # Classify colors in medical terms
    color_descriptions = []
    for i, c in enumerate(colors):
        derm_color = classify_dermatological_color(c['rgb'])
        dist = color_distribution.get(i, {})
        
        location = ""
        if dist:
            if dist['central_pct'] > 70:
                location = " (predominantly central)"
            elif dist['peripheral_pct'] > 70:
                location = " (predominantly peripheral)"
            else:
                location = " (mixed distribution)"
        
        color_descriptions.append(
            f"{derm_color} {c['pct']:.1f}%{location}"
        )
    
    # Assess symmetry
    if shape['asymmetry'] > 40:
        asymmetry_desc = "markedly asymmetric"
    elif shape['asymmetry'] > 25:
        asymmetry_desc = "moderately asymmetric"
    else:
        asymmetry_desc = "relatively symmetric"
    
    # Calculate risk factors
    risk_factors = calculate_abcde_risk(colors, shape, border_info, diameter_mm)
    
    # Build comprehensive description
    description = f"""DERMATOLOGICAL LESION ANALYSIS:

MORPHOLOGY:
- Size: Approximately {diameter_mm:.1f}mm diameter, {area_mm2:.1f}mm² area
- Shape: {asymmetry_desc} with {border_info['regularity']} borders
- Border definition: {border_info['definition']}
- Overall circularity: {shape['circularity']:.3f} (1.0 = perfect circle)

COLOR ANALYSIS:
- Number of distinct color zones: {len(colors)}
- Color composition: {'; '.join(color_descriptions)}
- Color pattern: {'Variegated (multiple distinct colors)' if len(colors) >= 3 else 'Relatively uniform'}

SURFACE & TEXTURE:
- Pigmentation pattern: {texture['pattern']}
- Surface appearance: {texture['surface']}
- Texture complexity score: {texture['texture_variance']:.1f}

BORDER CHARACTERISTICS:
- Border regularity: {border_info['regularity']}
- Border definition: {border_info['definition']}
- Irregularity score: {border_info['irregularity_score']:.2f}

ASYMMETRY ASSESSMENT:
- Asymmetry score: {shape['asymmetry']:.1f}
- Classification: {asymmetry_desc}

ABCDE MELANOMA RISK FACTORS:
"""
    
    if risk_factors:
        for factor in risk_factors:
            description += f"⚠️  {factor}\n"
    else:
        description += "- No major ABCDE risk factors detected\n"
    
    description += f"""
SUMMARY FOR CLINICAL CORRELATION:
This lesion presents with {len(colors)} distinct color zones, {border_info['regularity']} borders, 
and {asymmetry_desc} morphology. {'Multiple concerning features warrant further evaluation.' if len(risk_factors) >= 2 else 'Clinical correlation recommended for definitive diagnosis.'}

NOTE: This is an automated image analysis. Clinical evaluation by a dermatologist 
is essential for accurate diagnosis and management decisions.
"""
    
    return description
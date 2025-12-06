#!/usr/bin/env python3
"""
main.py
Entry point: runs the full pipeline and prints/saves a detailed dermatological description.
Usage: python main.py images/lesion.jpg [--pixels-per-mm 10]
"""

import sys
import os
import argparse
import cv2
from sklearn.cluster import KMeans
import numpy as np
from datetime import datetime

from color_analysis import analyze_colors
from shape_analysis import compute_shape_features, load_and_preprocess, remove_hairs, segment_lesion
from enhanced_description import (
    make_enhanced_description, 
    assess_border_quality,
    analyze_color_distribution,
    analyze_texture_patterns
)


def create_output_directory(base_dir="outputs"):
    """Create output directory with timestamp"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(base_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)
    return output_dir


def save_debug_images(img_rgb, mask, output_dir, image_name="lesion"):
    """Save debug images showing input and segmentation mask"""
    # img_rgb is RGB
    debug_bgr = cv2.cvtColor(img_rgb.copy(), cv2.COLOR_RGB2BGR)
    
    # Save files in output directory
    input_path = os.path.join(output_dir, f"{image_name}_input.jpg")
    mask_path = os.path.join(output_dir, f"{image_name}_mask.png")
    overlay_path = os.path.join(output_dir, f"{image_name}_overlay.jpg")
    
    cv2.imwrite(input_path, debug_bgr)
    cv2.imwrite(mask_path, mask)
    
    # Create overlay visualization
    overlay = debug_bgr.copy()
    mask_colored = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    mask_colored[:, :, 0] = 0  # Remove blue channel
    mask_colored[:, :, 1] = 0  # Remove green channel
    overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
    cv2.imwrite(overlay_path, overlay)
    
    print(f"\n[Debug images saved to: {output_dir}/]")
    print(f"  - {image_name}_input.jpg")
    print(f"  - {image_name}_mask.png")
    print(f"  - {image_name}_overlay.jpg")
    
    return {
        'input': input_path,
        'mask': mask_path,
        'overlay': overlay_path
    }


def run_pipeline(path, pixels_per_mm=10, output_dir=None):
    """
    Run complete lesion analysis pipeline
    
    Args:
        path: Path to lesion image
        pixels_per_mm: Calibration factor for size measurements (default: 10)
        output_dir: Directory to save outputs (default: creates timestamped folder)
    
    Returns:
        Dictionary with description and analysis results
    """
    print(f"\n{'='*70}")
    print(f"ANALYZING: {path}")
    print(f"{'='*70}\n")
    
    # Create output directory
    if output_dir is None:
        output_dir = create_output_directory()
    else:
        os.makedirs(output_dir, exist_ok=True)
    
    print(f"Output directory: {output_dir}\n")
    
    # Load and preprocess image
    print("Step 1/6: Loading and preprocessing image...")
    img = load_and_preprocess(path)
    
    print("Step 2/6: Removing hair artifacts...")
    img_nh = remove_hairs(img)
    
    print("Step 3/6: Segmenting lesion...")
    mask = segment_lesion(img_nh, k=3)
    
    print("Step 4/6: Computing shape features...")
    shape = compute_shape_features(mask)
    
    print("Step 5/6: Analyzing colors...")
    colors = analyze_colors(img_nh, mask, n_colors=4)
    
    print("Step 6/6: Performing enhanced dermatological analysis...")
    
    # Enhanced analyses
    border_info = assess_border_quality(mask)
    texture = analyze_texture_patterns(img_nh, mask)
    
    # Get color spatial distribution
    pts = img_nh[mask > 0].reshape(-1, 3)
    n_clusters = min(len(colors), 4, pts.shape[0])
    if n_clusters > 0:
        km = KMeans(n_clusters=n_clusters, random_state=42).fit(pts)
        color_distribution = analyze_color_distribution(
            img_nh, mask, km.cluster_centers_, km.labels_
        )
    else:
        color_distribution = {}
    
    # Generate enhanced description
    desc = make_enhanced_description(
        colors, shape, texture, mask, 
        border_info, color_distribution,
        pixels_per_mm=pixels_per_mm
    )
    
    # Save debug visualizations
    image_name = os.path.splitext(os.path.basename(path))[0]
    image_paths = save_debug_images(img_nh, mask, output_dir, image_name)
    
    return {
        'description': desc,
        'colors': colors,
        'shape': shape,
        'border': border_info,
        'texture': texture,
        'output_dir': output_dir,
        'image_paths': image_paths
    }


def generate_llm_prompt(enhanced_description):
    """Generate a prompt for LLM analysis"""
    prompt = f"""{enhanced_description}

================================================================================
LLM ANALYSIS REQUEST:
================================================================================

Based on this detailed lesion description, please provide:

1. DIFFERENTIAL DIAGNOSIS:
   - List possible diagnoses ranked by likelihood
   - Consider both benign and malignant possibilities

2. CONCERNING FEATURES:
   - Identify specific features that require attention
   - Explain why each feature is significant

3. BENIGN vs MALIGNANT INDICATORS:
   - Compare this lesion against known patterns
   - Reference melanoma ABCDE criteria
   - Discuss dermoscopic patterns if applicable

4. CLINICAL RECOMMENDATIONS:
   - Suggest appropriate follow-up actions
   - Indicate urgency level (routine monitoring vs urgent evaluation)
   - Recommend biopsy if warranted

5. PATIENT COMMUNICATION:
   - Provide guidance on how to explain findings to the patient
   - Suggest questions the patient might ask

Please provide evidence-based analysis while noting that definitive diagnosis 
requires clinical examination by a qualified dermatologist.
"""
    return prompt


def save_analysis_report(output_dict, output_dir):
    """Save complete analysis to a text file"""
    report_path = os.path.join(output_dir, "analysis_report.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("DERMATOLOGICAL LESION ANALYSIS REPORT\n")
        f.write("="*70 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*70 + "\n\n")
        
        f.write(output_dict['description'])
        f.write("\n\n" + "="*70 + "\n")
        f.write("DETAILED METRICS\n")
        f.write("="*70 + "\n\n")
        
        f.write("COLOR ANALYSIS:\n")
        for c in output_dict['colors']:
            f.write(f"  - {c['name']}: {c['pct']:.1f}% RGB{c['rgb']}\n")
        
        f.write("\nSHAPE METRICS:\n")
        for k, v in output_dict['shape'].items():
            f.write(f"  - {k}: {v}\n")
        
        f.write("\nBORDER METRICS:\n")
        for k, v in output_dict['border'].items():
            f.write(f"  - {k}: {v}\n")
        
        f.write("\nTEXTURE METRICS:\n")
        for k, v in output_dict['texture'].items():
            f.write(f"  - {k}: {v}\n")
        
        f.write("\n" + "="*70 + "\n")
        f.write("OUTPUT FILES:\n")
        f.write("="*70 + "\n")
        for key, path in output_dict['image_paths'].items():
            f.write(f"  - {key}: {os.path.basename(path)}\n")
    
    print(f"\n[Analysis report saved to: {report_path}]")
    return report_path


def main():
    parser = argparse.ArgumentParser(
        description='Analyze skin lesion images for dermatological assessment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py images/lesion.jpg
  python main.py images/lesion.jpg --pixels-per-mm 12
  python main.py images/lesion.jpg --output-dir results/my_analysis
  python main.py images/lesion.jpg --llm-prompt
  python main.py images/lesion.jpg --no-timestamp
        """
    )
    
    parser.add_argument('image_path', help='Path to the lesion image')
    parser.add_argument('--pixels-per-mm', type=float, default=10,
                       help='Calibration: pixels per millimeter (default: 10)')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='Custom output directory (default: outputs/TIMESTAMP)')
    parser.add_argument('--no-timestamp', action='store_true',
                       help='Use output directory without timestamp subdirectory')
    parser.add_argument('--llm-prompt', action='store_true',
                       help='Generate and save LLM analysis prompt')
    
    args = parser.parse_args()
    
    # Check if image exists
    if not os.path.exists(args.image_path):
        print(f"Error: Image file not found: {args.image_path}")
        sys.exit(1)
    
    # Determine output directory
    if args.output_dir:
        if args.no_timestamp:
            output_dir = args.output_dir
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.join(args.output_dir, timestamp)
    else:
        if args.no_timestamp:
            output_dir = "outputs"
        else:
            output_dir = None  # Will create timestamped directory
    
    # Run analysis pipeline
    try:
        output = run_pipeline(args.image_path, args.pixels_per_mm, output_dir)
    except Exception as e:
        print(f"\nError during analysis: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    # Display results
    print('\n' + '='*70)
    print('DERMATOLOGICAL ANALYSIS REPORT')
    print('='*70 + '\n')
    print(output['description'])
    
    # Always save report
    save_analysis_report(output, output['output_dir'])
    
    # Generate LLM prompt if requested
    if args.llm_prompt:
        print('\n' + '='*70)
        print('GENERATING LLM ANALYSIS PROMPT')
        print('='*70 + '\n')
        llm_prompt = generate_llm_prompt(output['description'])
        
        # Save LLM prompt to output directory
        llm_prompt_path = os.path.join(output['output_dir'], "llm_prompt.txt")
        with open(llm_prompt_path, 'w', encoding='utf-8') as f:
            f.write(llm_prompt)
        print(f"[LLM prompt saved to: {llm_prompt_path}]")
    
    print('\n' + '='*70)
    print('ANALYSIS COMPLETE')
    print(f"All outputs saved to: {output['output_dir']}")
    print('='*70 + '\n')


if __name__ == '__main__':
    main()
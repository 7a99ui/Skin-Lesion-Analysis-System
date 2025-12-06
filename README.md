# 🔬 Skin Lesion Analysis System

An automated computer vision pipeline for analyzing skin lesions and generating detailed dermatological descriptions suitable for clinical review and AI-powered analysis.

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/opencv-4.8+-green.svg)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Overview

This system performs comprehensive analysis of skin lesion images using computer vision and machine learning techniques. It extracts clinically relevant features and generates detailed reports following the **ABCDE melanoma detection criteria**.

### Key Features

- 🎨 **Color Analysis** - Identifies distinct color zones with medical terminology
- 📐 **Shape Analysis** - Computes morphological features (area, perimeter, circularity, asymmetry)
- 🔍 **Border Assessment** - Evaluates border regularity and definition
- 🖼️ **Texture Analysis** - Extracts GLCM-based texture features
- ⚠️ **ABCDE Risk Scoring** - Automatic melanoma risk factor detection
- 📊 **Visualization** - Generates debug images and overlays
- 🤖 **LLM-Ready Prompts** - Creates detailed prompts for AI clinical analysis

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/skin-lesion-analysis.git
cd skin-lesion-analysis
```

2. **Create a virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

### Basic Usage

```bash
# Analyze a single image
python main.py images/lesion.jpg

# With custom calibration
python main.py images/lesion.jpg --pixels-per-mm 12

# Generate LLM analysis prompt
python main.py images/lesion.jpg --llm-prompt

# Save to custom directory
python main.py images/lesion.jpg --output-dir results/patient_001
```

## 📁 Project Structure

```
skin_lesion_analysis/
│
├── main.py                      # Main entry point and CLI
├── color_analysis.py            # Color clustering and classification
├── shape_analysis.py            # Morphological analysis
├── texture_analysis.py          # GLCM texture features
├── enhanced_description.py      # Medical description generator
│
├── images/                      # Input images directory
│   └── lesion.jpg              # Sample lesion image
│
├── outputs/                     # Analysis results (auto-created)
│   └── YYYYMMDD_HHMMSS/        # Timestamped results
│       ├── lesion_input.jpg    # Preprocessed image
│       ├── lesion_mask.png     # Segmentation mask
│       ├── lesion_overlay.jpg  # Visualization overlay
│       ├── analysis_report.txt # Detailed report
│       └── llm_prompt.txt      # LLM prompt (optional)
│
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🔧 Command Line Options

```
python main.py <image_path> [options]

Required:
  image_path              Path to the lesion image

Options:
  --pixels-per-mm FLOAT   Calibration factor (default: 10)
  --output-dir DIR        Custom output directory
  --no-timestamp          Skip timestamp in output path
  --llm-prompt            Generate LLM analysis prompt
  -h, --help              Show help message
```

### Examples

```bash
# Basic analysis
python main.py images/lesion.jpg

# High-resolution image with calibration
python main.py images/lesion.jpg --pixels-per-mm 15

# Save to specific directory without timestamp
python main.py images/lesion.jpg --output-dir results/latest --no-timestamp

# Complete analysis with LLM prompt
python main.py images/lesion.jpg --pixels-per-mm 12 --llm-prompt
```

## 📊 Output Format

### Analysis Report

The system generates a comprehensive report including:

1. **Morphological Features**
   - Size (diameter and area in mm)
   - Shape characteristics
   - Border quality assessment
   - Circularity score

2. **Color Analysis**
   - Number of distinct color zones
   - Color distribution (central vs peripheral)
   - Medical color terminology

3. **Texture & Surface**
   - Pigmentation patterns
   - Surface characteristics
   - Texture complexity metrics

4. **ABCDE Risk Assessment**
   - **A**symmetry score
   - **B**order irregularity
   - **C**olor variegation
   - **D**iameter measurement
   - **E**volution (requires multiple images)

### Sample Output

```
DERMATOLOGICAL LESION ANALYSIS:

MORPHOLOGY:
- Size: Approximately 23.5mm diameter, 253.3mm² area
- Shape: markedly asymmetric with irregular borders
- Border definition: poorly-defined
- Overall circularity: 0.152 (1.0 = perfect circle)

COLOR ANALYSIS:
- Number of distinct color zones: 4
- Color composition: medium brown 34.8%; dark brown 30.2%; ...

ABCDE MELANOMA RISK FACTORS:
⚠️  A: Significant asymmetry detected
⚠️  B: Irregular border shape
⚠️  C: Multiple colors present (≥4 distinct tones)
⚠️  D: Diameter > 6mm (23.5mm)
```

## 🧠 Integration with AI Models

The system generates LLM-ready prompts that can be sent to models like:

- **GPT-4** (OpenAI)
- **Claude** (Anthropic)
- **Gemini** (Google)
- **Med-PaLM** (Google Health)

### Example Workflow

```bash
# Generate analysis with LLM prompt
python main.py images/lesion.jpg --llm-prompt

# The LLM prompt is saved to outputs/TIMESTAMP/llm_prompt.txt
# Copy and paste this into your preferred AI model for clinical interpretation
```

## ⚙️ Technical Details

### Image Processing Pipeline

1. **Preprocessing**
   - Resizing to standard dimensions
   - Color space conversion

2. **Hair Removal**
   - Morphological operations
   - Black-hat filtering

3. **Lesion Segmentation**
   - K-means clustering (k=3)
   - Automatic foreground detection

4. **Feature Extraction**
   - Shape: contour analysis, moments
   - Color: K-means clustering (n=4)
   - Texture: GLCM (Gray-Level Co-occurrence Matrix)

### Algorithms Used

- **K-Means Clustering** - Color and segmentation analysis
- **Morphological Operations** - Hair removal and border refinement
- **GLCM** - Texture feature extraction
- **Contour Analysis** - Shape and border characteristics

## 📚 Dependencies

```
numpy>=1.24.0          # Numerical computing
opencv-python>=4.8.0   # Computer vision
scikit-learn>=1.3.0    # Machine learning (K-means)
scikit-image>=0.21.0   # Image processing (GLCM)
webcolors>=1.13        # Color name conversion
```

## 🎯 Clinical Applications

This tool is designed to assist in:

- **Dermatological screening** - Initial lesion assessment
- **Clinical documentation** - Standardized lesion descriptions
- **Telemedicine** - Remote lesion evaluation
- **Research** - Batch analysis of lesion datasets
- **AI-assisted diagnosis** - Generating structured inputs for ML models

## ⚠️ Important Disclaimers

**MEDICAL DISCLAIMER**: This software is for research and educational purposes only. It is NOT a medical device and should NOT be used as the sole basis for clinical decisions.

- ❌ Not FDA approved
- ❌ Not a replacement for professional medical evaluation
- ❌ Results must be reviewed by qualified dermatologists
- ✅ Intended as a screening and documentation tool only

**Always consult qualified healthcare professionals for medical diagnosis and treatment.**

## 🔬 Validation & Accuracy

This system has not been clinically validated. For production use:

- Validate against gold-standard dermoscopy datasets (e.g., ISIC Archive)
- Compare outputs with expert dermatologist assessments
- Conduct clinical trials as per regulatory requirements
- Implement proper quality assurance protocols

## 🛠️ Customization

### Adjusting Color Classification

Edit `enhanced_description.py` → `classify_dermatological_color()` to modify color thresholds.

### Modifying Segmentation

Edit `shape_analysis.py` → `segment_lesion()` to adjust K-means parameters.

### Calibration

Measure a known distance in your images to calculate the correct `pixels_per_mm` ratio:

```bash
# If 100 pixels = 8mm in your image
# pixels_per_mm = 100 / 8 = 12.5
python main.py image.jpg --pixels-per-mm 12.5
```

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Areas for Improvement

- [ ] Deep learning-based segmentation
- [ ] Batch processing scripts
- [ ] Web interface (Flask/Streamlit)
- [ ] Integration with DICOM medical imaging standard
- [ ] Evolution tracking (E in ABCDE) with multi-image comparison
- [ ] Export to HL7 FHIR format
- [ ] Mobile app integration

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

**Project Maintainer**: Your Name
- GitHub: [@yourusername](https://github.com/yourusername)
- Email: your.email@example.com

## 🙏 Acknowledgments

- **ISIC Archive** - International Skin Imaging Collaboration for reference datasets
- **OpenCV Community** - Computer vision tools
- **scikit-learn & scikit-image** - Machine learning and image processing libraries

## 📖 References

1. Argenziano G, et al. (2003). "Dermoscopy of pigmented skin lesions: results of a consensus meeting"
2. Nachbar F, et al. (1994). "The ABCD rule of dermatoscopy"
3. ISIC Archive: https://www.isic-archive.com/
4. Dermoscopy Tutorial: https://dermoscopedia.org/

---

**⭐ If you find this project useful, please consider giving it a star!**

**🐛 Found a bug? [Open an issue](https://github.com/yourusername/skin-lesion-analysis/issues)**

**💡 Have a feature request? [Start a discussion](https://github.com/yourusername/skin-lesion-analysis/discussions)**
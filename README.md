# I2QA - Industrial Image Quality Analyzer

Professional Desktop Application for Non-Reference Image Quality Assessment of Industrial X-ray Images.

![UI Mockup](ui_mockup.png)

## 🎯 Features

### Core Functionality
- **Non-Reference IQA**: No ground truth required
- **Dual Image Comparison**: Before/After enhancement analysis
- **Real-time Metrics**: Instant calculation of 15+ quality metrics
- **Industrial Specialized**: PCB X-ray and Cylinder Battery inspection modes

### UI/UX
- **Modern Dark Theme**: Industrial-grade interface design
- **Synchronized Zoom**: Dual viewers with linked zoom/pan (10% - 800%)
- **Interactive Dashboard**: Real-time matplotlib visualizations
- **Export Options**: PNG, PDF, JSON reports

### Metrics (Non-Reference)

#### Noise Analysis
- Gaussian Noise Estimation (MAD method)
- Wavelet-based Noise Estimation (Donoho-Johnstone)
- Signal-to-Noise Ratio (SNR)

#### Sharpness Metrics
- Laplacian Variance
- Tenengrad (Sobel-based)
- Brenner Gradient
- High-Frequency Content Ratio

#### Edge & Texture
- Edge Density & Strength
- GLCM Contrast/Homogeneity
- Edge Continuity Analysis

#### Industrial Metrics
- **PCB Mode**: Trace coverage, detected lines, gap analysis
- **Battery Mode**: Radial uniformity, layer detection, concentricity

## 🚀 Quick Start

### Installation
```bash
# Clone or download the repository
cd i2qa

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run Application
```bash
python i2qa_gui.py
```

### Basic Usage

1. **Load Images**
   - Click "📂 Open Before" to load original/degraded image
   - Click "📂 Open After" to load AI-enhanced image
   - Or use File menu (Ctrl+O, Ctrl+Shift+O)

2. **Select Image Type**
   - Choose from dropdown: Generic, PCB X-Ray, or Cylinder Battery
   - This enables specialized industrial metrics

3. **Analyze**
   - Press F5 or click "🔍 Analyze"
   - View real-time metrics in left panel
   - Watch progress in status bar

4. **Explore Results**
   - **Left Panel**: Numerical metrics with quality indicators
   - **Right Dashboard**: Visual charts (Radar, Bar, Gauge)
   - **Center**: Compare images with synchronized zoom

5. **Export**
   - Click "📊 Export Dashboard" or use Ctrl+E
   - Save as PNG (300 DPI), PDF, or JSON

## 🎮 Controls

| Shortcut | Action |
|----------|--------|
| `Ctrl+O` | Load Before image |
| `Ctrl+Shift+O` | Load After image |
| `F5` | Run analysis |
| `Ctrl+E` | Export report |
| `Ctrl+F` | Fit to view |
| `Ctrl+Q` | Exit |
| `Mouse Wheel` | Zoom in/out |
| `Click + Drag` | Pan image |

## 📊 Understanding Metrics

### Overall Score (0-100)
- **90-100**: ⭐ Excellent - High quality enhancement
- **70-89**: ✅ Good - Acceptable for production
- **50-69**: ⚠️ Moderate - May need parameter tuning
- **0-49**: ❌ Poor - Review enhancement algorithm

### Key Indicators

**Noise Reduction**
- `Gaussian Noise`: Lower is better (< 5 is excellent)
- `SNR`: Higher is better (> 20 dB is good)

**Sharpness**
- `Tenengrad`: Higher indicates sharper edges
- `High Freq Ratio`: Balance between detail and noise

**Edge Preservation**
- `Edge Density`: Should remain stable or increase slightly
- `Avg Strength`: Higher means better edge definition

## 🔧 Advanced Usage

### Batch Processing
For processing multiple images programmatically:

```python
from industrial_iqa_tool import IndustrialImageQualityAnalyzer

analyzer = IndustrialImageQualityAnalyzer()

# Single image
results = analyzer.analyze_image('image.jpg', image_type='pcb')
print(f"Quality Score: {results['overall_score']:.1f}")

# Compare before/after
before, after, comparison = analyzer.compare_before_after(
    'degraded.jpg', 'enhanced.jpg', 
    image_type='battery',
    save_report='report.json'
)
```

### Integration with Your AI Pipeline
```python
# After your enhancement model
enhanced_image = your_model.predict(noisy_image)

# Analyze quality
analyzer = ImageAnalysisEngine()
metrics = analyzer.analyze(enhanced_image, image_type='pcb')

# Automated decision
if metrics['overall_score'] > 75 and metrics['noise_metrics']['snr_db'] > 20:
    accept_image()
else:
    reject_or_reprocess()
```

## 🏭 Specialized Modes

### PCB X-Ray Inspection
Optimized for:
- Trace continuity analysis
- Solder joint inspection
- Component detection
- Gap/bridge detection

**Key Metrics:**
- Trace coverage ratio
- Detected trace count
- Average trace length
- Gap ratio (quality indicator)

### Cylinder Battery Inspection
Optimized for:
- Electrode alignment
- Layer structure analysis
- Defect detection
- Concentricity measurement

**Key Metrics:**
- Radial uniformity (0-1, higher is better)
- Layer transition count
- Concentricity score

## 📁 File Structure
```
i2qa/
├── i2qa_gui.py              # Main GUI application
├── industrial_iqa_tool.py   # Command-line tool
├── requirements.txt         # Python dependencies
├── ui_mockup.png           # UI preview
└── README.md               # This file
```

## 🛠️ Development

### Architecture
```
IQAApplication (Main Window)
├── MetricsPanel (Left - Qt Widgets)
├── DashboardWidget (Right - Matplotlib)
├── ZoomableGraphicsView (Center x2)
│   ├── QGraphicsScene
│   ├── QGraphicsPixmapItem
│   └── Zoom/Pan handlers
└── AnalysisThread (Background processing)
    └── ImageAnalysisEngine
        ├── Noise analysis
        ├── Sharpness metrics
        ├── Edge detection
        └── Industrial specialized
```

### Customizing Metrics
Edit `ImageAnalysisEngine` class in `i2qa_gui.py`:

```python
def _calculate_overall_score(self, results):
    # Adjust weights here
    weights = {
        'snr': 0.3,
        'sharpness': 0.25,
        'edge': 0.25,
        'texture': 0.2
    }
    # ... calculation
```

## 🐛 Troubleshooting

### Application won't start
- Ensure Python 3.8+ is installed
- Check `pip install -r requirements.txt` completed successfully
- Verify PyQt6 is compatible with your system

### Images not loading
- Supported formats: PNG, JPG, BMP, TIF
- Try converting to PNG if issues persist
- Check file permissions

### Analysis is slow
- Large images (>10MP) may take time
- Consider resizing for preview
- Analysis runs in background thread - UI stays responsive

### Metrics seem incorrect
- Verify `image_type` selection matches your content
- Check if images are properly aligned
- Ensure sufficient contrast in images

## 📝 Citation

If you use this tool in research:
```
I2QA: Industrial Image Quality Analyzer
Non-Reference Quality Assessment for X-ray Inspection
Version 1.0.0
```

## 📄 License

MIT License - Free for commercial and research use.

## 🤝 Contributing

Contributions welcome:
- Additional industrial metrics
- New visualization types
- Performance optimizations
- Bug fixes

---

**Note**: This tool uses Non-Reference Image Quality Assessment (NR-IQA) algorithms. Results are estimates based on statistical analysis and may vary based on image content. Always validate with ground truth when available for critical applications.

#!/usr/bin/env python3
"""
Industrial Image Quality Analyzer (I2QA) - Professional GUI
Non-Reference Image Quality Assessment for Industrial X-ray
PyQt6-based Desktop Application

Features:
- Dual image viewer with synchronized zoom/pan
- Real-time metrics calculation
- Interactive dashboards
- Export reports (PDF/PNG/JSON)
- Batch processing
- Dark industrial theme
"""

import sys
import os
import json
import numpy as np
import cv2
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

# PyQt6 imports
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSplitter, QFrame,
    QSlider, QLineEdit, QComboBox, QProgressBar, QTextEdit,
    QGroupBox, QGridLayout, QTabWidget, QCheckBox, QSpinBox,
    QDoubleSpinBox, QMenuBar, QMenu, QToolBar, QStatusBar,
    QMessageBox, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QGraphicsRectItem, QGraphicsLineItem, QInputDialog, QDialog,
    QDialogButtonBox, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QSizePolicy, QScrollArea, QFrame, QLCDNumber
)
from PyQt6.QtCore import (
    Qt, QThread, pyqtSignal, QTimer, QRectF, QPointF, QSize,
    QSettings, QStandardPaths
)
from PyQt6.QtGui import (
    QImage, QPixmap, QPainter, QColor, QPen, QBrush, QFont,
    QKeySequence, QShortcut, QIcon, QTransform, QWheelEvent,
    QAction, QPalette, QLinearGradient, QFontDatabase
)

# Matplotlib for charts
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# Analysis backend (from previous code)
from scipy import ndimage
from scipy.fft import fft2, fftshift


class ImageAnalysisEngine:
    """Backend analysis engine (Non-Reference IQA)"""

    def analyze(self, image: np.ndarray, image_type: str = 'generic') -> Dict[str, Any]:
        """Complete analysis pipeline"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        results = {
            'timestamp': datetime.now().isoformat(),
            'image_shape': image.shape,
            'noise_metrics': self._analyze_noise(gray),
            'sharpness_metrics': self._analyze_sharpness(gray),
            'edge_metrics': self._analyze_edges(gray),
            'texture_metrics': self._analyze_texture(gray),
            'frequency_metrics': self._analyze_frequency(gray),
            'industrial_metrics': self._analyze_industrial(gray, image_type)
        }

        results['overall_score'] = self._calculate_overall_score(results)
        return results

    def _analyze_noise(self, gray: np.ndarray) -> Dict:
        # Gaussian noise estimate
        median = ndimage.median_filter(gray.astype(np.float64), size=3)
        mad = np.median(np.abs(gray - median))
        gaussian_noise = float(mad * 1.4826)

        # Wavelet estimate
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        wavelet_noise = float(np.median(np.abs(laplacian)) / 0.6745)

        # SNR
        local_mean = cv2.blur(gray.astype(np.float64), (5, 5))
        local_var = cv2.blur(gray.astype(np.float64)**2, (5, 5)) - local_mean**2
        signal_power = np.var(local_mean)
        noise_power = np.mean(local_var[local_var < np.percentile(local_var, 50)])
        snr = 10 * np.log10(signal_power / (noise_power + 1e-9))

        return {
            'gaussian_estimate': gaussian_noise,
            'wavelet_estimate': wavelet_noise,
            'snr_db': float(snr)
        }

    def _analyze_sharpness(self, gray: np.ndarray) -> Dict:
        # Laplacian variance
        lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))

        # Tenengrad
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        tenengrad = float(np.mean(sobelx**2 + sobely**2))

        # Brenner
        brenner = float(np.mean((gray[:, 2:] - gray[:, :-2])**2) + 
                       np.mean((gray[2:, :] - gray[:-2, :])**2))

        return {
            'laplacian_variance': lap_var,
            'tenengrad': tenengrad,
            'brenner_gradient': brenner
        }

    def _analyze_edges(self, gray: np.ndarray) -> Dict:
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.sum(edges > 0) / edges.size)

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)

        avg_strength = float(np.mean(magnitude[edges > 0])) if np.sum(edges > 0) > 0 else 0

        return {
            'edge_density': edge_density,
            'avg_edge_strength': avg_strength,
            'edge_pixels': int(np.sum(edges > 0))
        }

    def _analyze_texture(self, gray: np.ndarray) -> Dict:
        # Simplified GLCM
        gray_q = (gray / 8).astype(np.uint8)
        h, w = gray_q.shape
        glcm = np.zeros((32, 32), dtype=np.float64)

        for i in range(h):
            for j in range(w-1):
                glcm[gray_q[i,j], gray_q[i,j+1]] += 1

        glcm = glcm / (np.sum(glcm) + 1e-9)

        contrast = float(np.sum([[glcm[i,j] * (i-j)**2 for j in range(32)] for i in range(32)]))
        homogeneity = float(np.sum([[glcm[i,j] / (1+abs(i-j)) if i!=j else glcm[i,j] 
                                   for j in range(32)] for i in range(32)]))

        return {'contrast': contrast, 'homogeneity': homogeneity}

    def _analyze_frequency(self, gray: np.ndarray) -> Dict:
        f_transform = fftshift(fft2(gray))
        magnitude = np.abs(f_transform)
        h, w = magnitude.shape

        center_y, center_x = h//2, w//2
        y, x = np.ogrid[:h, :w]
        distance = np.sqrt((x - center_x)**2 + (y - center_y)**2)

        high_mask = distance > (min(h, w) * 0.15)
        high_energy = np.sum(magnitude[high_mask])
        total_energy = np.sum(magnitude)

        return {
            'high_freq_ratio': float(high_energy / (total_energy + 1e-9)),
            'total_energy': float(total_energy)
        }

    def _analyze_industrial(self, gray: np.ndarray, image_type: str) -> Dict:
        if image_type == 'pcb':
            binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 11, 2)
            edges = cv2.Canny(binary, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=20, maxLineGap=10)

            return {
                'trace_coverage': float(np.sum(binary == 255) / binary.size),
                'detected_traces': len(lines) if lines is not None else 0
            }
        elif image_type == 'battery':
            h, w = gray.shape
            center_y, center_x = h//2, w//2
            y, x = np.ogrid[:h, :w]
            r = np.sqrt((x - center_x)**2 + (y - center_y)**2).astype(int)

            radial_sum = np.bincount(r.ravel(), gray.ravel())
            radial_count = np.bincount(r.ravel())
            profile = radial_sum / (radial_count + 1e-9)

            return {
                'radial_uniformity': float(1.0 / (1.0 + np.std(profile))),
                'layers': len(np.where(np.diff(np.sign(np.gradient(profile))))[0])
            }
        return {}

    def _calculate_overall_score(self, results: Dict) -> float:
        noise_score = min(100, max(0, 100 - results['noise_metrics']['gaussian_estimate'] * 5))
        snr_score = min(100, max(0, results['noise_metrics']['snr_db'] * 3))
        sharp_score = min(100, max(0, np.log10(results['sharpness_metrics']['tenengrad'] + 1) * 10))
        edge_score = min(100, results['edge_metrics']['avg_edge_strength'] / 5)

        return float(np.average([noise_score, snr_score, sharp_score, edge_score], 
                               weights=[0.3, 0.3, 0.2, 0.2]))


class ZoomableGraphicsView(QGraphicsView):
    """Custom Graphics View with zoom and pan capabilities"""

    zoomChanged = pyqtSignal(float)
    panChanged = pyqtSignal(QPointF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setRenderHints(QPainter.RenderHint.Antialiasing | 
                           QPainter.RenderHint.SmoothPixmapTransform)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)

        self.pixmap_item = QGraphicsPixmapItem()
        self.scene.addItem(self.pixmap_item)

        self.current_zoom = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 8.0

        self.setStyleSheet("""
            QGraphicsView {
                background-color: #1a1a2e;
                border: 2px solid #16213e;
                border-radius: 5px;
            }
        """)

    def set_image(self, image: np.ndarray):
        """Set numpy array as image"""
        if len(image.shape) == 3:
            h, w, ch = image.shape
            bytes_per_line = ch * w
            qt_image = QImage(image.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        else:
            h, w = image.shape
            qt_image = QImage(image.data, w, h, w, QImage.Format.Format_Grayscale8)

        pixmap = QPixmap.fromImage(qt_image)
        self.pixmap_item.setPixmap(pixmap)
        self.scene.setSceneRect(QRectF(pixmap.rect()))
        self.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.current_zoom = 1.0
        self.zoomChanged.emit(self.current_zoom)

    def wheelEvent(self, event: QWheelEvent):
        """Zoom with mouse wheel"""
        zoom_factor = 1.15
        if event.angleDelta().y() < 0:
            zoom_factor = 1.0 / zoom_factor

        new_zoom = self.current_zoom * zoom_factor
        if self.min_zoom <= new_zoom <= self.max_zoom:
            self.scale(zoom_factor, zoom_factor)
            self.current_zoom = new_zoom
            self.zoomChanged.emit(self.current_zoom)

    def zoom_to_fit(self):
        self.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.current_zoom = 1.0
        self.zoomChanged.emit(self.current_zoom)

    def zoom_in(self):
        self.zoom_to(self.current_zoom * 1.25)

    def zoom_out(self):
        self.zoom_to(self.current_zoom / 1.25)

    def zoom_to(self, zoom_level: float):
        zoom_level = max(self.min_zoom, min(self.max_zoom, zoom_level))
        scale_factor = zoom_level / self.current_zoom
        self.scale(scale_factor, scale_factor)
        self.current_zoom = zoom_level
        self.zoomChanged.emit(self.current_zoom)


class MetricsPanel(QWidget):
    """Left panel showing real-time metrics"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)

        # Title
        title = QLabel("📊 Quality Metrics")
        title.setStyleSheet("""
            QLabel {
                font-size: 16px;
                font-weight: bold;
                color: #00d4ff;
                padding: 10px;
            }
        """)
        layout.addWidget(title)

        # Overall Score (Big display)
        self.score_group = QGroupBox("Overall Score")
        self.score_group.setStyleSheet(self._groupbox_style())
        score_layout = QVBoxLayout()

        self.lcd_score = QLCDNumber()
        self.lcd_score.setDigitCount(5)
        self.lcd_score.setSegmentStyle(QLCDNumber.SegmentStyle.Filled)
        self.lcd_score.setStyleSheet("color: #00ff88; background: #0a0a0a;")
        score_layout.addWidget(self.lcd_score)

        self.score_label = QLabel("Waiting for analysis...")
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.score_label.setStyleSheet("color: #888; font-size: 11px;")
        score_layout.addWidget(self.score_label)

        self.score_group.setLayout(score_layout)
        layout.addWidget(self.score_group)

        # Noise Metrics
        self.noise_group = QGroupBox("🔇 Noise Analysis")
        self.noise_group.setStyleSheet(self._groupbox_style())
        noise_layout = QGridLayout()

        self.noise_labels = {}
        metrics = [
            ('gaussian', 'Gaussian Noise:'),
            ('wavelet', 'Wavelet Noise:'),
            ('snr', 'SNR (dB):')
        ]
        for i, (key, label) in enumerate(metrics):
            lbl = QLabel(label)
            lbl.setStyleSheet("color: #ccc;")
            val = QLabel("--")
            val.setStyleSheet("color: #00d4ff; font-weight: bold;")
            noise_layout.addWidget(lbl, i, 0)
            noise_layout.addWidget(val, i, 1)
            self.noise_labels[key] = val

        self.noise_group.setLayout(noise_layout)
        layout.addWidget(self.noise_group)

        # Sharpness Metrics
        self.sharp_group = QGroupBox("🔍 Sharpness")
        self.sharp_group.setStyleSheet(self._groupbox_style())
        sharp_layout = QGridLayout()

        self.sharp_labels = {}
        metrics = [
            ('laplacian', 'Laplacian Var:'),
            ('tenengrad', 'Tenengrad:'),
            ('brenner', 'Brenner:')
        ]
        for i, (key, label) in enumerate(metrics):
            lbl = QLabel(label)
            lbl.setStyleSheet("color: #ccc;")
            val = QLabel("--")
            val.setStyleSheet("color: #00d4ff; font-weight: bold;")
            sharp_layout.addWidget(lbl, i, 0)
            sharp_layout.addWidget(val, i, 1)
            self.sharp_labels[key] = val

        self.sharp_group.setLayout(sharp_layout)
        layout.addWidget(self.sharp_group)

        # Edge Metrics
        self.edge_group = QGroupBox("📐 Edge Analysis")
        self.edge_group.setStyleSheet(self._groupbox_style())
        edge_layout = QGridLayout()

        self.edge_labels = {}
        metrics = [
            ('density', 'Edge Density:'),
            ('strength', 'Avg Strength:'),
            ('pixels', 'Edge Pixels:')
        ]
        for i, (key, label) in enumerate(metrics):
            lbl = QLabel(label)
            lbl.setStyleSheet("color: #ccc;")
            val = QLabel("--")
            val.setStyleSheet("color: #00d4ff; font-weight: bold;")
            edge_layout.addWidget(lbl, i, 0)
            edge_layout.addWidget(val, i, 1)
            self.edge_labels[key] = val

        self.edge_group.setLayout(edge_layout)
        layout.addWidget(self.edge_group)

        # Industrial Metrics
        self.industrial_group = QGroupBox("🏭 Industrial")
        self.industrial_group.setStyleSheet(self._groupbox_style())
        self.industrial_layout = QGridLayout()
        self.industrial_labels = {}
        self.industrial_group.setLayout(self.industrial_layout)
        layout.addWidget(self.industrial_group)

        layout.addStretch()

    def _groupbox_style(self):
        return """
            QGroupBox {
                color: #00d4ff;
                border: 1px solid #16213e;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
        """

    def update_metrics(self, results: Dict):
        """Update all metric displays"""
        # Overall score
        score = results.get('overall_score', 0)
        self.lcd_score.display(f"{score:.1f}")

        if score >= 80:
            self.score_label.setText("⭐ Excellent Quality")
            self.score_label.setStyleSheet("color: #00ff88; font-weight: bold;")
        elif score >= 60:
            self.score_label.setText("✅ Good Quality")
            self.score_label.setStyleSheet("color: #88ff00;")
        elif score >= 40:
            self.score_label.setText("⚠️ Moderate Quality")
            self.score_label.setStyleSheet("color: #ffaa00;")
        else:
            self.score_label.setText("❌ Poor Quality")
            self.score_label.setStyleSheet("color: #ff4444;")

        # Noise
        noise = results['noise_metrics']
        self.noise_labels['gaussian'].setText(f"{noise['gaussian_estimate']:.2f}")
        self.noise_labels['wavelet'].setText(f"{noise['wavelet_estimate']:.2f}")
        self.noise_labels['snr'].setText(f"{noise['snr_db']:.2f}")

        # Sharpness
        sharp = results['sharpness_metrics']
        self.sharp_labels['laplacian'].setText(f"{sharp['laplacian_variance']:.2e}")
        self.sharp_labels['tenengrad'].setText(f"{sharp['tenengrad']:.2e}")
        self.sharp_labels['brenner'].setText(f"{sharp['brenner_gradient']:.2e}")

        # Edge
        edge = results['edge_metrics']
        self.edge_labels['density'].setText(f"{edge['edge_density']:.4f}")
        self.edge_labels['strength'].setText(f"{edge['avg_edge_strength']:.2f}")
        self.edge_labels['pixels'].setText(f"{edge['edge_pixels']:,}")

        # Industrial
        # Clear old labels
        for i in reversed(range(self.industrial_layout.count())):
            self.industrial_layout.itemAt(i).widget().setParent(None)

        if 'industrial_metrics' in results:
            for i, (key, val) in enumerate(results['industrial_metrics'].items()):
                if isinstance(val, dict):
                    for j, (subkey, subval) in enumerate(val.items()):
                        lbl = QLabel(f"{subkey}:")
                        lbl.setStyleSheet("color: #ccc;")
                        val_lbl = QLabel(f"{subval:.4f}" if isinstance(subval, float) else str(subval))
                        val_lbl.setStyleSheet("color: #ff6b9d; font-weight: bold;")
                        self.industrial_layout.addWidget(lbl, i+j, 0)
                        self.industrial_layout.addWidget(val_lbl, i+j, 1)


class DashboardWidget(QWidget):
    """Right panel with matplotlib charts"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)

        # Toolbar
        toolbar = QHBoxLayout()
        self.export_btn = QPushButton("📊 Export Dashboard")
        self.export_btn.setStyleSheet("""
            QPushButton {
                background-color: #0f3460;
                color: white;
                padding: 8px 15px;
                border-radius: 4px;
                border: 1px solid #16537e;
            }
            QPushButton:hover {
                background-color: #16537e;
            }
        """)
        toolbar.addWidget(self.export_btn)
        toolbar.addStretch()
        layout.addLayout(toolbar)

        # Charts
        self.figure = Figure(figsize=(8, 10), facecolor='#1a1a2e')
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setStyleSheet("background-color: #1a1a2e;")
        layout.addWidget(self.canvas)

        self.axes = []

    def update_dashboard(self, before_results: Dict = None, after_results: Dict = None):
        """Update charts with new data"""
        self.figure.clear()

        if before_results and after_results:
            # Comparison mode
            gs = self.figure.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

            # 1. Noise comparison
            ax1 = self.figure.add_subplot(gs[0, 0])
            self._bar_comparison(ax1, before_results, after_results, 'noise_metrics', 
                                ['gaussian_estimate', 'snr_db'], ['Noise', 'SNR'])
            ax1.set_title('Noise Metrics', color='white', fontsize=10)

            # 2. Sharpness comparison
            ax2 = self.figure.add_subplot(gs[0, 1])
            self._bar_comparison(ax2, before_results, after_results, 'sharpness_metrics',
                                ['tenengrad', 'laplacian_variance'], ['Tenengrad', 'Laplacian'])
            ax2.set_title('Sharpness Metrics', color='white', fontsize=10)

            # 3. Radar chart
            ax3 = self.figure.add_subplot(gs[1, :], polar=True)
            self._radar_chart(ax3, before_results, after_results)

            # 4. Improvement bars
            ax4 = self.figure.add_subplot(gs[2, :])
            self._improvement_bars(ax4, before_results, after_results)

        elif after_results:
            # Single mode
            gs = self.figure.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

            ax1 = self.figure.add_subplot(gs[0, 0])
            self._gauge_chart(ax1, after_results['overall_score'], "Quality Score")

            ax2 = self.figure.add_subplot(gs[0, 1])
            metrics = ['noise_metrics', 'sharpness_metrics', 'edge_metrics']
            values = [
                after_results['noise_metrics']['snr_db'],
                np.log10(after_results['sharpness_metrics']['tenengrad'] + 1),
                after_results['edge_metrics']['edge_density'] * 100
            ]
            colors = ['#ff6b6b', '#4ecdc4', '#ffe66d']
            ax2.bar(metrics, values, color=colors)
            ax2.set_title('Key Metrics', color='white')
            ax2.tick_params(colors='white')

            ax3 = self.figure.add_subplot(gs[1, :])
            categories = ['SNR', 'Sharpness', 'Edges', 'Texture', 'Uniformity']
            values = [
                min(100, after_results['noise_metrics']['snr_db'] * 3),
                min(100, np.log10(after_results['sharpness_metrics']['tenengrad'] + 1) * 10),
                min(100, after_results['edge_metrics']['edge_density'] * 200),
                min(100, after_results['texture_metrics']['contrast'] * 10),
                min(100, after_results.get('industrial_metrics', {}).get('radial_uniformity', 0.5) * 100)
            ]
            ax3.barh(categories, values, color='#00d4ff')
            ax3.set_xlim(0, 100)
            ax3.set_title('Metric Breakdown', color='white')
            ax3.tick_params(colors='white')
            for i, v in enumerate(values):
                ax3.text(v + 2, i, f'{v:.1f}', va='center', color='white')

        self._style_axes()
        self.canvas.draw()

    def _bar_comparison(self, ax, before, after, category, keys, labels):
        x = np.arange(len(labels))
        width = 0.35

        before_vals = [before[category][k] for k in keys]
        after_vals = [after[category][k] for k in keys]

        ax.bar(x - width/2, before_vals, width, label='Before', color='#ff6b6b', alpha=0.8)
        ax.bar(x + width/2, after_vals, width, label='After', color='#4ecdc4', alpha=0.8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, color='white')
        ax.legend(facecolor='#1a1a2e', edgecolor='white', labelcolor='white')
        ax.tick_params(colors='white')
        ax.set_facecolor('#1a1a2e')

    def _radar_chart(self, ax, before, after):
        categories = ['Noise\n(SNR)', 'Sharpness', 'Edge\nStrength', 'Texture', 'Overall']
        N = len(categories)

        def normalize(val, cat):
            if cat == 0:  # SNR
                return min(100, val['noise_metrics']['snr_db'] * 3) / 100
            elif cat == 1:  # Sharpness
                return min(100, np.log10(val['sharpness_metrics']['tenengrad'] + 1) * 10) / 100
            elif cat == 2:  # Edge
                return min(100, val['edge_metrics']['avg_edge_strength']) / 100
            elif cat == 3:  # Texture
                return min(100, val['texture_metrics']['contrast'] * 10) / 100
            else:  # Overall
                return val['overall_score'] / 100

        before_vals = [normalize(before, i) for i in range(N)]
        after_vals = [normalize(after, i) for i in range(N)]

        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]
        before_vals += before_vals[:1]
        after_vals += after_vals[:1]

        ax.plot(angles, before_vals, 'o-', linewidth=2, label='Before', color='#ff6b6b')
        ax.fill(angles, before_vals, alpha=0.25, color='#ff6b6b')
        ax.plot(angles, after_vals, 'o-', linewidth=2, label='After', color='#4ecdc4')
        ax.fill(angles, after_vals, alpha=0.25, color='#4ecdc4')

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, color='white')
        ax.set_facecolor('#1a1a2e')
        ax.legend(facecolor='#1a1a2e', labelcolor='white', loc='upper right')

    def _improvement_bars(self, ax, before, after):
        improvements = [
            (after['noise_metrics']['snr_db'] - before['noise_metrics']['snr_db']) / 
            (before['noise_metrics']['snr_db'] + 1e-9) * 100,
            (after['sharpness_metrics']['tenengrad'] - before['sharpness_metrics']['tenengrad']) /
            (before['sharpness_metrics']['tenengrad'] + 1e-9) * 100,
            (after['edge_metrics']['avg_edge_strength'] - before['edge_metrics']['avg_edge_strength']) /
            (before['edge_metrics']['avg_edge_strength'] + 1e-9) * 100
        ]

        colors = ['#00ff88' if x > 0 else '#ff4444' for x in improvements]
        bars = ax.bar(['SNR Improvement', 'Sharpness Change', 'Edge Change'], 
                     improvements, color=colors, alpha=0.8)

        ax.axhline(y=0, color='white', linestyle='-', linewidth=0.5)
        ax.set_ylabel('Change (%)', color='white')
        ax.tick_params(colors='white')
        ax.set_facecolor('#1a1a2e')

        for bar, val in zip(bars, improvements):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:+.1f}%', ha='center', va='bottom' if height > 0 else 'top',
                   color='white', fontweight='bold')

    def _gauge_chart(self, ax, score, title):
        theta = np.linspace(0, np.pi, 100)
        r = np.ones(100)

        # Background arc
        ax.fill_between(np.cos(theta), np.sin(theta), 0, alpha=0.1, color='gray')

        # Score arc
        score_theta = theta[int(score)] if score < 100 else theta[-1]
        score_idx = int(score)
        ax.fill_between(np.cos(theta[:score_idx]), np.sin(theta[:score_idx]), 0, 
                       alpha=0.6, color='#00ff88' if score > 60 else '#ffaa00')

        ax.text(0, 0.5, f'{score:.1f}', ha='center', va='center', 
               fontsize=30, color='white', fontweight='bold')
        ax.text(0, -0.2, title, ha='center', va='center', 
               fontsize=12, color='white')

        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-0.2, 1.2)
        ax.axis('off')
        ax.set_facecolor('#1a1a2e')

    def _style_axes(self):
        for ax in self.figure.axes:
            ax.set_facecolor('#1a1a2e')
            ax.tick_params(colors='white')
            ax.xaxis.label.set_color('white')
            ax.yaxis.label.set_color('white')
            ax.title.set_color('white')
            for spine in ax.spines.values():
                spine.set_color('#444')


class AnalysisThread(QThread):
    """Background thread for image analysis"""
    finished = pyqtSignal(dict)
    progress = pyqtSignal(int)

    def __init__(self, image: np.ndarray, image_type: str):
        super().__init__()
        self.image = image
        self.image_type = image_type
        self.engine = ImageAnalysisEngine()

    def run(self):
        self.progress.emit(20)
        results = self.engine.analyze(self.image, self.image_type)
        self.progress.emit(100)
        self.finished.emit(results)


class IQAApplication(QMainWindow):
    """Main Application Window"""

    def __init__(self):
        super().__init__()
        self._is_updating_zoom = False  # Flag ngăn recursion
        self.setWindowTitle("I2QA - Industrial Image Quality Analyzer")
        self.setMinimumSize(1400, 900)

        self.before_image: Optional[np.ndarray] = None
        self.after_image: Optional[np.ndarray] = None
        self.before_results: Optional[Dict] = None
        self.after_results: Optional[Dict] = None
        self.current_image_type = 'generic'

        self.setup_ui()
        self.setup_menu()
        self.setup_toolbar()
        self.setup_statusbar()
        self.apply_theme()

        # Load test images if available
        self.load_test_images()

    def setup_ui(self):
        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Main splitter
        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left: Metrics Panel
        self.metrics_panel = MetricsPanel()
        self.metrics_panel.setFixedWidth(300)
        main_splitter.addWidget(self.metrics_panel)

        # Center: Image Viewers
        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(5, 5, 5, 5)

        # Image type selector
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Image Type:"))
        self.type_combo = QComboBox()
        self.type_combo.addItems(['Generic', 'PCB X-Ray', 'Cylinder Battery'])
        self.type_combo.currentTextChanged.connect(self.on_type_changed)
        type_layout.addWidget(self.type_combo)
        type_layout.addStretch()
        center_layout.addLayout(type_layout)

        # Dual viewer splitter
        viewer_splitter = QSplitter(Qt.Orientation.Horizontal)

        # Before viewer
        before_container = QWidget()
        before_layout = QVBoxLayout(before_container)
        before_layout.setContentsMargins(0, 0, 0, 0)

        before_header = QHBoxLayout()
        before_header.addWidget(QLabel("📷 INPUT (Before)"))
        self.load_before_btn = QPushButton("Load Image")
        self.load_before_btn.clicked.connect(lambda: self.load_image('before'))
        before_header.addWidget(self.load_before_btn)
        before_layout.addLayout(before_header)

        self.before_view = ZoomableGraphicsView()
        self.before_view.zoomChanged.connect(self.on_before_zoom_changed)
        before_layout.addWidget(self.before_view)

        # Before zoom controls
        before_zoom = QHBoxLayout()
        self.before_zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.before_zoom_slider.setRange(10, 800)
        self.before_zoom_slider.setValue(100)
        self.before_zoom_slider.valueChanged.connect(self.on_before_slider_changed)
        before_zoom.addWidget(QLabel("Zoom:"))
        before_zoom.addWidget(self.before_zoom_slider)
        self.before_zoom_label = QLabel("100%")
        before_zoom.addWidget(self.before_zoom_label)
        before_layout.addLayout(before_zoom)

        viewer_splitter.addWidget(before_container)

        # After viewer
        after_container = QWidget()
        after_layout = QVBoxLayout(after_container)
        after_layout.setContentsMargins(0, 0, 0, 0)

        after_header = QHBoxLayout()
        after_header.addWidget(QLabel("✨ OUTPUT (After)"))
        self.load_after_btn = QPushButton("Load Image")
        self.load_after_btn.clicked.connect(lambda: self.load_image('after'))
        after_header.addWidget(self.load_after_btn)
        self.analyze_btn = QPushButton("🔍 Analyze")
        self.analyze_btn.setStyleSheet("background-color: #0f3460; color: #00d4ff;")
        self.analyze_btn.clicked.connect(self.run_analysis)
        after_header.addWidget(self.analyze_btn)
        after_layout.addLayout(after_header)

        self.after_view = ZoomableGraphicsView()
        self.after_view.zoomChanged.connect(self.on_after_zoom_changed)
        after_layout.addWidget(self.after_view)

        # After zoom controls
        after_zoom = QHBoxLayout()
        self.after_zoom_slider = QSlider(Qt.Orientation.Horizontal)
        self.after_zoom_slider.setRange(10, 800)
        self.after_zoom_slider.setValue(100)
        self.after_zoom_slider.valueChanged.connect(self.on_after_slider_changed)
        after_zoom.addWidget(QLabel("Zoom:"))
        after_zoom.addWidget(self.after_zoom_slider)
        self.after_zoom_label = QLabel("100%")
        after_zoom.addWidget(self.after_zoom_label)
        after_layout.addLayout(after_zoom)

        viewer_splitter.addWidget(after_container)
        viewer_splitter.setSizes([500, 500])

        center_layout.addWidget(viewer_splitter)
        main_splitter.addWidget(center_widget)

        # Right: Dashboard
        self.dashboard = DashboardWidget()
        self.dashboard.export_btn.clicked.connect(self.export_dashboard)
        main_splitter.addWidget(self.dashboard)

        main_splitter.setSizes([300, 800, 300])
        layout.addWidget(main_splitter)

        # Connect sync checkbox if added
        self.sync_zoom = True

    def setup_menu(self):
        menubar = self.menuBar()
        menubar.setStyleSheet("background-color: #16213e; color: white;")

        # File menu
        file_menu = menubar.addMenu("File")

        load_before = QAction("Load Before Image", self)
        load_before.setShortcut(QKeySequence("Ctrl+O"))
        load_before.triggered.connect(lambda: self.load_image('before'))
        file_menu.addAction(load_before)

        load_after = QAction("Load After Image", self)
        load_after.setShortcut(QKeySequence("Ctrl+Shift+O"))
        load_after.triggered.connect(lambda: self.load_image('after'))
        file_menu.addAction(load_after)

        file_menu.addSeparator()

        export_action = QAction("Export Report", self)
        export_action.setShortcut(QKeySequence("Ctrl+E"))
        export_action.triggered.connect(self.export_dashboard)
        file_menu.addAction(export_action)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.setShortcut(QKeySequence("Ctrl+Q"))
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # View menu
        view_menu = menubar.addMenu("View")

        sync_action = QAction("Synchronize Zoom", self, checkable=True)
        sync_action.setChecked(True)
        sync_action.triggered.connect(lambda checked: setattr(self, 'sync_zoom', checked))
        view_menu.addAction(sync_action)

        fit_action = QAction("Fit to View", self)
        fit_action.setShortcut(QKeySequence("Ctrl+F"))
        fit_action.triggered.connect(self.fit_both)
        view_menu.addAction(fit_action)

        # Analysis menu
        analysis_menu = menubar.addMenu("Analysis")

        run_action = QAction("Run Analysis", self)
        run_action.setShortcut(QKeySequence("F5"))
        run_action.triggered.connect(self.run_analysis)
        analysis_menu.addAction(run_action)

        batch_action = QAction("Batch Processing...", self)
        batch_action.triggered.connect(self.batch_process)
        analysis_menu.addAction(batch_action)

    def setup_toolbar(self):
        toolbar = QToolBar()
        toolbar.setStyleSheet("""
            QToolBar {
                background-color: #16213e;
                border: none;
                padding: 5px;
            }
            QToolButton {
                color: white;
                padding: 5px 10px;
                margin: 2px;
                border-radius: 3px;
            }
            QToolButton:hover {
                background-color: #0f3460;
            }
        """)
        self.addToolBar(toolbar)

        toolbar.addAction("📂 Open Before", lambda: self.load_image('before'))
        toolbar.addAction("📂 Open After", lambda: self.load_image('after'))
        toolbar.addSeparator()
        toolbar.addAction("🔍 Analyze", self.run_analysis)
        toolbar.addSeparator()
        toolbar.addAction("💾 Export", self.export_dashboard)

    def setup_statusbar(self):
        self.statusbar = QStatusBar()
        self.statusbar.setStyleSheet("background-color: #16213e; color: #00d4ff;")
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("Ready - Load images to begin analysis")

        self.progress = QProgressBar()
        self.progress.setMaximumWidth(200)
        self.progress.setVisible(False)
        self.statusbar.addPermanentWidget(self.progress)

    def apply_theme(self):
        self.setStyleSheet("""
            QMainWindow {
                background-color: #0f0f23;
            }
            QWidget {
                background-color: #0f0f23;
                color: #e0e0e0;
                font-family: 'Segoe UI', Arial;
                font-size: 11px;
            }
            QGroupBox {
                border: 1px solid #16213e;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
                font-weight: bold;
                color: #00d4ff;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QPushButton {
                background-color: #16213e;
                border: 1px solid #0f3460;
                padding: 5px 15px;
                border-radius: 3px;
                color: white;
            }
            QPushButton:hover {
                background-color: #0f3460;
                border-color: #00d4ff;
            }
            QComboBox {
                background-color: #16213e;
                border: 1px solid #0f3460;
                padding: 3px;
                border-radius: 3px;
            }
            QSlider::groove:horizontal {
                height: 8px;
                background: #16213e;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #00d4ff;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QLabel {
                color: #ccc;
            }
            QMenuBar {
                background-color: #16213e;
                color: white;
            }
            QMenuBar::item:selected {
                background-color: #0f3460;
            }
            QMenu {
                background-color: #16213e;
                border: 1px solid #0f3460;
            }
            QMenu::item:selected {
                background-color: #0f3460;
            }
        """)

    def load_image(self, which: str):
        """Load image from file"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, f"Open {which.capitalize()} Image", "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"
        )

        if file_path:
            image = cv2.imread(file_path)
            if image is not None:
                if which == 'before':
                    self.before_image = image
                    self.before_view.set_image(image)
                    self.statusbar.showMessage(f"Loaded: {file_path}")
                else:
                    self.after_image = image
                    self.after_view.set_image(image)
                    self.statusbar.showMessage(f"Loaded: {file_path}")
            else:
                QMessageBox.critical(self, "Error", "Failed to load image")

    def load_test_images(self):
        """Load synthetic test images for demo"""
        # Create synthetic PCB-like image
        img = np.ones((512, 512), dtype=np.uint8) * 40

        # Add traces
        for i in range(40, 480, 50):
            cv2.line(img, (40, i), (472, i), 200, 2)
            cv2.line(img, (i, 40), (i, 472), 180, 2)

        # Add components
        for i in range(80, 480, 100):
            for j in range(80, 480, 100):
                cv2.circle(img, (i, j), 12, 220, -1)

        self.before_image = cv2.GaussianBlur(img, (5, 5), 0)
        noise = np.random.normal(0, 20, self.before_image.shape)
        self.before_image = np.clip(self.before_image + noise, 0, 255).astype(np.uint8)

        # Enhanced version
        self.after_image = cv2.bilateralFilter(self.before_image, 9, 75, 75)

        # Convert to BGR for display
        self.before_image = cv2.cvtColor(self.before_image, cv2.COLOR_GRAY2BGR)
        self.after_image = cv2.cvtColor(self.after_image, cv2.COLOR_GRAY2BGR)

        self.before_view.set_image(self.before_image)
        self.after_view.set_image(self.after_image)
        self.statusbar.showMessage("Demo images loaded - Press F5 to analyze")

    def on_type_changed(self, text):
        type_map = {'Generic': 'generic', 'PCB X-Ray': 'pcb', 'Cylinder Battery': 'battery'}
        self.current_image_type = type_map.get(text, 'generic')

    def run_analysis(self):
        """Run analysis on loaded images"""
        if self.after_image is None:
            QMessageBox.warning(self, "Warning", "Please load at least the 'After' image")
            return

        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.statusbar.showMessage("Analyzing...")

        # Analyze after image
        self.analysis_thread = AnalysisThread(self.after_image, self.current_image_type)
        self.analysis_thread.progress.connect(self.progress.setValue)
        self.analysis_thread.finished.connect(self.on_after_analysis_complete)
        self.analysis_thread.start()

    def on_after_analysis_complete(self, results):
        self.after_results = results
        self.metrics_panel.update_metrics(results)
        self.statusbar.showMessage("Analysis complete")
        self.progress.setVisible(False)

        # If we have before image, analyze it too
        if self.before_image is not None:
            self.statusbar.showMessage("Analyzing 'Before' image...")
            self.before_thread = AnalysisThread(self.before_image, self.current_image_type)
            self.before_thread.finished.connect(self.on_before_analysis_complete)
            self.before_thread.start()
        else:
            self.dashboard.update_dashboard(after_results=results)

    def on_before_analysis_complete(self, results):
        self.before_results = results
        self.dashboard.update_dashboard(self.before_results, self.after_results)
        self.statusbar.showMessage("Comparison analysis complete")

    def export_dashboard(self):
        """Export dashboard as image or report"""
        if self.after_results is None:
            QMessageBox.warning(self, "Warning", "No analysis results to export")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Dashboard", "iqa_report.png",
            "PNG Image (*.png);;PDF Document (*.pdf);;JSON Report (*.json)"
        )

        if file_path:
            if file_path.endswith('.json'):
                report = {
                    'before': self.before_results,
                    'after': self.after_results,
                    'export_time': datetime.now().isoformat()
                }
                with open(file_path, 'w') as f:
                    json.dump(report, f, indent=2)
            else:
                self.dashboard.figure.savefig(file_path, dpi=300, bbox_inches='tight',
                                             facecolor='#1a1a2e')
            self.statusbar.showMessage(f"Exported to: {file_path}")

    def batch_process(self):
        """Batch processing dialog"""
        QMessageBox.information(self, "Batch Processing", 
                               "Batch processing feature would open a dialog to process multiple images.\n"
                               "This would generate a CSV report with all metrics.")

    # Zoom synchronization
    def on_before_zoom_changed(self, zoom):
        if self._is_updating_zoom:
            return
        self._is_updating_zoom = True
        
        self.before_zoom_label.setText(f"{zoom*100:.0f}%")
        if self.sync_zoom:
            self.after_view.zoom_to(zoom)
            self.after_zoom_slider.setValue(int(zoom * 100))
    
        self._is_updating_zoom = False

    def on_after_zoom_changed(self, zoom):
        if self._is_updating_zoom:
            return
        self._is_updating_zoom = True
        
        self.after_zoom_label.setText(f"{zoom*100:.0f}%")
        if self.sync_zoom:
            self.before_view.zoom_to(zoom)
            self.before_zoom_slider.setValue(int(zoom * 100))
    
        self._is_updating_zoom = False

    def on_before_slider_changed(self, value):
        zoom = value / 100.0
        self.before_view.zoom_to(zoom)
        if self.sync_zoom:
            self.after_view.zoom_to(zoom)
            self.after_zoom_slider.setValue(value)

    def on_after_slider_changed(self, value):
        zoom = value / 100.0
        self.after_view.zoom_to(zoom)
        if self.sync_zoom:
            self.before_view.zoom_to(zoom)
            self.before_zoom_slider.setValue(value)

    def fit_both(self):
        self.before_view.zoom_to_fit()
        self.after_view.zoom_to_fit()
        self.before_zoom_slider.setValue(100)
        self.after_zoom_slider.setValue(100)


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Set application font
    font = QFont("Segoe UI", 9)
    app.setFont(font)

    window = IQAApplication()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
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
- Batch processing with fuzzy matching
- Dark industrial theme
"""

import sys
import os
import json
import numpy as np
import cv2
import csv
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
    QAbstractItemView, QSizePolicy, QScrollArea, QFrame, QLCDNumber,
    QListWidget, QListWidgetItem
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

# Analysis backend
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
        median = ndimage.median_filter(gray.astype(np.float64), size=3)
        mad = np.median(np.abs(gray - median))
        gaussian_noise = float(mad * 1.4826)

        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        wavelet_noise = float(np.median(np.abs(laplacian)) / 0.6745)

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
        lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        tenengrad = float(np.mean(sobelx**2 + sobely**2))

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
    def __init__(self):
        super().__init__()
        self._is_updating_zoom = False
        self.setWindowTitle("I2QA - Industrial Image Quality Analyzer")
        self.setMinimumSize(1400, 900)

        self.before_list = []
        self.after_list = []
        self.pairs = []
        self.current_pair_idx = -1

        self.before_image = None
        self.after_image = None
        self.before_results = None
        self.after_results = None
        self.current_image_type = 'generic'

        self.setup_ui()
        self.setup_menu()
        self.setup_toolbar()
        self.setup_statusbar()
        self.apply_theme()

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        main_splitter = QSplitter(Qt.Orientation.Horizontal)

        self.metrics_panel = MetricsPanel()
        self.metrics_panel.setFixedWidth(300)
        main_splitter.addWidget(self.metrics_panel)

        center_widget = QWidget()
        center_layout = QVBoxLayout(center_widget)
        center_layout.setContentsMargins(5, 5, 5, 5)

        # === TOP CONTROL BAR ===
        control_layout = QHBoxLayout()
        control_layout.setSpacing(5)  # Giảm khoảng cách giữa các cột

        # Before column - gọn hơn
        before_col = QVBoxLayout()
        before_col.setSpacing(2)  # Giảm spacing
        before_header = QHBoxLayout()
        before_header.addWidget(QLabel("📁 BEFORE"))
        before_header.addStretch()
        before_col.addLayout(before_header)

        self.load_before_btn = QPushButton("Load")
        self.load_before_btn.setMaximumWidth(80)  # Giới hạn width nút
        self.load_before_btn.clicked.connect(self.load_before_folder)
        before_col.addWidget(self.load_before_btn)

        self.before_list_widget = QListWidget()
        self.before_list_widget.setMaximumHeight(60)  # Giảm từ 80 xuống 60
        self.before_list_widget.setStyleSheet("""
            QListWidget { 
                background-color: #16213e; 
                color: white; 
                border: 1px solid #0f3460;
                font-size: 10px;
            }
        """)
        before_col.addWidget(self.before_list_widget)
        control_layout.addLayout(before_col, 1)

        # After column - tương tự
        after_col = QVBoxLayout()
        after_col.setSpacing(2)
        after_header = QHBoxLayout()
        after_header.addWidget(QLabel("📁 AFTER"))
        after_header.addStretch()
        after_col.addLayout(after_header)

        self.load_after_btn = QPushButton("Load")
        self.load_after_btn.setMaximumWidth(80)
        self.load_after_btn.clicked.connect(self.load_after_folder)
        after_col.addWidget(self.load_after_btn)

        self.after_list_widget = QListWidget()
        self.after_list_widget.setMaximumHeight(60)
        self.after_list_widget.setStyleSheet("""
            QListWidget { 
                background-color: #16213e; 
                color: white; 
                border: 1px solid #0f3460;
                font-size: 10px;
            }
        """)
        after_col.addWidget(self.after_list_widget)
        control_layout.addLayout(after_col, 1)

        # Pairs column
        pairs_col = QVBoxLayout()
        pairs_col.setSpacing(2)
        pairs_header = QHBoxLayout()
        pairs_header.addWidget(QLabel("🔗 PAIRS"))
        pairs_header.addStretch()
        pairs_col.addLayout(pairs_header)

        self.analyze_all_btn = QPushButton("🔍 Analyze")
        self.analyze_all_btn.setMaximumWidth(80)
        self.analyze_all_btn.clicked.connect(self.analyze_all_pairs)
        self.analyze_all_btn.setStyleSheet("""
            QPushButton {
                background-color: #0f3460;
                color: #00ff88;
                font-weight: bold;
                font-size: 10px;
                padding: 3px;
            }
        """)
        pairs_col.addWidget(self.analyze_all_btn)

        self.pairs_list_widget = QListWidget()
        self.pairs_list_widget.setMaximumHeight(60)
        self.pairs_list_widget.itemClicked.connect(self.on_pair_selected)
        self.pairs_list_widget.setStyleSheet("""
            QListWidget { 
                background-color: #16213e; 
                color: white; 
                border: 1px solid #0f3460;
                font-size: 10px;
            }
            QListWidget::item:selected {
                background-color: #0f3460;
                color: #00d4ff;
            }
        """)
        pairs_col.addWidget(self.pairs_list_widget)
        control_layout.addLayout(pairs_col, 1)

        # Navigation column - thêm vào sau pairs_col
        nav_col = QVBoxLayout()
        nav_col.setSpacing(2)
        nav_header = QHBoxLayout()
        nav_header.addWidget(QLabel("🔄 NAV"))
        nav_header.addStretch()
        nav_col.addLayout(nav_header)

        nav_buttons = QHBoxLayout()
        self.prev_btn = QPushButton("◀ Prev")
        self.next_btn = QPushButton("Next ▶")
        self.prev_btn.setMaximumWidth(60)
        self.next_btn.setMaximumWidth(60)
        self.prev_btn.clicked.connect(self.show_prev_pair)
        self.next_btn.clicked.connect(self.show_next_pair)
        self.prev_btn.setEnabled(False)
        self.next_btn.setEnabled(False)
        nav_buttons.addWidget(self.prev_btn)
        nav_buttons.addWidget(self.next_btn)
        nav_col.addLayout(nav_buttons)

        # Label hiển thị "1/23"
        self.nav_label = QLabel("0/0")
        self.nav_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        nav_col.addWidget(self.nav_label)

        control_layout.addLayout(nav_col, 0)  # stretch factor 0, không co giãn

        center_layout.addLayout(control_layout)

        # Type selector - một dòng duy nhất, gọn
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Type:"))
        self.type_combo = QComboBox()
        self.type_combo.addItems(['Generic', 'PCB X-Ray', 'Cylinder Battery'])
        self.type_combo.currentTextChanged.connect(self.on_type_changed)
        type_layout.addWidget(self.type_combo)
        type_layout.addStretch()
        center_layout.addLayout(type_layout)

        # Image type selector (nhỏ gọn)
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Type:"))
        self.type_combo = QComboBox()
        self.type_combo.addItems(['Generic', 'PCB X-Ray', 'Cylinder Battery'])
        self.type_combo.currentTextChanged.connect(self.on_type_changed)
        type_layout.addWidget(self.type_combo)
        type_layout.addStretch()
        center_layout.addLayout(type_layout)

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
        before_layout.addLayout(before_header)

        self.before_view = ZoomableGraphicsView()
        self.before_view.zoomChanged.connect(self.on_before_zoom_changed)
        before_layout.addWidget(self.before_view)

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
        after_layout.addLayout(after_header)

        self.after_view = ZoomableGraphicsView()
        self.after_view.zoomChanged.connect(self.on_after_zoom_changed)
        after_layout.addWidget(self.after_view)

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
        viewer_splitter.setSizes([600, 600])

        center_layout.addWidget(viewer_splitter, 1)
        main_splitter.addWidget(center_widget)

        self.dashboard = DashboardWidget()
        self.dashboard.export_btn.clicked.connect(self.export_dashboard)
        main_splitter.addWidget(self.dashboard)

        main_splitter.setSizes([200, 1200, 200])
        layout.addWidget(main_splitter)

        self.sync_zoom = True

    def show_next_pair(self):
        """Chuyển đến pair tiếp theo"""
        if not self.pairs or self.current_pair_idx < 0:
            return
        
        next_idx = self.current_pair_idx + 1
        if next_idx >= len(self.pairs):
            next_idx = 0  # Loop về đầu
        
        self.pairs_list_widget.setCurrentRow(next_idx)
        self.on_pair_selected(self.pairs_list_widget.item(next_idx))

    def show_prev_pair(self):
        """Chuyển đến pair trước đó"""
        if not self.pairs or self.current_pair_idx < 0:
            return
        
        prev_idx = self.current_pair_idx - 1
        if prev_idx < 0:
            prev_idx = len(self.pairs) - 1  # Loop về cuối
        
        self.pairs_list_widget.setCurrentRow(prev_idx)
        self.on_pair_selected(self.pairs_list_widget.item(prev_idx))

    def setup_menu(self):
        menubar = self.menuBar()
        menubar.setStyleSheet("background-color: #16213e; color: white;")

        file_menu = menubar.addMenu("File")

        load_before = QAction("Load Before Folder", self)
        load_before.setShortcut(QKeySequence("Ctrl+O"))
        load_before.triggered.connect(self.load_before_folder)
        file_menu.addAction(load_before)

        load_after = QAction("Load After Folder", self)
        load_after.setShortcut(QKeySequence("Ctrl+Shift+O"))
        load_after.triggered.connect(self.load_after_folder)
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

        view_menu = menubar.addMenu("View")

        sync_action = QAction("Synchronize Zoom", self, checkable=True)
        sync_action.setChecked(True)
        sync_action.triggered.connect(lambda checked: setattr(self, 'sync_zoom', checked))
        view_menu.addAction(sync_action)

        fit_action = QAction("Fit to View", self)
        fit_action.setShortcut(QKeySequence("Ctrl+F"))
        fit_action.triggered.connect(self.fit_both)
        view_menu.addAction(fit_action)

        analysis_menu = menubar.addMenu("Analysis")

        run_action = QAction("Analyze All Pairs", self)
        run_action.setShortcut(QKeySequence("F5"))
        run_action.triggered.connect(self.analyze_all_pairs)
        analysis_menu.addAction(run_action)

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

        toolbar.addAction("📂 Load Before", self.load_before_folder)
        toolbar.addAction("📂 Load After", self.load_after_folder)
        toolbar.addSeparator()
        toolbar.addAction("🔍 Analyze All", self.analyze_all_pairs)
        toolbar.addSeparator()
        toolbar.addAction("💾 Export", self.export_dashboard)
        toolbar.addAction("📊 Export CSV", self.export_csv)

    def setup_statusbar(self):
        self.statusbar = QStatusBar()
        self.statusbar.setStyleSheet("background-color: #16213e; color: #00d4ff;")
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("Ready - Load folders to begin")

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


    def export_csv(self):
        """Export tất cả kết quả ra CSV"""
        if not any(p['analyzed'] for p in self.pairs):
            QMessageBox.warning(self, "Warning", "No analyzed results to export")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export CSV", "iqa_results.csv",
            "CSV Files (*.csv)"
        )
        
        if not file_path:
            return
        
        try:
            with open(file_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Header
                headers = [
                    'Index', 'Filename', 'Match_Type',
                    'Overall_Score', 'SNR_dB', 
                    'Gaussian_Noise', 'Wavelet_Noise',
                    'Tenengrad', 'Laplacian_Var', 'Brenner',
                    'Edge_Density', 'Edge_Strength', 'Edge_Pixels',
                    'Texture_Contrast', 'Texture_Homogeneity',
                    'Before_Path', 'After_Path'
                ]
                
                # Thêm industrial metrics headers nếu có
                writer.writerow(headers)
                
                # Data rows
                for pair in self.pairs:
                    if not pair['analyzed'] or not pair['results']:
                        continue
                    
                    r = pair['results']
                    row = [
                        pair['index'] + 1,
                        pair['name'],
                        pair.get('match_type', 'unknown'),
                        f"{r['overall_score']:.2f}",
                        f"{r['noise_metrics']['snr_db']:.2f}",
                        f"{r['noise_metrics']['gaussian_estimate']:.4f}",
                        f"{r['noise_metrics']['wavelet_estimate']:.4f}",
                        f"{r['sharpness_metrics']['tenengrad']:.2e}",
                        f"{r['sharpness_metrics']['laplacian_variance']:.2e}",
                        f"{r['sharpness_metrics']['brenner_gradient']:.2e}",
                        f"{r['edge_metrics']['edge_density']:.4f}",
                        f"{r['edge_metrics']['avg_edge_strength']:.2f}",
                        r['edge_metrics']['edge_pixels'],
                        f"{r['texture_metrics']['contrast']:.4f}",
                        f"{r['texture_metrics']['homogeneity']:.4f}",
                        pair['before_path'],
                        pair['after_path']
                    ]
                    writer.writerow(row)
            
            self.statusbar.showMessage(f"✓ Exported CSV: {file_path}")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to export CSV:\n{str(e)}")

    def load_before_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select BEFORE Images Folder")
        if not folder:
            return
        
        self.before_list.clear()
        self.before_list_widget.clear()
        
        extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        files = [f for f in os.listdir(folder) 
                 if any(f.lower().endswith(ext) for ext in extensions)]
        files.sort()
        
        for f in files:
            self.before_list.append(os.path.join(folder, f))
            self.before_list_widget.addItem(f)
        
        self.statusbar.showMessage(f"Loaded {len(self.before_list)} BEFORE images")
        self.try_match_pairs()

    def load_after_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select AFTER Images Folder")
        if not folder:
            return
        
        self.after_list.clear()
        self.after_list_widget.clear()
        
        extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff']
        files = [f for f in os.listdir(folder) 
                 if any(f.lower().endswith(ext) for ext in extensions)]
        files.sort()
        
        for f in files:
            self.after_list.append(os.path.join(folder, f))
            self.after_list_widget.addItem(f)
        
        self.statusbar.showMessage(f"Loaded {len(self.after_list)} AFTER images")
        self.try_match_pairs()

    def _normalize_name(self, filename):
        remove_patterns = ['before', 'after', 'enhanced', 'degraded', 
                          'input', 'output', 'original', 'restored',
                          '_before', '_after', '_enhanced', '_degraded',
                          '-before', '-after', '-enhanced', '-degraded',
                          'before_', 'after_', 'enhanced_', 'degraded_',
                          'before.', 'after.', 'enhanced.', 'degraded.']
        
        name = os.path.splitext(filename)[0]
        name = name.lower()
        for pattern in remove_patterns:
            name = name.replace(pattern, '')
        name = ''.join(c for c in name if c.isalnum())
        return name

    def _similarity_score(self, s1, s2):
        if not s1 or not s2:
            return 0.0
        
        m, n = len(s1), len(s2)
        dp = [[0] * (n+1) for _ in range(m+1)]
        
        for i in range(1, m+1):
            for j in range(1, n+1):
                if s1[i-1] == s2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        lcs = dp[m][n]
        return 2 * lcs / (m + n)

    def try_match_pairs(self):
        self.pairs.clear()
        self.pairs_list_widget.clear()

        after_lookup = {}
        for path in self.after_list:
            orig_name = os.path.basename(path)
            norm_name = self._normalize_name(orig_name)
            after_lookup[norm_name] = (orig_name, path)
            digits = ''.join(c for c in norm_name if c.isdigit())
            if digits:
                after_lookup[digits] = (orig_name, path)

        matched_afters = set()

        for before_path in self.before_list:
            before_name = os.path.basename(before_path)
            before_norm = self._normalize_name(before_name)
            before_digits = ''.join(c for c in before_norm if c.isdigit())

            match_found = None
            match_type = 'none'

            if before_norm in after_lookup and after_lookup[before_norm][1] not in matched_afters:
                match_found = after_lookup[before_norm]
                match_type = 'exact'
            elif before_digits and before_digits in after_lookup:
                match_found = after_lookup[before_digits]
                match_type = 'digits'

            if not match_found:
                best_score = 0
                best_match = None
                for after_norm, (after_orig, after_path) in after_lookup.items():
                    if after_path in matched_afters:
                        continue
                    score = self._similarity_score(before_norm, after_norm)
                    if score > 0.6 and score > best_score:
                        best_score = score
                        best_match = (after_orig, after_path)
                if best_match:
                    match_found = best_match
                    match_type = 'fuzzy'

            if match_found:
                after_name, after_path = match_found
                matched_afters.add(after_path)

                self.pairs.append({
                    'index': len(self.pairs),
                    'name': before_name,
                    'before_path': before_path,
                    'after_path': after_path,
                    'before_img': None,
                    'after_img': None,
                    'results': None,
                    'analyzed': False,
                    'match_type': match_type
                })

                icon = '✅' if match_type == 'exact' else '🔢' if match_type == 'digits' else '🔍'
                item = QListWidgetItem(f"{icon} {before_name} ↔ {after_name}")
                item.setData(Qt.ItemDataRole.UserRole, len(self.pairs)-1)
                
                if match_type == 'fuzzy':
                    item.setBackground(QColor('#333300'))
                    item.setToolTip("Fuzzy match - verify manually")
                
                self.pairs_list_widget.addItem(item)

        unmatched = len(self.before_list) - len(self.pairs)
        msg = f"Matched {len(self.pairs)} pairs"
        if unmatched > 0:
            msg += f" ({unmatched} unmatched)"
        self.statusbar.showMessage(msg)

    def analyze_all_pairs(self):
        if not self.pairs:
            QMessageBox.warning(self, "Warning", "No pairs to analyze")
            return
        
        self.progress.setVisible(True)
        self.current_pair_idx = 0
        self.analyze_next_pair()

    def analyze_next_pair(self):
        if self.current_pair_idx >= len(self.pairs):
            self.progress.setVisible(False)
            self.statusbar.showMessage("All pairs analyzed!")
            return
        
        pair = self.pairs[self.current_pair_idx]
        self.statusbar.showMessage(f"Analyzing {pair['name']} ({self.current_pair_idx+1}/{len(self.pairs)})...")
        self.progress.setValue(int((self.current_pair_idx / len(self.pairs)) * 100))
        
        before_img = cv2.imread(pair['before_path'])
        after_img = cv2.imread(pair['after_path'])
        
        if before_img is None or after_img is None:
            self.current_pair_idx += 1
            self.analyze_next_pair()
            return
        
        pair['before_img'] = before_img
        pair['after_img'] = after_img
        
        self.analysis_thread = AnalysisThread(after_img, self.current_image_type)
        self.analysis_thread.finished.connect(lambda r, p=pair: self.on_pair_analyzed(r, p))
        self.analysis_thread.start()

    def on_pair_analyzed(self, results, pair):
        pair['results'] = results
        pair['analyzed'] = True
        
        idx = pair['index']
        item = self.pairs_list_widget.item(idx)
        score = results['overall_score']
        
        icon = '✅' if pair['match_type'] == 'exact' else '🔢' if pair['match_type'] == 'digits' else '🔍'
        item.setText(f"{icon} {pair['name']} | Score: {score:.1f}")
        
        if score >= 80:
            item.setForeground(QColor('#00ff88'))
        elif score >= 60:
            item.setForeground(QColor('#88ff00'))
        else:
            item.setForeground(QColor('#ffaa00'))
        
        self.current_pair_idx += 1
        self.analyze_next_pair()

    def on_pair_selected(self, item):
        pair_idx = item.data(Qt.ItemDataRole.UserRole)
        if pair_idx is None or pair_idx >= len(self.pairs):
            return
        
        # Lưu index hiện tại
        self.current_pair_idx = pair_idx
        pair = self.pairs[pair_idx]
        
        # Cập nhật navigation label (ví dụ: "5/23")
        self.nav_label.setText(f"{pair_idx + 1}/{len(self.pairs)}")
        
        # Enable navigation buttons nếu có nhiều hơn 1 pair
        has_multiple = len(self.pairs) > 1
        self.prev_btn.setEnabled(has_multiple)
        self.next_btn.setEnabled(has_multiple)
        
        # Hiển thị ảnh Before
        if pair['before_img'] is not None:
            self.before_view.set_image(pair['before_img'])
        else:
            img = cv2.imread(pair['before_path'])
            if img is not None:
                pair['before_img'] = img
                self.before_view.set_image(img)
        
        # Hiển thị ảnh After
        if pair['after_img'] is not None:
            self.after_view.set_image(pair['after_img'])
        else:
            img = cv2.imread(pair['after_path'])
            if img is not None:
                pair['after_img'] = img
                self.after_view.set_image(img)
        
        # Hiển thị kết quả nếu đã analyze
        if pair['analyzed'] and pair['results']:
            self.metrics_panel.update_metrics(pair['results'])
            self.dashboard.update_dashboard(after_results=pair['results'])
            
            match_warn = ""
            if pair.get('match_type') == 'fuzzy':
                match_warn = " | ⚠️ Fuzzy match"
            
            self.statusbar.showMessage(
                f"[{pair_idx + 1}/{len(self.pairs)}] {pair['name']} | "
                f"Score: {pair['results']['overall_score']:.1f}{match_warn}"
            )
        else:
            self.statusbar.showMessage(
                f"[{pair_idx + 1}/{len(self.pairs)}] {pair['name']} - Not analyzed yet"
            )

    def on_type_changed(self, text):
        type_map = {'Generic': 'generic', 'PCB X-Ray': 'pcb', 'Cylinder Battery': 'battery'}
        self.current_image_type = type_map.get(text, 'generic')

    def export_dashboard(self):
        if not self.pairs or not any(p['analyzed'] for p in self.pairs):
            QMessageBox.warning(self, "Warning", "No analysis results to export")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Report", "iqa_report.json",
            "JSON Report (*.json);;PNG Image (*.png);;PDF Document (*.pdf)"
        )

        if file_path:
            if file_path.endswith('.json'):
                report = {
                    'pairs': [p for p in self.pairs if p['analyzed']],
                    'export_time': datetime.now().isoformat(),
                    'image_type': self.current_image_type
                }
                with open(file_path, 'w') as f:
                    json.dump(report, f, indent=2, default=str)
            else:
                self.dashboard.figure.savefig(file_path, dpi=300, bbox_inches='tight',
                                             facecolor='#1a1a2e')
            self.statusbar.showMessage(f"Exported to: {file_path}")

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

    font = QFont("Segoe UI", 9)
    app.setFont(font)

    window = IQAApplication()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
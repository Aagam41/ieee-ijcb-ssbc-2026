#!/usr/bin/env python3
"""
GUI for interactive prompt editing + model inference (SSBC Task 1).

Usage:
    python scripts/gui.py --ckpt runs/seg/checkpoints/last.pt
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch
from PIL import Image, ImageQt

from PyQt6.QtCore import Qt, QRectF, QPointF, QThread, pyqtSignal, QSize, QTimer
from PyQt6.QtGui import (
    QAction, QPixmap, QImage, QPainter, QColor, QPen, QBrush, QFont, QIcon,
    QMouseEvent, QKeyEvent, QWheelEvent, QShortcut, QKeySequence,
)
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QSplitter, QPushButton, QLabel, QLineEdit,
    QFileDialog, QScrollArea, QListWidget, QListWidgetItem,
    QMessageBox, QFrame, QGraphicsView, QGraphicsScene,
    QGraphicsRectItem, QGraphicsEllipseItem, QGraphicsPixmapItem,
    QGraphicsItem, QButtonGroup, QRadioButton, QToolBar, QStatusBar,
    QSizePolicy, QProgressBar, QToolButton, QGroupBox, QCheckBox,
    QListView, QAbstractItemView,
)

from data.transforms import build_transforms
from data.preprocessing import derive_points_inside_box
from models import ModelConfig, ScleraSAMSegmenter, ScleraVLMSegmenter


MODEL_SIZE = 512
N_POS = 2
N_NEG = 2
N_POINTS = N_POS + N_NEG
COLOR_POS = QColor(0, 255, 0)      # green
COLOR_NEG = QColor(255, 0, 0)      # red
COLOR_BOX = QColor(255, 0, 0)      # red
COLOR_POS_BRUSH = QBrush(QColor(0, 255, 0, 140))
COLOR_NEG_BRUSH = QBrush(QColor(255, 0, 0, 140))
DEFAULT_TEXT = "sclera region of the human eye, the white area surrounding the iris"


# ── helpers ─────────────────────────────────────────────────────────

def _redim(val: int) -> QPixmap:
    """Build a 16x16 red indicator pixmap."""
    pm = QPixmap(16, 16)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setBrush(QBrush(QColor(255, 0, 0)))
    p.setPen(QPen(QColor(0, 0, 0), 1))
    p.drawEllipse(0, 0, 15, 15)
    p.end()
    return pm


def _greenim(val: int) -> QPixmap:
    pm = QPixmap(16, 16)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setBrush(QBrush(QColor(0, 255, 0)))
    p.setPen(QPen(QColor(0, 0, 0), 1))
    p.drawEllipse(0, 0, 15, 15)
    p.end()
    return pm


def np_to_pixmap(arr: np.ndarray) -> QPixmap | None:
    if arr.ndim == 2:
        h, w = arr.shape
        buf = arr.tobytes()
        qimg = QImage(buf, w, h, w, QImage.Format.Format_Grayscale8)
    elif arr.shape[2] == 3:
        h, w, _ = arr.shape
        buf = arr.tobytes()
        qimg = QImage(buf, w, h, 3 * w, QImage.Format.Format_RGB888)
    elif arr.shape[2] == 4:
        h, w, _ = arr.shape
        buf = arr.tobytes()
        qimg = QImage(buf, w, h, 4 * w, QImage.Format.Format_RGBA8888)
    else:
        return None
    if qimg.isNull():
        return None
    return QPixmap.fromImage(qimg)


def render_overlay(image_rgb: np.ndarray, prob: np.ndarray, thresh: float = 0.5) -> np.ndarray:
    """Create overlay: green mask on image, with 40% alpha."""
    overlay = image_rgb.copy()
    mask = prob > thresh
    overlay[mask] = (overlay[mask] * 0.6 + np.array([0, 255, 0]) * 0.4).astype(np.uint8)
    return overlay


# ── Inference thread ────────────────────────────────────────────────

class InferenceWorker(QThread):
    progress = pyqtSignal(int, int)
    finished_one = pyqtSignal(str, dict)
    all_done = pyqtSignal()
    error_sig = pyqtSignal(str, str)

    def __init__(self, model, items: list[dict], transforms, device) -> None:
        super().__init__()
        self.model = model
        self.items = items
        self.transforms = transforms
        self.device = device
        self._cancel = False

    def cancel(self) -> None:
        self._cancel = True

    def run(self) -> None:
        for i, item in enumerate(self.items):
            if self._cancel:
                break
            self.progress.emit(i + 1, len(self.items))
            try:
                res = self._process_one(item)
                self.finished_one.emit(item["path"], res)
            except Exception as exc:
                self.error_sig.emit(item["path"], str(exc))
        if not self._cancel:
            self.all_done.emit()

    def _process_one(self, item: dict) -> dict:
        path = item["path"]
        box = item["box"]
        pts_arr = item["pts_arr"]
        lbl_arr = item["lbl_arr"]
        text = item["text"]

        img_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(str(path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        out_tf = self.transforms(
            image=img_rgb, mask=np.zeros(img_rgb.shape[:2], dtype=np.uint8)
        )
        img_t = out_tf["image"].unsqueeze(0).to(self.device)
        _, _, H, W = img_t.shape

        box_t = torch.tensor(box, dtype=torch.float32).unsqueeze(0).to(self.device)
        pts_t = torch.from_numpy(pts_arr).unsqueeze(0).to(self.device)
        lbl_t = torch.from_numpy(lbl_arr).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(
                image=img_t, boxes=box_t,
                points=pts_t, point_labels=lbl_t,
                texts=[text],
            )
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()

        # box clamping
        box_mask = np.zeros((H, W), dtype=np.float32)
        x0, y0, x1, y1 = box
        x0_i = max(0, int(round(x0)))
        y0_i = max(0, int(round(y0)))
        x1_i = min(W - 1, int(round(x1)))
        y1_i = min(H - 1, int(round(y1)))
        box_mask[y0_i:y1_i + 1, x0_i:x1_i + 1] = 1.0
        prob = prob * box_mask

        binary = (prob > 0.5).astype(np.uint8) * 255

        # Build overlay on the 512x512 padded image
        inv = out_tf["image"].permute(1, 2, 0).cpu().numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        padded_rgb = np.clip((inv * std + mean) * 255, 0, 255).astype(np.uint8)
        overlay = render_overlay(padded_rgb, prob)

        return {"prob": prob, "binary": binary, "overlay": overlay}


# ── Image editor (QGraphicsView) ────────────────────────────────────

MODE_BOX = 0
MODE_POS = 1
MODE_NEG = 2


class EditorView(QGraphicsView):
    """Canvas for editing bounding box and prompt points."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setMinimumSize(400, 400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        # state
        self.mode = MODE_BOX
        self._image_item: QGraphicsPixmapItem | None = None
        self._box_item: QGraphicsRectItem | None = None
        self._point_items: list[QGraphicsEllipseItem] = []
        self._point_labels: list[float] = []
        self._pixmap_512: QPixmap | None = None
        self._image_rgb: np.ndarray | None = None

        # drag state
        self._drag_start: QPointF | None = None
        self._drag_rect: QGraphicsRectItem | None = None

        # current data (in 512×512 coords)
        self.box: list[int] = [0, 0, MODEL_SIZE - 1, MODEL_SIZE - 1]
        self.pts_arr: np.ndarray = np.full((N_POINTS, 2), -1, dtype=np.float32)
        self.lbl_arr: np.ndarray = np.full((N_POINTS,), -1, dtype=np.float32)

        self._init_default_points()

    def _init_default_points(self) -> None:
        """Place 2 pos + 2 neg points for the full-image box."""
        b = self.box
        cx = (b[0] + b[2]) // 2
        cy = (b[1] + b[3]) // 2
        pos = derive_points_inside_box(b, n_points=N_POS)
        neg = [(cx, cy), (cx, max(0, b[1] - 20))]
        all_pts = list(pos) + neg
        for i, (x, y) in enumerate(all_pts):
            if i >= N_POINTS:
                break
            self.pts_arr[i] = [float(x), float(y)]
            self.lbl_arr[i] = 1.0 if i < N_POS else 0.0

    def load_image(self, pixmap_512: QPixmap, image_rgb: np.ndarray) -> None:
        """Set a new image (must be 512×512)."""
        self._scene.clear()
        self._image_item = None
        self._box_item = None
        self._point_items = []
        self._point_labels = []
        self._pixmap_512 = pixmap_512
        self._image_rgb = image_rgb

        self._image_item = QGraphicsPixmapItem(pixmap_512)
        self._scene.addItem(self._image_item)

        # Reset defaults
        self.box = [0, 0, MODEL_SIZE - 1, MODEL_SIZE - 1]
        self.pts_arr[:] = -1
        self.lbl_arr[:] = -1
        self._init_default_points()
        self._redraw_box()
        self._redraw_points()
        self._scene.setSceneRect(QRectF(0, 0, MODEL_SIZE, MODEL_SIZE))
        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def set_mode(self, mode: int) -> None:
        self.mode = mode

    def get_item_data(self) -> dict:
        return {
            "box": list(self.box),
            "pts_arr": self.pts_arr.copy(),
            "lbl_arr": self.lbl_arr.copy(),
        }

    # ── drawing helpers ─────────────────────────────────────────────

    def _redraw_box(self) -> None:
        if self._box_item:
            self._scene.removeItem(self._box_item)
            self._box_item = None
        b = self.box
        if b[2] - b[0] > 0 and b[3] - b[1] > 0:
            rect = QRectF(b[0], b[1], b[2] - b[0], b[3] - b[1])
            self._box_item = QGraphicsRectItem(rect)
            self._box_item.setPen(QPen(COLOR_BOX, 2))
            self._box_item.setBrush(QBrush(QColor(255, 0, 0, 30)))
            self._box_item.setZValue(10)
            self._scene.addItem(self._box_item)

    def _redraw_points(self) -> None:
        for item in self._point_items:
            self._scene.removeItem(item)
        self._point_items = []
        self._point_labels = []
        for i in range(N_POINTS):
            x, y = self.pts_arr[i]
            lbl = self.lbl_arr[i]
            if lbl < 0:
                continue
            color = COLOR_POS if lbl > 0 else COLOR_NEG
            brush = COLOR_POS_BRUSH if lbl > 0 else COLOR_NEG_BRUSH
            r = 5
            ell = QGraphicsEllipseItem(x - r, y - r, 2 * r, 2 * r)
            ell.setPen(QPen(color, 2))
            ell.setBrush(brush)
            ell.setZValue(20)
            # store index as data
            ell.setData(0, i)
            self._scene.addItem(ell)
            self._point_items.append(ell)
            self._point_labels.append(lbl)

    # ── mouse events ────────────────────────────────────────────────

    def _canvas_to_image(self, pos: QPointF) -> tuple[float, float]:
        return (pos.x(), pos.y())

    def _find_point_at(self, pos: QPointF) -> int | None:
        items = self._scene.items(pos, Qt.ItemSelectionMode.ContainsItemShape)
        for item in items:
            idx = item.data(0)
            if idx is not None:
                return int(idx)
        return None

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        pos = self.mapToScene(event.pos())
        x, y = self._canvas_to_image(pos)

        # Right-click: remove closest point
        if event.button() == Qt.MouseButton.RightButton:
            idx = self._find_point_at(pos)
            if idx is not None:
                self.pts_arr[idx] = [-1, -1]
                self.lbl_arr[idx] = -1.0
                self._redraw_points()
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return

        if self.mode == MODE_BOX:
            self._drag_start = pos
            self._drag_rect = QGraphicsRectItem()
            self._drag_rect.setPen(QPen(COLOR_BOX, 2, Qt.PenStyle.DashLine))
            self._drag_rect.setBrush(QBrush(QColor(255, 0, 0, 30)))
            self._drag_rect.setZValue(10)
            self._scene.addItem(self._drag_rect)
        elif self.mode in (MODE_POS, MODE_NEG):
            self._add_point(x, y)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if self._drag_rect is not None and self._drag_start is not None:
            pos = self.mapToScene(event.pos())
            x0 = min(self._drag_start.x(), pos.x())
            y0 = min(self._drag_start.y(), pos.y())
            x1 = max(self._drag_start.x(), pos.x())
            y1 = max(self._drag_start.y(), pos.y())
            self._drag_rect.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        if event is None:
            return
        if self._drag_rect is not None and self._drag_start is not None:
            pos = self.mapToScene(event.pos())
            x0 = min(self._drag_start.x(), pos.x())
            y0 = min(self._drag_start.y(), pos.y())
            x1 = max(self._drag_start.x(), pos.x())
            y1 = max(self._drag_start.y(), pos.y())

            self._scene.removeItem(self._drag_rect)
            self._drag_rect = None
            self._drag_start = None

            # Only keep if big enough
            if x1 - x0 > 10 and y1 - y0 > 10:
                self.box = [
                    max(0, int(round(x0))),
                    max(0, int(round(y0))),
                    min(MODEL_SIZE - 1, int(round(x1))),
                    min(MODEL_SIZE - 1, int(round(y1))),
                ]
                self._redraw_box()
        super().mouseReleaseEvent(event)

    def _add_point(self, x: float, y: float) -> None:
        # Find first free slot or replace a point of the same type
        label = 1.0 if self.mode == MODE_POS else 0.0
        for i in range(N_POINTS):
            if self.lbl_arr[i] == label:
                # Update existing point of this type (replace oldest)
                # Simple approach: find first slot of same type
                pass
        # Find first empty slot
        for i in range(N_POINTS):
            if self.lbl_arr[i] < 0:
                self.pts_arr[i] = [float(x), float(y)]
                self.lbl_arr[i] = label
                self._redraw_points()
                return
        # No empty slot: replace last point of the same type
        for i in range(N_POINTS - 1, -1, -1):
            if self.lbl_arr[i] == label:
                self.pts_arr[i] = [float(x), float(y)]
                self._redraw_points()
                return

    def wheelEvent(self, event: QWheelEvent | None) -> None:
        """Zoom with scroll wheel."""
        if event is None:
            return
        factor = 1.15
        if event.angleDelta().y() < 0:
            factor = 1.0 / factor
        self.scale(factor, factor)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._image_item is not None:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


# ── Thumbnail panel ─────────────────────────────────────────────────

class ThumbnailPanel(QWidget):
    image_selected = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(180)
        self.setMaximumWidth(260)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._list = QListWidget()
        self._list.setViewMode(QListView.ViewMode.IconMode)
        self._list.setIconSize(QSize(120, 120))
        self._list.setGridSize(QSize(140, 160))
        self._list.setResizeMode(QListView.ResizeMode.Adjust)
        self._list.setWordWrap(True)
        self._list.setSpacing(4)
        self._list.setFlow(QListView.Flow.LeftToRight)
        self._list.setWrapping(True)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.itemClicked.connect(self._on_click)
        layout.addWidget(self._list)

        self._image_paths: list[str] = []

    def load_folder(self, folder: str) -> None:
        self._list.clear()
        self._image_paths = []
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        paths = sorted(
            p for p in Path(folder).iterdir()
            if p.suffix.lower() in exts
        )
        if not paths:
            QMessageBox.information(self, "No Images", f"No images found in {folder}")
            return

        # Scale thumbnails for large folders
        icon_size = 80 if len(paths) > 200 else 120
        self._list.setIconSize(QSize(icon_size, icon_size))
        self._list.setGridSize(QSize(icon_size + 20, icon_size + 60))

        for p in paths:
            try:
                img = Image.open(p).convert("RGB")
                img.thumbnail((icon_size * 2, icon_size * 2), Image.Resampling.LANCZOS)
                arr = np.asarray(img)
                pix = np_to_pixmap(arr)
                if pix is None:
                    continue
                item = QListWidgetItem(QIcon(pix), p.stem)
                item.setData(Qt.ItemDataRole.UserRole, str(p))
                self._list.addItem(item)
                self._image_paths.append(str(p))
            except Exception:
                pass

    def _on_click(self, item: QListWidgetItem) -> None:
        path = item.data(Qt.ItemDataRole.UserRole)
        if path:
            self.image_selected.emit(path)


# ── Result panel ────────────────────────────────────────────────────

class ResultPanel(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(180)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        label = QLabel("Results")
        label.setFont(QFont("sans-serif", 10, QFont.Weight.Bold))
        layout.addWidget(label)

        grid = QHBoxLayout()
        self._overlay_lbl = QLabel("—")
        self._overlay_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._overlay_lbl.setMinimumSize(160, 160)
        self._overlay_lbl.setFrameShape(QFrame.Shape.Box)

        self._pred_lbl = QLabel("—")
        self._pred_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._pred_lbl.setMinimumSize(160, 160)
        self._pred_lbl.setFrameShape(QFrame.Shape.Box)

        self._bin_lbl = QLabel("—")
        self._bin_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._bin_lbl.setMinimumSize(160, 160)
        self._bin_lbl.setFrameShape(QFrame.Shape.Box)

        ov = QVBoxLayout()
        ov.addWidget(QLabel("Overlay"))
        ov.addWidget(self._overlay_lbl)
        grid.addLayout(ov)

        pr = QVBoxLayout()
        pr.addWidget(QLabel("Prediction"))
        pr.addWidget(self._pred_lbl)
        grid.addLayout(pr)

        bi = QVBoxLayout()
        bi.addWidget(QLabel("Binary mask"))
        bi.addWidget(self._bin_lbl)
        grid.addLayout(bi)

        layout.addLayout(grid)
        layout.addStretch()

        self._cached: dict[str, dict] = {}

    def set_result(self, image_path: str, result: dict) -> None:
        self._cached[image_path] = result
        self.show_result(image_path)

    def show_result(self, image_path: str) -> None:
        res = self._cached.get(image_path)
        if res is None:
            self._overlay_lbl.setText("—")
            self._pred_lbl.setText("—")
            self._bin_lbl.setText("—")
            return
        ov_pix = np_to_pixmap(res["overlay"])
        if ov_pix is not None:
            self._overlay_lbl.setPixmap(
                ov_pix.scaled(200, 200, Qt.AspectRatioMode.KeepAspectRatio,
                              Qt.TransformationMode.SmoothTransformation)
            )
        # Prediction heatmap
        prob = res["prob"]
        prob_viz = (prob * 255).astype(np.uint8)
        prob_color = cv2.applyColorMap(prob_viz, cv2.COLORMAP_JET)
        prob_rgb = cv2.cvtColor(prob_color, cv2.COLOR_BGR2RGB)
        pp = np_to_pixmap(prob_rgb)
        if pp is not None:
            self._pred_lbl.setPixmap(
                pp.scaled(200, 200, Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)
            )
        # Binary
        bp = np_to_pixmap(res["binary"])
        if bp is not None:
            self._bin_lbl.setPixmap(
                bp.scaled(200, 200, Qt.AspectRatioMode.KeepAspectRatio,
                          Qt.TransformationMode.SmoothTransformation)
            )

    def has_result(self, image_path: str) -> bool:
        return image_path in self._cached


# ── Main window ─────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self, ckpt_path: str, device: str, model_type: str = "vlm") -> None:
        super().__init__()
        self.setWindowTitle("Sclera Segmentation — Prompt Editor")
        self.resize(1280, 800)

        self._ckpt_path = ckpt_path
        self._device = torch.device(device if torch.cuda.is_available() else "cpu")
        self._model_type = model_type
        self._model: torch.nn.Module | None = None
        self._transforms = build_transforms(image_size=MODEL_SIZE, augment=False)
        self._current_path: str | None = None
        self._text = DEFAULT_TEXT

        # widgets
        self._thumb_panel = ThumbnailPanel()
        self._editor = EditorView()
        self._result_panel = ResultPanel()
        self._progress = QProgressBar()
        self._progress.setVisible(False)

        self._mode_box_btn = QRadioButton("Box")
        self._mode_pos_btn = QRadioButton("Pos +")
        self._mode_neg_btn = QRadioButton("Neg −")
        self._mode_box_btn.setChecked(True)

        self._text_edit = QLineEdit()
        self._text_edit.setText(DEFAULT_TEXT)
        self._text_edit.setPlaceholderText("Text prompt for BiomedCLIP...")

        self._run_current_btn = QPushButton("▶ Run Current")
        self._run_all_btn = QPushButton("▶▶ Run All")
        self._load_model_btn = QPushButton("Load Model")
        self._clear_results_btn = QPushButton("Clear Results")

        # overlay on canvas toggle
        self._show_overlay_cb = QCheckBox("Show overlay on canvas")
        self._show_overlay_cb.setChecked(False)
        self._overlay_pixmap_item: QGraphicsPixmapItem | None = None

        self._setup_ui()
        self._connect_signals()
        self._worker: InferenceWorker | None = None

        # status
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status.showMessage(f"Device: {self._device}")

    def _setup_ui(self) -> None:
        # ── toolbar ──────────────────────────────────────────────────
        tb = QToolBar("Tools")
        tb.setMovable(False)
        self.addToolBar(tb)

        sel_act = QAction("📂 Select Folder", self)
        sel_act.triggered.connect(self._select_folder)
        tb.addAction(sel_act)

        tb.addSeparator()

        # Mode group
        mode_group = QButtonGroup(self)
        mode_group.addButton(self._mode_box_btn)
        mode_group.addButton(self._mode_pos_btn)
        mode_group.addButton(self._mode_neg_btn)
        mode_group.buttonClicked.connect(self._on_mode_change)
        tb.addWidget(QLabel("  Draw: "))
        tb.addWidget(self._mode_box_btn)
        tb.addWidget(self._mode_pos_btn)
        tb.addWidget(self._mode_neg_btn)

        tb.addSeparator()

        tb.addWidget(QLabel("  Text: "))
        tb.addWidget(self._text_edit)

        tb.addSeparator()

        tb.addWidget(self._load_model_btn)
        tb.addWidget(self._run_current_btn)
        tb.addWidget(self._run_all_btn)

        tb.addSeparator()

        tb.addWidget(self._show_overlay_cb)
        tb.addWidget(self._clear_results_btn)

        # ── central layout ───────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        top_layout = QVBoxLayout(central)
        top_layout.setContentsMargins(4, 4, 4, 4)

        hsplit = QSplitter(Qt.Orientation.Horizontal)

        # Left: thumbnails
        scroll = QScrollArea()
        scroll.setWidget(self._thumb_panel)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(180)
        hsplit.addWidget(scroll)

        # Center: editor
        center_frame = QFrame()
        center_layout = QVBoxLayout(center_frame)
        center_layout.setContentsMargins(0, 0, 0, 0)
        center_layout.addWidget(self._editor)
        hsplit.addWidget(center_frame)

        # Right: results
        rscroll = QScrollArea()
        rscroll.setWidget(self._result_panel)
        rscroll.setWidgetResizable(True)
        rscroll.setMinimumWidth(350)
        hsplit.addWidget(rscroll)

        hsplit.setSizes([200, 600, 400])
        top_layout.addWidget(hsplit, 1)

        top_layout.addWidget(self._progress)

        # Shortcuts
        QShortcut(QKeySequence("b"), self).activated.connect(lambda: self._mode_box_btn.setChecked(True))
        QShortcut(QKeySequence("p"), self).activated.connect(lambda: self._mode_pos_btn.setChecked(True))
        QShortcut(QKeySequence("n"), self).activated.connect(lambda: self._mode_neg_btn.setChecked(True))
        QShortcut(QKeySequence("Return"), self).activated.connect(self._run_current)
        QShortcut(QKeySequence("r"), self).activated.connect(self._run_current)
        QShortcut(QKeySequence("a"), self).activated.connect(self._run_all)
        QShortcut(QKeySequence("o"), self).activated.connect(self._toggle_overlay)

    # ── signals ─────────────────────────────────────────────────────

    def _connect_signals(self) -> None:
        self._thumb_panel.image_selected.connect(self._on_image_selected)
        self._run_current_btn.clicked.connect(self._run_current)
        self._run_all_btn.clicked.connect(self._run_all)
        self._load_model_btn.clicked.connect(self._load_model)
        self._clear_results_btn.clicked.connect(self._result_panel._cached.clear)
        self._show_overlay_cb.stateChanged.connect(self._update_canvas_overlay)
        self._text_edit.textChanged.connect(self._on_text_changed)

    def _on_text_changed(self) -> None:
        self._text = self._text_edit.text()

    def _on_mode_change(self) -> None:
        if self._mode_box_btn.isChecked():
            self._editor.set_mode(MODE_BOX)
        elif self._mode_pos_btn.isChecked():
            self._editor.set_mode(MODE_POS)
        else:
            self._editor.set_mode(MODE_NEG)

    def _toggle_overlay(self) -> None:
        self._show_overlay_cb.setChecked(not self._show_overlay_cb.isChecked())

    # ── folder / image loading ───────────────────────────────────────

    def _select_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select image folder")
        if folder:
            self._thumb_panel.load_folder(folder)

    def _on_image_selected(self, path: str) -> None:
        self._current_path = path
        try:
            self._load_image_to_editor(path)
            self._result_panel.show_result(path)
            self._update_canvas_overlay()
            self._status.showMessage(f"Loaded: {Path(path).name}")
        except Exception:
            self._status.showMessage(f"Failed to load: {Path(path).name}")

    def _load_image_to_editor(self, path: str) -> None:
        try:
            img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                return
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            out_tf = self._transforms(
                image=img_rgb, mask=np.zeros(img_rgb.shape[:2], dtype=np.uint8)
            )
            inv = out_tf["image"].permute(1, 2, 0).cpu().numpy()
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_512 = np.clip((inv * std + mean) * 255, 0, 255).astype(np.uint8)
            pix = np_to_pixmap(img_512)
            if pix is None:
                return
            self._editor.load_image(pix, img_512)
        except Exception:
            pass

    # ── model ────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        if self._model is not None:
            return
        self._status.showMessage("Loading model...")
        QApplication.processEvents()
        try:
            ckpt = torch.load(self._ckpt_path, map_location="cpu", weights_only=False)
            if self._model_type == "sam":
                cfg = ckpt.get("cfg", {})
                model = ScleraSAMSegmenter(
                    sam_checkpoint=cfg.get("model", {}).get("sam_checkpoint", "checkpoints/sam_vit_b.pth"),
                    text_encoder=cfg.get("model", {}).get("text_encoder", "biomedclip"),
                    text_freeze=True,
                    freeze_image_encoder=True,
                ).to(self._device)
                model.load_state_dict(ckpt["model"], strict=False)
            else:
                cfg = ckpt.get("cfg", {})
                mcfg = ModelConfig(
                    backbone=cfg.get("model", {}).get("backbone", "swin"),
                    swin_variant=cfg.get("model", {}).get("swin_variant", "tiny"),
                    pretrained=False,
                    use_gsc_fue=cfg.get("model", {}).get("use_gsc_fue", True),
                    use_murf=cfg.get("model", {}).get("use_murf", False),
                    murf_scales=tuple(cfg.get("model", {}).get("murf_scales", [384, 512, 768])),
                    text_encoder=cfg.get("model", {}).get("text_encoder", "biomedclip"),
                    text_freeze=True,
                    sam_checkpoint=cfg.get("model", {}).get("sam_checkpoint"),
                    fusion_pool_size=cfg.get("model", {}).get("fusion", {}).get("pool_size", 8),
                    fusion_n_layers=cfg.get("model", {}).get("fusion", {}).get("n_layers", 2),
                    fusion_n_heads=cfg.get("model", {}).get("fusion", {}).get("n_heads", 8),
                    decoder_stages=tuple(cfg.get("model", {}).get("fusion", {}).get("decoder_stages", [2, 3])),
                    image_size=MODEL_SIZE,
                )
                model = ScleraVLMSegmenter(mcfg).to(self._device)
                model.load_state_dict(ckpt["model"], strict=False)
            model.eval()
            self._model = model
            self._status.showMessage(f"Model loaded ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)")
        except Exception as exc:
            QMessageBox.critical(self, "Model Error", f"Failed to load model:\n{exc}")
            self._status.showMessage("Model load failed")

    # ── inference ────────────────────────────────────────────────────

    def _build_item_list(self, paths: list[str]) -> list[dict]:
        items = []
        for p in paths:
            # Use current item if it matches, otherwise default points
            if p == self._current_path:
                data = self._editor.get_item_data()
            else:
                # Default for images not currently loaded
                box = [0, 0, MODEL_SIZE - 1, MODEL_SIZE - 1]
                pts_arr = np.full((N_POINTS, 2), -1, dtype=np.float32)
                lbl_arr = np.full((N_POINTS,), -1, dtype=np.float32)
                cx, cy = MODEL_SIZE // 2, MODEL_SIZE // 2
                pos = derive_points_inside_box(box, n_points=N_POS)
                neg = [(cx, cy), (cx, max(0, box[1] - 20))]
                all_pts = list(pos) + neg
                for i, (x, y) in enumerate(all_pts):
                    if i >= N_POINTS:
                        break
                    pts_arr[i] = [float(x), float(y)]
                    lbl_arr[i] = 1.0 if i < N_POS else 0.0
                data = {"box": box, "pts_arr": pts_arr, "lbl_arr": lbl_arr}
            items.append({
                "path": p,
                "box": data["box"],
                "pts_arr": data["pts_arr"],
                "lbl_arr": data["lbl_arr"],
                "text": self._text,
            })
        return items

    def _run_current(self) -> None:
        if self._current_path is None:
            return
        if self._model is None and not self._try_load_model():
            return
        self._run_items([self._current_path])

    def _run_all(self) -> None:
        if not self._thumb_panel._image_paths:
            return
        if self._model is None and not self._try_load_model():
            return
        self._run_items(self._thumb_panel._image_paths)

    def _try_load_model(self) -> bool:
        try:
            self._load_model()
            return self._model is not None
        except Exception:
            return False

    def _run_items(self, paths: list[str]) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait()

        items = self._build_item_list(paths)
        self._worker = InferenceWorker(self._model, items, self._transforms, self._device)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_one.connect(self._on_finished_one)
        self._worker.all_done.connect(self._on_all_done)
        self._worker.error_sig.connect(self._on_inference_error)

        self._progress.setVisible(True)
        self._progress.setMaximum(len(paths))
        self._progress.setValue(0)
        self._run_current_btn.setEnabled(False)
        self._run_all_btn.setEnabled(False)
        self._load_model_btn.setEnabled(False)
        self._status.showMessage(f"Inference: 0/{len(paths)}")
        self._worker.start()

    def _on_progress(self, current: int, total: int) -> None:
        self._progress.setValue(current)
        self._status.showMessage(f"Inference: {current}/{total}")

    def _on_finished_one(self, path: str, result: dict) -> None:
        self._result_panel.set_result(path, result)
        if path == self._current_path:
            self._update_canvas_overlay()

    def _on_all_done(self) -> None:
        self._progress.setVisible(False)
        self._run_current_btn.setEnabled(True)
        self._run_all_btn.setEnabled(True)
        self._load_model_btn.setEnabled(True)
        self._status.showMessage("Inference complete")

    def _on_inference_error(self, path: str, msg: str) -> None:
        self._status.showMessage(f"Error on {Path(path).name}: {msg}")

    # ── canvas overlay toggle ───────────────────────────────────────

    def _update_canvas_overlay(self) -> None:
        if self._overlay_pixmap_item is not None:
            self._editor._scene.removeItem(self._overlay_pixmap_item)
            self._overlay_pixmap_item = None

        if not self._show_overlay_cb.isChecked():
            return
        if self._current_path is None:
            return
        res = self._result_panel._cached.get(self._current_path)
        if res is None:
            return
        ov = res["overlay"]
        pix = np_to_pixmap(ov)
        if pix is None:
            return
        self._overlay_pixmap_item = QGraphicsPixmapItem(pix)
        self._overlay_pixmap_item.setZValue(5)
        self._overlay_pixmap_item.setOpacity(0.7)
        self._editor._scene.addItem(self._overlay_pixmap_item)


# ── entry point ─────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    import argparse
    p = argparse.ArgumentParser(description="Sclera segmentation GUI")
    p.add_argument("--ckpt", required=True, help="Model checkpoint path")
    p.add_argument("--device", default="cuda", help="Device (cuda / cpu)")
    p.add_argument("--model-type", default="vlm", choices=["vlm", "sam"],
                    help="Model architecture: vlm (Swin+GSC+FUE) or sam (SAM ViT + mask decoder)")
    p.add_argument("--input-folder", default=None,
                    help="Optional: load this image folder on startup")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    app = QApplication(sys.argv)
    app.setApplicationName("Sclera Segmentation")
    win = MainWindow(args.ckpt, args.device, args.model_type)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

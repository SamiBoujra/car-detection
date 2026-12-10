"""Vehicle Recognition: desktop app that runs the two trained models side by side on a photo.

Run: python app/car_detector_app.py  (or "Run Python File" in VS Code, with the .venv interpreter)

Two models answer for every image, independently:
  * YOLO11s (detector)     finds the car(s), draws boxes, gives a class per box
  * ViT-B/16 (classifier)  looks at the whole image (as in training) and gives its top-5
The verdict says whether they agree. On the Stanford Cars test set they agree on about 91 % of images.

Features
  * open an image with the button or by drag and drop
  * zoom (fit, 100 %, +/-, mouse wheel) and pan in the image viewport
  * the models run in a background thread, so the window never freezes
  * confidence threshold for YOLO boxes; the image is re-predicted when it changes
  * Models: choose another YOLO weights file or another ViT run folder
    (a folder of outputs/vit/ with best.pt + test_metrics.json)
  * without a ViT run the app still works with YOLO alone

These are closed-set models: they only know the 195 Stanford Cars classes (mostly 1991-2012),
so a recent car still gets one of these names, and it will be wrong.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import QRectF, Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QButtonGroup, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QFrame, QGraphicsItem, QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene,
                               QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSlider,
                               QSplitter, QToolButton, QVBoxLayout, QWidget)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = ROOT / "outputs" / "train" / "yolo11s_cars" / "weights" / "best.pt"
DEFAULT_VIT_RUN = ROOT / "outputs" / "vit" / "vit_b16_384_improved"
CLASS_META_FILE = ROOT / "data" / "stanford_cars" / "annotations" / "test.json"
IMAGE_FILTER = "Images (*.jpg *.jpeg *.png *.bmp *.webp)"

# Colours and sizes (8 px grid)
BG, SURFACE, BORDER = "#F4F5F7", "#FFFFFF", "#D7DBE0"
TEXT, TEXT2 = "#242B35", "#687482"
ACCENT = "#305D99"                       # also the YOLO colour
YOLO_HEX, VIT_HEX = ACCENT, "#6B5B95"
SUCCESS, WARNING, ERROR = "#2E7D4F", "#9A6A16", "#A8443A"
VIEWPORT_BG = "#E9EBEE"
FONT = "Segoe UI"

STYLE = f"""
QMainWindow, QDialog {{ background: {BG}; }}
QWidget {{ font-family: '{FONT}'; font-size: 9pt; color: {TEXT}; }}
QWidget#root, QWidget#sidePanel {{ background: {BG}; }}

QFrame#nav {{ background: {SURFACE}; border-bottom: 1px solid {BORDER}; }}
QLabel#appName {{ font-size: 11pt; font-weight: 600; }}
QPushButton#navTab {{ background: transparent; border: none; border-bottom: 2px solid transparent;
                      padding: 12px 8px 10px 8px; color: {TEXT2}; }}
QPushButton#navTab:hover {{ color: {TEXT}; }}
QPushButton#navTab:checked {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}
QLabel#navStatus {{ color: {TEXT2}; }}

QFrame#surface {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame#toolbar {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame#infobar {{ background: transparent; }}
QFrame#separator {{ background: {BORDER}; min-width: 1px; max-width: 1px; }}
QFrame#hline {{ background: {BORDER}; min-height: 1px; max-height: 1px; }}

QLabel#sectionTitle {{ font-size: 9pt; font-weight: 600; }}
QLabel#secondary {{ color: {TEXT2}; }}
QLabel#prediction {{ font-size: 11pt; font-weight: 600; }}
QLabel#value {{ color: {TEXT2}; }}

QPushButton, QToolButton {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 4px;
                            padding: 4px 12px; min-height: 18px; }}
QPushButton:hover, QToolButton:hover {{ background: #EEF0F3; }}
QPushButton:pressed, QToolButton:pressed {{ background: #E4E7EB; }}
QPushButton:disabled {{ color: #A3ABB5; }}
QPushButton#primary {{ background: {ACCENT}; border-color: {ACCENT}; color: white; font-weight: 600; }}
QPushButton#primary:hover {{ background: #2A5389; }}
QPushButton#primary:disabled {{ background: #9DB0CB; border-color: #9DB0CB; }}
QToolButton {{ padding: 4px 8px; }}

QSlider::groove:horizontal {{ height: 4px; background: {BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {SURFACE}; border: 1px solid #9AA4B1; width: 12px; height: 12px;
                              margin: -5px 0; border-radius: 6px; }}
QProgressBar {{ background: #E8EBEF; border: none; border-radius: 2px; }}
QLineEdit {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 4px; padding: 4px 8px; }}
QScrollArea {{ border: none; background: {BG}; }}
QStatusBar {{ background: {SURFACE}; color: {TEXT2}; border-top: 1px solid {BORDER}; }}
QSplitter::handle {{ background: {BG}; }}
"""


# Data and models
def load_class_metadata() -> dict[str, dict]:
    """car name -> {make, country, body, year}. Empty dict if the file is missing."""
    if not CLASS_META_FILE.exists():
        return {}
    cats = json.loads(CLASS_META_FILE.read_text(encoding="utf-8"))["categories"]
    return {c["name"]: c for c in cats}


def read_image_bgr(path: str) -> np.ndarray:
    """cv2.imread fails on non-ASCII Windows paths; imdecode(fromfile) does not."""
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image: {path}")
    return img


def load_vit(run_dir: Path):
    """Rebuild the fine-tuned ViT from outputs/vit/<run>/ (best.pt = state_dict, test_metrics.json =
    settings). Returns (predict_fn, description) or None if the run folder is incomplete."""
    if not ((run_dir / "best.pt").exists() and (run_dir / "test_metrics.json").exists()):
        return None
    import torch
    from PIL import Image

    from cardetector.models import load_vit as load_vit_model   # same loader and preprocessing as the evaluation

    # same class order as train_vit.py: categories sorted by id
    cats = sorted(json.loads(CLASS_META_FILE.read_text(encoding="utf-8"))["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in cats]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tf, kwargs, info = load_vit_model(run_dir, names, device)
    size = info["img_size"]

    @torch.no_grad()
    def predict(bgr: np.ndarray, k: int = 5):
        x = tf(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(pixel_values=x, **kwargs).logits
        probs = logits.float().softmax(-1)[0]
        top = probs.topk(k)
        return [(names[i], float(p)) for p, i in zip(top.values.tolist(), top.indices.tolist())]

    predict(np.zeros((size, size, 3), np.uint8))   # warm-up
    return predict, f"ViT-B/16, {size} px"


class Worker(QThread):
    """Runs one function off the GUI thread and reports the result or the error."""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args) -> None:
        super().__init__()
        self.fn, self.args = fn, args

    def run(self) -> None:
        try:
            self.done.emit(self.fn(*self.args))
        except Exception as e:  # shown to the user in a dialog
            self.failed.emit(f"{type(e).__name__}: {e}")


# Small helpers
def label(text: str = "", name: str | None = None, wrap: bool = False) -> QLabel:
    lab = QLabel(text)
    if name:
        lab.setObjectName(name)
    lab.setWordWrap(wrap)
    return lab


def frame(name: str) -> QFrame:
    f = QFrame()
    f.setObjectName(name)
    return f


def clear(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        if item.widget():
            item.widget().deleteLater()


def color_dot(color: str, size: int = 8) -> QLabel:
    dot = QLabel()
    dot.setFixedSize(size, size)
    dot.setStyleSheet(f"background: {color}; border-radius: {size // 2}px;")
    return dot


class ScoreRow(QWidget):
    """One prediction: class name, value, and a thin bar."""

    def __init__(self, name: str, value: float, color: str, strong: bool) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        n = label(name, wrap=True)
        if strong:
            n.setStyleSheet("font-weight: 600;")
        else:
            n.setStyleSheet(f"color: {TEXT2};")
        v = label(f"{value:.1%}", "value")
        v.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        v.setMinimumWidth(48)
        top.addWidget(n, 1)
        top.addWidget(v)
        bar = QProgressBar()
        bar.setRange(0, 1000)
        bar.setValue(int(1000 * value))
        bar.setTextVisible(False)
        bar.setFixedHeight(4)
        c = QColor(color)
        fill = color if strong else f"rgba({c.red()}, {c.green()}, {c.blue()}, 90)"
        bar.setStyleSheet(f"QProgressBar::chunk {{ background: {fill}; border-radius: 2px; }}")
        lay.addLayout(top)
        lay.addWidget(bar)


class ImageViewer(QGraphicsView):
    """Image viewport: keeps the aspect ratio, fit / 100 % / wheel zoom, drag to pan.
    Boxes use cosmetic pens and labels ignore the zoom, so they stay small and sharp."""

    zoom_changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QColor(VIEWPORT_BG))
        self.setFrameShape(QFrame.NoFrame)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setAlignment(Qt.AlignCenter)
        self.pixmap_item: QGraphicsPixmapItem | None = None
        self.overlays: list[QGraphicsItem] = []
        self.fit_mode = True
        self.placeholder = self.scene().addSimpleText("Open an image or drop it here")
        self.placeholder.setBrush(QColor(TEXT2))
        self.placeholder.setFont(QFont(FONT, 10))

    def set_image(self, pixmap: QPixmap) -> None:
        self.scene().clear()
        self.overlays = []
        self.placeholder = None
        self.pixmap_item = self.scene().addPixmap(pixmap)
        self.pixmap_item.setTransformationMode(Qt.SmoothTransformation)
        self.scene().setSceneRect(QRectF(pixmap.rect()))
        self.fit()

    def set_boxes(self, boxes, scores, names: list[str]) -> None:
        for item in self.overlays:
            self.scene().removeItem(item)
        self.overlays = []
        for rank in reversed(range(len(boxes))):          # best box drawn last, on top
            x0, y0, x1, y1 = map(float, boxes[rank])
            best = rank == 0
            pen = QPen(QColor(YOLO_HEX) if best else QColor(255, 255, 255, 210), 2 if best else 1)
            pen.setCosmetic(True)                          # constant width on screen
            if not best:
                pen.setStyle(Qt.DashLine)
            rect = QGraphicsRectItem(x0, y0, x1 - x0, y1 - y0)
            rect.setPen(pen)
            self.scene().addItem(rect)
            self.overlays.append(rect)
            if best:
                self._add_label(x0, y0, f"{names[rank]}  {scores[rank]:.0%}")

    def _add_label(self, x: float, y: float, text: str) -> None:
        tag = QGraphicsSimpleTextItem(text)
        tag.setFont(QFont(FONT, 8, QFont.DemiBold))
        tag.setBrush(QColor("white"))
        r = tag.boundingRect()
        bg = QGraphicsRectItem(-4, -2, r.width() + 8, r.height() + 4)
        bg.setBrush(QBrush(QColor(YOLO_HEX)))
        bg.setPen(QPen(Qt.NoPen))
        bg.setFlag(QGraphicsItem.ItemIgnoresTransformations)   # same size at any zoom
        tag.setParentItem(bg)
        bg.setPos(x + 1, y + 1)                                # inside the top-left corner of the box
        bg.setZValue(10)
        self.scene().addItem(bg)
        self.overlays.append(bg)

    def fit(self) -> None:
        if self.pixmap_item:
            self.fit_mode = True
            self.fitInView(self.pixmap_item, Qt.KeepAspectRatio)
            self.zoom_changed.emit(self.transform().m11())

    def set_zoom(self, z: float) -> None:
        if self.pixmap_item:
            self.fit_mode = False
            z = min(max(z, 0.05), 16.0)
            self.resetTransform()
            self.scale(z, z)
            self.zoom_changed.emit(z)

    def zoom_by(self, factor: float) -> None:
        self.set_zoom(self.transform().m11() * factor)

    def wheelEvent(self, event) -> None:
        if self.pixmap_item:
            self.zoom_by(1.15 if event.angleDelta().y() > 0 else 1 / 1.15)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.fit_mode:
            self.fit()
        elif self.placeholder is not None:
            self.centerOn(self.placeholder)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.placeholder is not None:
            self.centerOn(self.placeholder)


class ModelsDialog(QDialog):
    def __init__(self, parent, weights: str, vit_run: str) -> None:
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.setMinimumWidth(640)
        self.weights, self.vit = QLineEdit(weights), QLineEdit(vit_run)
        bw, bv = QPushButton("Browse..."), QPushButton("Browse...")
        bw.clicked.connect(lambda: self._pick_file(self.weights))
        bv.clicked.connect(lambda: self._pick_dir(self.vit))
        form = QFormLayout()
        form.setSpacing(8)
        for text, edit, btn in (("YOLO weights (.pt)", self.weights, bw), ("ViT run folder", self.vit, bv)):
            row = QHBoxLayout()
            row.addWidget(edit, 1)
            row.addWidget(btn)
            form.addRow(text, row)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("Load models")
        buttons.button(QDialogButtonBox.Ok).setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(16)
        lay.addLayout(form)
        lay.addWidget(buttons)

    def _pick_file(self, edit: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "YOLO weights", str(ROOT / "outputs" / "train"), "PyTorch (*.pt)")
        if path:
            edit.setText(path)

    def _pick_dir(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "ViT run folder", str(ROOT / "outputs" / "vit"))
        if path:
            edit.setText(path)


# Main window
class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Vehicle Recognition")
        self.resize(1360, 840)
        self.setAcceptDrops(True)
        self.model = None
        self.vit = None
        self.weights_path, self.vit_path = str(DEFAULT_WEIGHTS), str(DEFAULT_VIT_RUN)
        self.meta = load_class_metadata()
        self.image_path: str | None = None
        self.image_bgr: np.ndarray | None = None
        self.worker: Worker | None = None
        self.n_detections = 0

        root = QWidget()
        root.setObjectName("root")
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._build_nav())

        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(8)
        splitter.addWidget(self._build_workspace())
        splitter.addWidget(self._build_side_panel())
        splitter.setStretchFactor(0, 65)
        splitter.setStretchFactor(1, 35)
        splitter.setSizes([880, 470])
        body = QHBoxLayout()
        body.setContentsMargins(16, 16, 16, 16)
        body.addWidget(splitter)
        layout.addLayout(body, 1)
        self.setCentralWidget(root)
        self.status = self.statusBar()
        self._reset_results()
        self.load_model()

    # Layout
    def _build_nav(self) -> QFrame:
        nav = frame("nav")
        hl = QHBoxLayout(nav)
        hl.setContentsMargins(16, 0, 16, 0)
        hl.setSpacing(16)
        hl.addWidget(label("Vehicle Recognition", "appName"))
        hl.addSpacing(16)
        self.tab_workspace = QPushButton("Workspace")
        self.tab_models = QPushButton("Models")
        group = QButtonGroup(self)
        for b in (self.tab_workspace, self.tab_models):
            b.setObjectName("navTab")
            b.setCheckable(True)
            group.addButton(b)
            hl.addWidget(b)
        self.tab_workspace.setChecked(True)
        self.tab_models.clicked.connect(self.edit_models)
        hl.addStretch(1)
        self.model_dot = color_dot("#A3ABB5")
        self.model_status = label("Loading models...", "navStatus")
        hl.addWidget(self.model_dot)
        hl.addWidget(self.model_status)
        return nav

    def _build_workspace(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        # toolbar
        tb = frame("toolbar")
        tl = QHBoxLayout(tb)
        tl.setContentsMargins(8, 8, 8, 8)
        tl.setSpacing(8)
        self.open_btn = QPushButton("Open image...")
        self.open_btn.setObjectName("primary")
        self.open_btn.clicked.connect(self.choose_image)
        self.file_label = label("No image", "secondary")
        self.file_label.setMinimumWidth(80)
        tl.addWidget(self.open_btn)
        tl.addWidget(self.file_label, 1)
        sep = frame("separator")
        tl.addWidget(sep)
        self.fit_btn = QToolButton(text="Fit")
        self.one_btn = QToolButton(text="100%")
        self.zoom_out_btn = QToolButton(text="-")
        self.zoom_in_btn = QToolButton(text="+")
        for b in (self.fit_btn, self.one_btn, self.zoom_out_btn, self.zoom_in_btn):
            b.setEnabled(False)
            tl.addWidget(b)
        v.addWidget(tb)

        # viewport
        view_frame = frame("surface")
        vf = QVBoxLayout(view_frame)
        vf.setContentsMargins(1, 1, 1, 1)
        self.view = ImageViewer()
        vf.addWidget(self.view)
        v.addWidget(view_frame, 1)
        self.fit_btn.clicked.connect(self.view.fit)
        self.one_btn.clicked.connect(lambda: self.view.set_zoom(1.0))
        self.zoom_in_btn.clicked.connect(lambda: self.view.zoom_by(1.25))
        self.zoom_out_btn.clicked.connect(lambda: self.view.zoom_by(0.8))
        self.view.zoom_changed.connect(self._update_info)

        # info bar: resolution, zoom, detections, threshold
        info = frame("infobar")
        il = QHBoxLayout(info)
        il.setContentsMargins(8, 0, 8, 0)
        il.setSpacing(16)
        self.res_label = label("-", "secondary")
        self.zoom_label = label("-", "secondary")
        self.det_label = label("-", "secondary")
        for lab in (self.res_label, self.zoom_label, self.det_label):
            il.addWidget(lab)
        il.addStretch(1)
        self.conf_label = label("Confidence threshold  0.10", "secondary")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(1, 95)
        self.conf_slider.setValue(10)
        self.conf_slider.setFixedWidth(160)
        self.conf_slider.valueChanged.connect(lambda val: self.conf_label.setText(f"Confidence threshold  {val / 100:.2f}"))
        self.conf_slider.sliderReleased.connect(self.predict)
        il.addWidget(self.conf_label)
        il.addWidget(self.conf_slider)
        v.addWidget(info)
        return w

    def _section(self, title: str, color: str | None = None) -> tuple[QFrame, QVBoxLayout]:
        s = frame("surface")
        lay = QVBoxLayout(s)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        if color:
            head.addWidget(color_dot(color))
        head.addWidget(label(title, "sectionTitle"), 1)
        lay.addLayout(head)
        body = QVBoxLayout()
        body.setSpacing(8)
        lay.addLayout(body)
        return s, body

    def _build_side_panel(self) -> QScrollArea:
        panel = QWidget()
        panel.setObjectName("sidePanel")
        v = QVBoxLayout(panel)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(8)

        verdict, self.verdict_body = self._section("Comparison")
        self.yolo_section, self.yolo_body = self._section("YOLO11s detector", YOLO_HEX)
        self.vit_section, self.vit_body = self._section("ViT-B/16 classifier", VIT_HEX)
        for s in (verdict, self.yolo_section, self.vit_section):
            v.addWidget(s)
        v.addStretch(1)
        v.addWidget(label("Closed-set models: only the 195 Stanford Cars classes (mostly 1991-2012) are known. "
                          "A recent car still receives one of these names.", "secondary", True))

        scroll = QScrollArea()
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(380)
        return scroll

    # Result panels
    def _reset_results(self) -> None:
        self._set_verdict(None, "No image loaded", "Open an image to compare the two models.")
        for body in (self.yolo_body, self.vit_body):
            clear(body)
            body.addWidget(label("No prediction yet", "secondary"))

    def _set_verdict(self, color: str | None, title: str, detail: str) -> None:
        clear(self.verdict_body)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(color_dot(color or "#A3ABB5", 10))
        t = label(title)
        t.setStyleSheet(f"font-size: 10.5pt; font-weight: 600; color: {color or TEXT};")
        row.addWidget(t, 1)
        holder = QWidget()
        holder.setLayout(row)
        self.verdict_body.addWidget(holder)
        self.verdict_body.addWidget(label(detail, "secondary", True))

    def _meta_line(self, name: str) -> QLabel:
        m = self.meta.get(name, {})
        parts = [str(v) for v in (m.get("make"), m.get("country"), m.get("body_coarse"), m.get("year")) if v]
        return label(", ".join(parts), "secondary")

    # Models
    def edit_models(self) -> None:
        dlg = ModelsDialog(self, self.weights_path, self.vit_path)
        if dlg.exec():
            self.weights_path, self.vit_path = dlg.weights.text(), dlg.vit.text()
            self.load_model()
        self.tab_workspace.setChecked(True)

    def load_model(self) -> None:
        if self.worker and self.worker.isRunning():
            return
        path = Path(self.weights_path)
        if not path.exists():
            self.model_status.setText("YOLO weights not found")
            self.status.showMessage(f"YOLO weights not found: {path}")
            return
        self.model_status.setText("Loading models...")
        self.open_btn.setEnabled(False)

        def _load(p: str, vit_dir: str):
            import torch
            from ultralytics import YOLO
            m = YOLO(p)
            m.predict(np.zeros((640, 640, 3), np.uint8), verbose=False)  # warm-up (CUDA init)
            vit = load_vit(Path(vit_dir))
            return m, vit, (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")

        self._start(_load, self._on_model_loaded, str(path), self.vit_path)

    def _on_model_loaded(self, result) -> None:
        self.model, vit, device = result
        self.vit, vit_desc = vit if vit else (None, "ViT not found")
        self.open_btn.setEnabled(True)
        loaded = "YOLO11s + ViT-B/16" if self.vit else "YOLO11s only"
        self.model_dot.setStyleSheet(f"background: {SUCCESS}; border-radius: 4px;")
        self.model_status.setText(f"{loaded}  |  {device}")
        self.model_status.setMinimumWidth(self.model_status.sizeHint().width())
        if not self.vit:
            clear(self.vit_body)
            self.vit_body.addWidget(label("No ViT run found. Choose one in Models.", "secondary", True))
        self.status.showMessage(f"Ready. YOLO11s: {len(self.model.names)} classes. {vit_desc}.")
        if self.image_bgr is not None:
            self.predict()

    # Image
    def choose_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open image", str(Path.home() / "Pictures"), IMAGE_FILTER)
        if path:
            self.open_image(path)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        urls = event.mimeData().urls()
        if urls:
            self.open_image(urls[0].toLocalFile())

    def open_image(self, path: str) -> None:
        try:
            self.image_bgr = read_image_bgr(path)
        except IOError as e:
            QMessageBox.warning(self, "Cannot open image", str(e))
            return
        self.image_path = path
        h, w = self.image_bgr.shape[:2]
        self.file_label.setText(Path(path).name)
        self.file_label.setToolTip(path)
        self.res_label.setText(f"{w} x {h} px")
        self.n_detections = 0
        self.det_label.setText("-")
        for b in (self.fit_btn, self.one_btn, self.zoom_out_btn, self.zoom_in_btn):
            b.setEnabled(True)
        self.view.set_image(self._to_pixmap(self.image_bgr))
        self.predict()

    def _update_info(self, zoom: float) -> None:
        self.zoom_label.setText(f"Zoom {zoom:.0%}")

    # Prediction
    def predict(self) -> None:
        if self.model is None or self.image_bgr is None or (self.worker and self.worker.isRunning()):
            return
        conf = self.conf_slider.value() / 100
        self.status.showMessage("Running inference...")

        def _predict(model, vit, img, c):
            t0 = time.perf_counter()
            r = model.predict(img, conf=c, imgsz=640, max_det=20, verbose=False)[0]
            ms = 1000 * (time.perf_counter() - t0)
            b = r.boxes
            t1 = time.perf_counter()
            vit_top = vit(img) if vit else []
            vit_ms = 1000 * (time.perf_counter() - t1)
            return (b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy().astype(int), ms,
                    vit_top, vit_ms)

        self._start(_predict, self._on_predicted, self.model, self.vit, self.image_bgr, conf)

    def _on_predicted(self, result) -> None:
        boxes, scores, classes, ms, vit_top, vit_ms = result
        order = np.argsort(-scores)
        names = self.model.names
        self.n_detections = len(order)
        self.det_label.setText(f"{len(order)} detection{'s' if len(order) != 1 else ''}")

        # YOLO
        clear(self.yolo_body)
        if len(order):
            best = names[int(classes[order[0]])]
            self.yolo_body.addWidget(label(best, "prediction", True))
            self.yolo_body.addWidget(self._meta_line(best))
            self.yolo_body.addWidget(frame("hline"))
            for rank, i in enumerate(order[:5]):
                self.yolo_body.addWidget(ScoreRow(names[int(classes[i])], float(scores[i]), YOLO_HEX, rank == 0))
            self.yolo_body.addWidget(label(f"Inference {ms:.0f} ms", "secondary"))
        else:
            self.yolo_body.addWidget(label("No vehicle above the confidence threshold.", "secondary", True))

        # ViT
        if vit_top:
            clear(self.vit_body)
            self.vit_body.addWidget(label(vit_top[0][0], "prediction", True))
            self.vit_body.addWidget(self._meta_line(vit_top[0][0]))
            self.vit_body.addWidget(frame("hline"))
            for rank, (name, p) in enumerate(vit_top):
                self.vit_body.addWidget(ScoreRow(name, p, VIT_HEX, rank == 0))
            self.vit_body.addWidget(label(f"Top-5 of 195 classes  |  Inference {vit_ms:.0f} ms", "secondary"))

        # comparison
        yolo_name = names[int(classes[order[0]])] if len(order) else None
        vit_name = vit_top[0][0] if vit_top else None
        make = lambda n: self.meta.get(n, {}).get("make")
        if not vit_top:
            self._set_verdict(None, "YOLO only", "Load a ViT run to compare the two models.")
        elif yolo_name is None:
            self._set_verdict(None, "No detection", "YOLO found no vehicle above the threshold; only the ViT answered.")
        elif yolo_name == vit_name:
            self._set_verdict(SUCCESS, "Models agree", yolo_name)
        elif make(yolo_name) == make(vit_name):
            self._set_verdict(WARNING, "Same make, different model",
                              f"Both predict {make(yolo_name)}, but not the same model.")
        elif yolo_name in [n for n, _ in vit_top]:
            self._set_verdict(WARNING, "Partial agreement", "The YOLO prediction is in the ViT top-5.")
        else:
            self._set_verdict(ERROR, "Models disagree", f"{make(yolo_name)} (YOLO) vs {make(vit_name)} (ViT)")

        self.view.set_boxes(boxes[order], scores[order], [names[int(c)] for c in classes[order]])
        self.status.showMessage(f"{Path(self.image_path).name}  |  YOLO {ms:.0f} ms" +
                                (f"  |  ViT {vit_ms:.0f} ms" if vit_top else ""))

    # Helpers
    def _start(self, fn, on_done, *args) -> None:
        self.worker = Worker(fn, *args)
        self.worker.done.connect(on_done)
        self.worker.failed.connect(self._on_error)
        self.worker.start()

    def _on_error(self, message: str) -> None:
        self.open_btn.setEnabled(self.model is not None)
        self.status.showMessage("Error")
        QMessageBox.critical(self, "Error", message)

    @staticmethod
    def _to_pixmap(bgr: np.ndarray) -> QPixmap:
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w, _ = rgb.shape
        return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

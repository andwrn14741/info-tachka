# -*- coding: utf-8 -*-
"""
Разметка ржавчины на фото (формат YOLO, класс body_rust).

Запуск:
    python rust_labeler.py
    python rust_labeler.py --images images_sorted --labels datasets/car_rust/labels/manual

Мышь: зажать ЛКМ — прямоугольник. Клик по рамке — выделение.
Клавиши: A/← предыдущее, D/→ следующее, Del — удалить рамку,
         Ctrl+S — сохранить, N — «без ржавчины» (пустой файл меток).
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

from PySide6.QtCore import Qt, QPointF, QRectF, QSize
from PySide6.QtGui import QAction, QImage, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CLASSES = os.path.join(BASE_DIR, "datasets", "car_rust", "classes.txt")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif"}


@dataclass
class YoloBox:
    class_id: int
    rect: QRectF  # пиксели исходного изображения (x, y, w, h)


def load_class_names(path: str) -> list[str]:
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]
    return ["body_rust"]


def list_images(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    names = [
        name for name in os.listdir(folder)
        if os.path.splitext(name)[1].lower() in IMAGE_EXTS
    ]
    return sorted(names, key=str.lower)


def yolo_path(labels_dir: str, image_name: str) -> str:
    stem, _ = os.path.splitext(image_name)
    return os.path.join(labels_dir, f"{stem}.txt")


def load_yolo(label_file: str, img_w: int, img_h: int) -> list[YoloBox]:
    if not os.path.isfile(label_file) or img_w <= 0 or img_h <= 0:
        return []
    boxes = []
    with open(label_file, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cid = int(float(parts[0]))
            cx, cy, nw, nh = map(float, parts[1:])
            w = nw * img_w
            h = nh * img_h
            x = cx * img_w - w / 2
            y = cy * img_h - h / 2
            boxes.append(YoloBox(cid, QRectF(x, y, w, h)))
    return boxes


def save_yolo(label_file: str, boxes: list[YoloBox], img_w: int, img_h: int) -> None:
    os.makedirs(os.path.dirname(label_file) or ".", exist_ok=True)
    lines = []
    for box in boxes:
        r = box.rect.normalized()
        cx = (r.x() + r.width() / 2) / img_w
        cy = (r.y() + r.height() / 2) / img_h
        nw = r.width() / img_w
        nh = r.height() / img_h
        lines.append(f"{box.class_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    with open(label_file, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


class Canvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self.setMouseTracking(True)
        self._pixmap: QPixmap | None = None
        self._img_w = 0
        self._img_h = 0
        self._boxes: list[YoloBox] = []
        self._selected = -1
        self._drag_start: QPointF | None = None
        self._drag_rect: QRectF | None = None
        self._offset = QPointF(0, 0)
        self._scale = 1.0

    def set_image(self, pixmap: QPixmap, boxes: list[YoloBox]):
        self._pixmap = pixmap
        self._img_w = pixmap.width()
        self._img_h = pixmap.height()
        self._boxes = [YoloBox(b.class_id, QRectF(b.rect)) for b in boxes]
        self._selected = -1
        self._drag_rect = None
        self._update_transform()
        self.update()

    def boxes(self) -> list[YoloBox]:
        return self._boxes

    def _update_transform(self):
        if not self._pixmap or self._pixmap.isNull():
            self._scale = 1.0
            self._offset = QPointF(0, 0)
            return
        margin = 8
        avail_w = max(1, self.width() - margin * 2)
        avail_h = max(1, self.height() - margin * 2)
        sx = avail_w / self._pixmap.width()
        sy = avail_h / self._pixmap.height()
        self._scale = min(sx, sy)
        draw_w = self._pixmap.width() * self._scale
        draw_h = self._pixmap.height() * self._scale
        self._offset = QPointF(
            (self.width() - draw_w) / 2,
            (self.height() - draw_h) / 2,
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_transform()
        self.update()

    def _to_image(self, pos: QPointF) -> QPointF:
        return QPointF(
            (pos.x() - self._offset.x()) / self._scale,
            (pos.y() - self._offset.y()) / self._scale,
        )

    def _to_widget(self, pos: QPointF) -> QPointF:
        return QPointF(
            pos.x() * self._scale + self._offset.x(),
            pos.y() * self._scale + self._offset.y(),
        )

    def _hit_test(self, img_pt: QPointF) -> int:
        for index in range(len(self._boxes) - 1, -1, -1):
            if self._boxes[index].rect.contains(img_pt):
                return index
        return -1

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.darkGray)
        if not self._pixmap or self._pixmap.isNull():
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Нет фото")
            return

        target = QRectF(
            self._offset.x(),
            self._offset.y(),
            self._pixmap.width() * self._scale,
            self._pixmap.height() * self._scale,
        )
        painter.drawPixmap(target.toRect(), self._pixmap)

        for index, box in enumerate(self._boxes):
            wr = QRectF(
                box.rect.x() * self._scale + self._offset.x(),
                box.rect.y() * self._scale + self._offset.y(),
                box.rect.width() * self._scale,
                box.rect.height() * self._scale,
            )
            color = Qt.GlobalColor.green if index == self._selected else Qt.GlobalColor.red
            painter.setPen(QPen(color, 2))
            painter.drawRect(wr)

        if self._drag_rect and not self._drag_rect.isNull():
            painter.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine))
            wr = QRectF(
                self._drag_rect.x() * self._scale + self._offset.x(),
                self._drag_rect.y() * self._scale + self._offset.y(),
                self._drag_rect.width() * self._scale,
                self._drag_rect.height() * self._scale,
            )
            painter.drawRect(wr)

    def mousePressEvent(self, event):
        if not self._pixmap:
            return
        img_pt = self._to_image(event.position())
        if not QRectF(0, 0, self._img_w, self._img_h).contains(img_pt):
            return
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._hit_test(img_pt)
            if hit >= 0:
                self._selected = hit
                self.update()
            else:
                self._selected = -1
                self._drag_start = img_pt
                self._drag_rect = QRectF(img_pt, QSize(0, 0))
                self.update()

    def mouseMoveEvent(self, event):
        if self._drag_start is None or not self._pixmap:
            return
        img_pt = self._to_image(event.position())
        img_pt.setX(max(0, min(self._img_w, img_pt.x())))
        img_pt.setY(max(0, min(self._img_h, img_pt.y())))
        self._drag_rect = QRectF(self._drag_start, img_pt).normalized()
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.MouseButton.LeftButton or self._drag_start is None:
            return
        if self._drag_rect and self._drag_rect.width() > 4 and self._drag_rect.height() > 4:
            self._boxes.append(YoloBox(0, QRectF(self._drag_rect)))
            self._selected = len(self._boxes) - 1
        self._drag_start = None
        self._drag_rect = None
        self.update()

    def delete_selected(self) -> bool:
        if self._selected < 0 or self._selected >= len(self._boxes):
            return False
        del self._boxes[self._selected]
        self._selected = -1
        self.update()
        return True

    def clear_boxes(self):
        self._boxes.clear()
        self._selected = -1
        self.update()


class MainWindow(QMainWindow):
    def __init__(self, images_dir: str, labels_dir: str, classes_file: str):
        super().__init__()
        self.setWindowTitle("Разметка ржавчины (YOLO)")
        self.resize(1100, 720)

        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.class_names = load_class_names(classes_file)
        self.files: list[str] = []
        self.index = 0
        self._dirty = False

        self.canvas = Canvas()
        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self._on_list_row)

        side = QWidget()
        side_layout = QVBoxLayout(side)
        side_layout.addWidget(QLabel("<b>Фото</b>"))
        side_layout.addWidget(self.list_widget, stretch=1)
        btn_row = QHBoxLayout()
        self.btn_prev = QPushButton("← Назад (A)")
        self.btn_next = QPushButton("Вперёд (D) →")
        self.btn_prev.clicked.connect(self.prev_image)
        self.btn_next.clicked.connect(self.next_image)
        btn_row.addWidget(self.btn_prev)
        btn_row.addWidget(self.btn_next)
        side_layout.addLayout(btn_row)
        self.btn_clear = QPushButton("Без ржавчины (N)")
        self.btn_clear.clicked.connect(self.mark_no_rust)
        side_layout.addWidget(self.btn_clear)
        self.btn_save = QPushButton("Сохранить (Ctrl+S)")
        self.btn_save.clicked.connect(self.save_current)
        side_layout.addWidget(self.btn_save)

        splitter = QSplitter()
        splitter.addWidget(side)
        splitter.addWidget(self.canvas)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 840])
        self.setCentralWidget(splitter)

        self.status = QStatusBar()
        self.setStatusBar(self.status)

        self._build_menu()
        self._open_folders(self.images_dir, self.labels_dir)

    def _build_menu(self):
        menu = self.menuBar().addMenu("Файл")
        act_open = QAction("Папка с фото…", self)
        act_open.triggered.connect(self._pick_images)
        menu.addAction(act_open)
        act_labels = QAction("Папка меток YOLO…", self)
        act_labels.triggered.connect(self._pick_labels)
        menu.addAction(act_labels)
        menu.addSeparator()
        act_save = QAction("Сохранить", self)
        act_save.setShortcut(QKeySequence.StandardKey.Save)
        act_save.triggered.connect(self.save_current)
        menu.addAction(act_save)
        act_quit = QAction("Выход", self)
        act_quit.setShortcut(QKeySequence.StandardKey.Quit)
        act_quit.triggered.connect(self.close)
        menu.addAction(act_quit)

    def _pick_images(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка с фото", self.images_dir)
        if folder:
            self._open_folders(folder, self.labels_dir)

    def _pick_labels(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для .txt меток", self.labels_dir)
        if folder:
            self.labels_dir = folder
            os.makedirs(self.labels_dir, exist_ok=True)
            self._refresh_list_marks()
            self.status.showMessage(f"Метки: {self.labels_dir}", 4000)

    def _open_folders(self, images: str, labels: str):
        if self._dirty and not self._confirm_discard():
            return
        self.images_dir = images
        self.labels_dir = labels
        os.makedirs(self.labels_dir, exist_ok=True)
        self.files = list_images(self.images_dir)
        self.index = 0
        self._populate_list()
        if self.files:
            self.load_index(0)
        else:
            self.status.showMessage("В папке нет изображений", 0)

    def _populate_list(self):
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for name in self.files:
            item = QListWidgetItem(name)
            lbl = yolo_path(self.labels_dir, name)
            if os.path.isfile(lbl):
                item.setForeground(Qt.GlobalColor.darkGreen)
            self.list_widget.addItem(item)
        self.list_widget.blockSignals(False)

    def _refresh_list_marks(self):
        for row, name in enumerate(self.files):
            item = self.list_widget.item(row)
            if not item:
                continue
            lbl = yolo_path(self.labels_dir, name)
            item.setForeground(
                Qt.GlobalColor.darkGreen if os.path.isfile(lbl) else Qt.GlobalColor.black
            )

    def _on_list_row(self, row: int):
        if row < 0 or row >= len(self.files):
            return
        if row == self.index:
            return
        if not self._maybe_save():
            self.list_widget.blockSignals(True)
            self.list_widget.setCurrentRow(self.index)
            self.list_widget.blockSignals(False)
            return
        self.load_index(row)

    def _confirm_discard(self) -> bool:
        answer = QMessageBox.question(
            self,
            "Несохранённые изменения",
            "Сохранить разметку перед продолжением?",
            QMessageBox.StandardButton.Save
            | QMessageBox.StandardButton.Discard
            | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            self.save_current()
        return True

    def _maybe_save(self) -> bool:
        if not self._dirty:
            return True
        return self._confirm_discard()

    def load_index(self, index: int):
        if not self.files:
            return
        self.index = max(0, min(index, len(self.files) - 1))
        name = self.files[self.index]
        path = os.path.join(self.images_dir, name)
        pixmap = QPixmap(path)
        if pixmap.isNull():
            img = QImage(path)
            pixmap = QPixmap.fromImage(img)
        boxes = load_yolo(yolo_path(self.labels_dir, name), pixmap.width(), pixmap.height())
        self.canvas.set_image(pixmap, boxes)
        self._dirty = False
        self.list_widget.blockSignals(True)
        self.list_widget.setCurrentRow(self.index)
        self.list_widget.blockSignals(False)
        cls = self.class_names[0] if self.class_names else "body_rust"
        self.status.showMessage(
            f"{self.index + 1}/{len(self.files)} — {name} | класс 0: {cls} | "
            f"рамок: {len(boxes)}",
            0,
        )

    def save_current(self):
        if not self.files:
            return
        name = self.files[self.index]
        pixmap = self.canvas._pixmap
        if not pixmap or pixmap.isNull():
            return
        label_file = yolo_path(self.labels_dir, name)
        save_yolo(label_file, self.canvas.boxes(), pixmap.width(), pixmap.height())
        self._dirty = False
        self._refresh_list_marks()
        self.status.showMessage(f"Сохранено: {label_file}", 3000)

    def mark_no_rust(self):
        self.canvas.clear_boxes()
        self._dirty = True
        self.save_current()

    def prev_image(self):
        if not self.files:
            return
        if not self._maybe_save():
            return
        self.load_index(self.index - 1 if self.index > 0 else len(self.files) - 1)

    def next_image(self):
        if not self.files:
            return
        if not self._maybe_save():
            return
        self.load_index(self.index + 1 if self.index < len(self.files) - 1 else 0)

    def keyPressEvent(self, event):
        key = event.key()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.canvas.delete_selected():
                self._dirty = True
            return
        if key == Qt.Key.Key_A or key == Qt.Key.Key_Left:
            self.prev_image()
            return
        if key in (Qt.Key.Key_D, Qt.Key.Key_Right, Qt.Key.Key_Space):
            self.next_image()
            return
        if key == Qt.Key.Key_N:
            self.mark_no_rust()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event):
        if self._dirty and not self._confirm_discard():
            event.ignore()
            return
        super().closeEvent(event)


def main() -> int:
    parser = argparse.ArgumentParser(description="Разметка ржавчины для YOLO")
    parser.add_argument(
        "--images",
        default=os.path.join(BASE_DIR, "images_sorted"),
        help="папка с фото",
    )
    parser.add_argument(
        "--labels",
        default=os.path.join(BASE_DIR, "datasets", "car_rust", "labels", "manual"),
        help="папка для .txt (YOLO)",
    )
    parser.add_argument("--classes", default=DEFAULT_CLASSES)
    args = parser.parse_args()

    app = QApplication(sys.argv)
    win = MainWindow(args.images, args.labels, args.classes)
    orig_release = win.canvas.mouseReleaseEvent

    def wrapped_release(event):
        before = len(win.canvas.boxes())
        orig_release(event)
        if len(win.canvas.boxes()) != before:
            win._dirty = True

    win.canvas.mouseReleaseEvent = wrapped_release  # type: ignore[method-assign]
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
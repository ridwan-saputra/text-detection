import sys
import cv2
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QTextEdit, QFileDialog, QMessageBox,
    QRubberBand, QSplitter, QDialog
)
from PyQt6.QtGui import QPixmap, QImage, QFont
from PyQt6.QtCore import Qt, QRect, QPoint, QSize, QThread, pyqtSignal, QTimer

from ocr_engine import OCREngine, OUTPUT_TEXT


# ------------------------------------------------------------
# WORKER THREAD (Mencegah GUI Freeze saat Inferensi CPU)
# ------------------------------------------------------------
class ModelLoaderThread(QThread):
    loaded = pyqtSignal(object)
    error = pyqtSignal(str)

    def run(self):
        try:
            engine = OCREngine()
            self.loaded.emit(engine)
        except Exception as e:
            self.error.emit(str(e))


class OCRWorkerThread(QThread):
    finished = pyqtSignal(np.ndarray, list, str)
    error = pyqtSignal(str)

    def __init__(self, engine: OCREngine, image: np.ndarray):
        super().__init__()
        self.engine = engine
        self.image = image

    def run(self):
        try:
            annotated_img, results, text = self.engine.run_ocr(self.image)
            self.finished.emit(annotated_img, results, text)
        except Exception as e:
            self.error.emit(str(e))


# ------------------------------------------------------------
# WIDGET GAMBAR DENGAN FITUR INTERACTIVE CROP
# ------------------------------------------------------------
class CropImageLabel(QLabel):
    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setText("Unggah foto atau ambil dari kamera")
        self.setStyleSheet("border: 2px dashed #666; background-color: #1e1e1e; color: #aaa;")
        self.setMinimumSize(450, 450)

        self.rubber_band = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self.origin = QPoint()
        self.crop_rect_widget = QRect()

        self.cv_image = None          # Gambar asli (BGR)
        self.displayed_pixmap = None  # Pixmap yang tampil di layar

    def set_cv_image(self, bgr_image: np.ndarray):
        self.cv_image = bgr_image.copy()
        self.crop_rect_widget = QRect()
        self.rubber_band.hide()
        self._update_display()

    def _update_display(self):
        if self.cv_image is None:
            return
        rgb_image = cv2.cvtColor(self.cv_image, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        self.displayed_pixmap = pixmap.scaled(
            self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        self.setPixmap(self.displayed_pixmap)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()

    def mousePressEvent(self, event):
        if self.cv_image is not None and event.button() == Qt.MouseButton.LeftButton:
            self.origin = event.position().toPoint()
            self.rubber_band.setGeometry(QRect(self.origin, QSize()))
            self.rubber_band.show()

    def mouseMoveEvent(self, event):
        if not self.origin.isNull():
            self.crop_rect_widget = QRect(self.origin, event.position().toPoint()).normalized()
            self.rubber_band.setGeometry(self.crop_rect_widget)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.origin = QPoint()

    def apply_crop(self) -> bool:
        """Memotong cv_image sesuai kotak seleksi user."""
        if self.cv_image is None or self.displayed_pixmap is None or self.crop_rect_widget.isEmpty():
            return False

        # Hitung offset posisi pixmap di tengah QLabel
        pm_w = self.displayed_pixmap.width()
        pm_h = self.displayed_pixmap.height()
        offset_x = (self.width() - pm_w) // 2
        offset_y = (self.height() - pm_h) // 2

        # Konversi koordinat widget ke koordinat pixmap
        x1 = max(0, self.crop_rect_widget.left() - offset_x)
        y1 = max(0, self.crop_rect_widget.top() - offset_y)
        x2 = min(pm_w, self.crop_rect_widget.right() - offset_x)
        y2 = min(pm_h, self.crop_rect_widget.bottom() - offset_y)

        if x2 - x1 < 10 or y2 - y1 < 10:
            return False

        # Skala kembali ke resolusi asli cv_image
        orig_h, orig_w = self.cv_image.shape[:2]
        scale_x = orig_w / pm_w
        scale_y = orig_h / pm_h

        real_x1 = int(x1 * scale_x)
        real_y1 = int(y1 * scale_y)
        real_x2 = int(x2 * scale_x)
        real_y2 = int(y2 * scale_y)

        cropped = self.cv_image[real_y1:real_y2, real_x1:real_x2]
        self.set_cv_image(cropped)
        return True


# ------------------------------------------------------------
# DIALOG KAMERA (AMBIL FOTO DARI WEBCAM LAPTOP)
# ------------------------------------------------------------
class CameraDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Ambil Foto Halaman Buku")
        self.resize(640, 520)
        self.captured_frame = None

        layout = QVBoxLayout(self)
        self.preview_label = QLabel("Membuka kamera...")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.preview_label)

        btn_capture = QPushButton("Jepret Foto")
        btn_capture.setStyleSheet("padding: 10px; font-weight: bold;")
        btn_capture.clicked.connect(self.capture_image)
        layout.addWidget(btn_capture)

        self.cap = cv2.VideoCapture(0)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            q_img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
            self.preview_label.setPixmap(
                QPixmap.fromImage(q_img).scaled(600, 420, Qt.AspectRatioMode.KeepAspectRatio)
            )

    def capture_image(self):
        if hasattr(self, "current_frame"):
            self.captured_frame = self.current_frame.copy()
        self.accept()

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap.isOpened():
            self.cap.release()
        super().closeEvent(event)


# ------------------------------------------------------------
# MAIN WINDOW APLIKASI DESKTOP
# ------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Handwriting Recognition - Storekeeper OCR")
        self.resize(1100, 680)

        self.engine = None
        self.original_loaded_image = None  # Untuk tombol Reset Crop

        self._setup_ui()
        self._init_ocr_engine()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # Baris Tombol Atas
        toolbar = QHBoxLayout()

        self.btn_upload = QPushButton("1. Upload Foto")
        self.btn_camera = QPushButton("2. Ambil Foto Kamera")
        self.btn_crop = QPushButton("3. Terapkan Crop")
        self.btn_reset = QPushButton("Reset Gambar")
        self.btn_ocr = QPushButton("4. Baca Teks (OCR)")
        self.btn_save = QPushButton("5. Simpan Teks (.txt)")

        self.btn_ocr.setStyleSheet("background-color: #2e7d32; color: white; font-weight: bold; padding: 6px 12px;")
        self.btn_ocr.setEnabled(False)

        toolbar.addWidget(self.btn_upload)
        toolbar.addWidget(self.btn_camera)
        toolbar.addWidget(self.btn_crop)
        toolbar.addWidget(self.btn_reset)
        toolbar.addWidget(self.btn_ocr)
        toolbar.addWidget(self.btn_save)
        main_layout.addLayout(toolbar)

        # Area Utama: Kiri (Gambar & Crop), Kanan (Hasil Teks Editable)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.image_viewer = CropImageLabel()
        splitter.addWidget(self.image_viewer)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        lbl_editor = QLabel("Hasil Pembacaan OCR (Dapat Diedit Langsung):")
        lbl_editor.setStyleSheet("font-weight: bold;")
        right_layout.addWidget(lbl_editor)

        self.text_editor = QTextEdit()
        self.text_editor.setFont(QFont("Monospace", 11))
        self.text_editor.setPlaceholderText("Teks hasil pembacaan akan muncul di sini...\nTanda [?] menandakan confidence di bawah 50%.")
        right_layout.addWidget(self.text_editor)

        splitter.addWidget(right_panel)
        splitter.setSizes([550, 550])
        main_layout.addWidget(splitter)

        # Status Bar
        self.status_label = QLabel("Memuat model EasyOCR di latar belakang...")
        self.statusBar().addWidget(self.status_label)

        # Koneksi Event
        self.btn_upload.clicked.connect(self.upload_image)
        self.btn_camera.clicked.connect(self.open_camera)
        self.btn_crop.clicked.connect(self.crop_image)
        self.btn_reset.clicked.connect(self.reset_image)
        self.btn_ocr.clicked.connect(self.process_ocr)
        self.btn_save.clicked.connect(self.save_text)

    def _init_ocr_engine(self):
        self.loader_thread = ModelLoaderThread()
        self.loader_thread.loaded.connect(self._on_model_loaded)
        self.loader_thread.error.connect(lambda err: self.status_label.setText(f"Gagal memuat model: {err}"))
        self.loader_thread.start()

    def _on_model_loaded(self, engine):
        self.engine = engine
        self.btn_ocr.setEnabled(True)
        self.status_label.setText("Siap! Silakan upload atau ambil foto, lalu drag mouse pada gambar untuk crop.")

    def upload_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Pilih Foto Halaman Buku", "", "Images (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if file_path:
            img = cv2.imread(file_path)
            if img is not None:
                self.original_loaded_image = img.copy()
                self.image_viewer.set_cv_image(img)
                self.status_label.setText(f"Foto dimuat: {file_path} (Drag mouse di gambar untuk area crop)")

    def open_camera(self):
        dialog = CameraDialog(self)
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.captured_frame is not None:
            self.original_loaded_image = dialog.captured_frame.copy()
            self.image_viewer.set_cv_image(dialog.captured_frame)
            self.status_label.setText("Foto dari kamera berhasil diambil.")

    def crop_image(self):
        if self.image_viewer.apply_crop():
            self.status_label.setText("Gambar berhasil di-crop.")
        else:
            QMessageBox.information(self, "Info Crop", "Silakan klik dan tahan (drag) mouse pada gambar untuk memilih area crop terlebih dahulu.")

    def reset_image(self):
        if self.original_loaded_image is not None:
            self.image_viewer.set_cv_image(self.original_loaded_image)
            self.status_label.setText("Gambar dikembalikan ke ukuran semula.")

    def process_ocr(self):
        if self.engine is None or self.image_viewer.cv_image is None:
            QMessageBox.warning(self, "Peringatan", "Masukkan foto terlebih dahulu sebelum menjalankan OCR.")
            return

        self.btn_ocr.setEnabled(False)
        self.status_label.setText("Sedang membaca tulisan tangan... Mohon tunggu.")

        self.worker = OCRWorkerThread(self.engine, self.image_viewer.cv_image)
        self.worker.finished.connect(self._on_ocr_finished)
        self.worker.error.connect(self._on_ocr_error)
        self.worker.start()

    def _on_ocr_finished(self, annotated_img, results, extracted_text):
        self.image_viewer.set_cv_image(annotated_img)
        self.text_editor.setPlainText(extracted_text)
        self.btn_ocr.setEnabled(True)
        self.status_label.setText(f"Selesai! Terdeteksi {len(results)} blok teks.")

    def _on_ocr_error(self, err_msg):
        self.btn_ocr.setEnabled(True)
        self.status_label.setText("Terjadi kesalahan saat OCR.")
        QMessageBox.critical(self, "Error OCR", err_msg)

    def save_text(self):
        content = self.text_editor.toPlainText()
        if not content.strip():
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Simpan Hasil Teks", str(OUTPUT_TEXT), "Text Files (*.txt)"
        )
        if file_path:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)
            self.status_label.setText(f"Teks tersimpan di: {file_path}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())

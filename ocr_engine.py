import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import cv2
import numpy as np
import torch
import easyocr
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

PROCESSED_IMAGE = OUTPUT_DIR / "processed.jpg"
OUTPUT_IMAGE = OUTPUT_DIR / "result.jpg"
OUTPUT_TEXT = OUTPUT_DIR / "result.txt"

MAX_IMAGE_SIZE = 1600
OCR_LANGUAGES = ["en", "id"]  # Tambahkan "id" jika ingin deteksi campuran Indonesia-Inggris
CONFIDENCE_THRESHOLD = 0.50
CPU_THREADS = 2


class OCREngine:
    def __init__(self):
        self._configure_torch()
        self.reader = easyocr.Reader(
            OCR_LANGUAGES,
            gpu=False,
            quantize=False,
            verbose=False
        )

    def _configure_torch(self):
        torch.set_num_threads(CPU_THREADS)
        torch.backends.nnpack.set_flags(False)
        torch.backends.mkldnn.enabled = False

    def resize_image(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        largest_side = max(height, width)
        if largest_side > MAX_IMAGE_SIZE:
            scale = MAX_IMAGE_SIZE / largest_side
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        return image

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        denoised = cv2.bilateralFilter(enhanced, d=5, sigmaColor=50, sigmaSpace=50)
        cv2.imwrite(str(PROCESSED_IMAGE), denoised)
        return denoised

    def sort_results(self, results):
        def get_position(result):
            box = result[0]
            center_y = sum(pt[1] for pt in box) / 4
            center_x = sum(pt[0] for pt in box) / 4
            # Toleransi baris (15px) agar teks sejajar horizontal tetap terbaca kiri-ke-kanan
            return (round(center_y / 15), center_x)
        return sorted(results, key=get_position)

    def draw_results(self, image: np.ndarray, results) -> np.ndarray:
        output = image.copy()
        for index, (box, text, confidence) in enumerate(results):
            points = np.array(box, dtype=np.int32)
            color = (0, 255, 0) if confidence >= CONFIDENCE_THRESHOLD else (0, 165, 255)
            cv2.polylines(output, [points], isClosed=True, color=color, thickness=2)
            x = int(points[0][0])
            y = max(20, int(points[0][1]) - 8)
            cv2.putText(output, str(index + 1), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return output

    def run_ocr(self, bgr_image: np.ndarray):
        resized = self.resize_image(bgr_image)
        processed = self.preprocess_image(resized)

        raw_results = self.reader.readtext(
            processed,
            detail=1,
            paragraph=False,
            decoder="greedy",
            batch_size=1,
            workers=0,
            canvas_size=1280,
            mag_ratio=1.0,
            text_threshold=0.6,
            low_text=0.3,
            link_threshold=0.3,
            contrast_ths=0.1,
            adjust_contrast=0.5
        )

        if not raw_results:
            return resized, [], "Tidak ada teks tulisan tangan yang terdeteksi."

        sorted_res = self.sort_results(raw_results)
        annotated_img = self.draw_results(resized, sorted_res)
        cv2.imwrite(str(OUTPUT_IMAGE), annotated_img)

        plain_lines = []
        for _, text, conf in sorted_res:
            if conf < CONFIDENCE_THRESHOLD:
                plain_lines.append(f"{text} [?] ")
            else:
                plain_lines.append(text)

        extracted_text = "\n".join(plain_lines)
        return annotated_img, sorted_res, extracted_text

# Deteksi Tulisan (OCR)

Aplikasi desktop untuk mendeteksi dan mengekstrak teks dari gambar menggunakan **EasyOCR**, **OpenCV**, dan **PyQt6**.

## Fitur

- Upload gambar (PNG, JPG, JPEG, BMP, WEBP).
- Mengambil gambar langsung dari webcam.
- Crop gambar secara interaktif.
- Deteksi teks menggunakan EasyOCR.
- Mendukung bahasa Indonesia dan Inggris.
- Mengedit hasil OCR secara langsung.
- Menyimpan hasil OCR ke file `.txt`.

## Teknologi

- Python
- PyQt6
- OpenCV
- NumPy
- EasyOCR
- PyTorch
- TorchVision

## Instalasi

Clone repository:

```bash
git clone https://github.com/username/OCR_Project.git
cd OCR_Project
```

Buat virtual environment:

```bash
python -m venv venv
```

Aktifkan virtual environment.

**Windows:**

```powershell
venv\Scripts\activate
```

**Linux:**

```bash
source venv/bin/activate
```

Install dependency:

```bash
pip install -r requirements.txt
```

## Menjalankan Aplikasi

```bash
python app_gui.py
```

Catatan: Pada penggunaan pertama, EasyOCR mungkin perlu mengunduh model OCR secara otomatis. Pastikan koneksi internet tersedia.

## Bahasa OCR

Saat ini aplikasi menggunakan:

- English (`en`)
- Indonesian (`id`)

## Output

Hasil pembacaan OCR dapat diedit langsung di aplikasi dan disimpan dalam format `.txt`.

## Lisensi

Belum ditentukan.

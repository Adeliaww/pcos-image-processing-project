# Pengolahan Citra USG Ovarium — Dataset PCOS

Proyek EAS mata kuliah **Teknologi Pencitraan Medis**. Program ini membaca seluruh citra USG ovarium dari dataset PCOS, menerapkan lebih dari 20 metode pengolahan citra, lalu menampilkan hasil sebelum dan sesudah untuk tiap kelas.

> Proyek ini hanya sampai tahap pengolahan citra. Tidak ada pelatihan model machine learning maupun klasifikasi.

![Segmentasi region gelap](hasil_pengolahan/10_segmentasi.png)

## Dataset

[PCOS Detection using Ultrasound Images](https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images) (Kaggle)

| Kelas | Arti | Jumlah citra |
| --- | --- | --- |
| `infected` | Ovarium dengan PCOS | 1.562 |
| `notinfected` | Ovarium normal | 2.284 |

Dataset **tidak** disertakan di repository ini. Unduh dari Kaggle, lalu ekstrak sehingga strukturnya seperti ini:

```text
data/
├── train/
│   ├── infected/
│   └── notinfected/
└── test/
    ├── infected/
    └── notinfected/
```

Catatan: ada 10 file berukuran 0 byte di folder `test`. Program melewatinya secara otomatis.

## Metode yang digunakan

| Kelompok | Metode |
| --- | --- |
| Praproses | Resize 384×384, grayscale |
| Peningkatan kontras | Histogram equalization, CLAHE |
| Reduksi noise | Gaussian blur, median filter, bilateral filter |
| Penajaman | Unsharp masking, Laplacian sharpening |
| Thresholding | Global, Otsu, adaptif (di dalam ROI) |
| Deteksi tepi | Sobel, Laplacian, Canny |
| Morfologi | Erosi, dilasi, opening, closing, gradien morfologi |
| Segmentasi | ROI sektor USG + Otsu dua tahap + morfologi + seleksi kontur |

## Cara menjalankan

1. Clone repository dan masuk ke foldernya:

   ```bash
   git clone https://github.com/<username>/<nama-repo>.git
   cd <nama-repo>
   ```

2. Install library yang dibutuhkan (Python 3.8 ke atas):

   ```bash
   pip install -r requirements.txt
   ```

3. Letakkan dataset di folder `data/` (lihat struktur di atas), lalu jalankan:

   ```bash
   python pcos_image_processing.py --data data
   ```

Proses seluruh dataset memakan waktu sekitar 2 menit. Semua hasil tersimpan di folder `hasil_pengolahan/`.

### Opsi tambahan

| Opsi | Fungsi |
| --- | --- |
| `--data <folder>` | Lokasi folder dataset (berisi `train/` dan `test/`) |
| `--out <folder>` | Lokasi folder hasil (default: `hasil_pengolahan`) |
| `--simpan-semua` | Menyimpan hasil olah setiap citra (CLAHE + median, mask, overlay) |
| `--tampilkan` | Menampilkan figure di layar selain menyimpannya |

## Hasil

| File | Isi |
| --- | --- |
| `01_sampel_dataset.png` | Sampel acak 6 citra per kelas |
| `02_distribusi_kelas.png` | Jumlah citra per kelas di train dan test |
| `03_peningkatan_kontras.png` | Grayscale vs histogram equalization vs CLAHE |
| `04_histogram.png` | Histogram intensitas sebelum dan sesudah |
| `05_filtering.png` | Gaussian, median, dan bilateral filter |
| `06_penajaman.png` | Unsharp masking dan Laplacian sharpening |
| `07_thresholding.png` | Threshold global, Otsu, dan adaptif |
| `08_deteksi_tepi.png` | Sobel, Laplacian, dan Canny |
| `09_morfologi.png` | Erosi, dilasi, opening, closing, gradien |
| `10_segmentasi.png` | Segmentasi kandidat folikel/kista |
| `11_pipeline_infected.png` | Seluruh tahap untuk citra PCOS |
| `12_pipeline_notinfected.png` | Seluruh tahap untuk citra Normal |
| `13_statistik_dataset.png` | Statistik hasil pengolahan seluruh citra |
| `statistik_per_citra.csv` | Nilai metrik untuk setiap citra |

Ringkasan statistik dari 3.846 citra:

| Metrik (rata-rata) | PCOS | Normal |
| --- | --- | --- |
| Jumlah region gelap per citra | 9,06 | 3,71 |
| Luas region gelap (% ROI) | 7,70 | 1,66 |
| Kontras grayscale → CLAHE | 45,4 → 60,9 | 34,9 → 51,6 |

![Statistik dataset](hasil_pengolahan/13_statistik_dataset.png)

## Struktur repository

```text
.
├── pcos_image_processing.py   # kode program utama
├── requirements.txt           # daftar library
├── hasil_pengolahan/          # contoh hasil visualisasi
└── README.md
```

## Anggota kelompok

| Nama | NRP |
| --- | --- |
| [nama] | [NRP] |
| [nama] | [NRP] |
| [nama] | [NRP] |
| [nama] | [NRP] |

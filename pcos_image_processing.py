"""
===============================================================================
 EAS Teknologi Pencitraan Medis
 Pengolahan Citra Ultrasonografi (USG) Ovarium — Dataset PCOS
-------------------------------------------------------------------------------
 Dataset : PCOS Detection using Ultrasound Images (Kaggle)
           https://www.kaggle.com/datasets/anaghachoudhari/pcos-detection-using-ultrasound-images
 Kelas   : infected    -> ovarium dengan PCOS (polikistik)
           notinfected -> ovarium normal

 Alur program
   1. Membaca seluruh citra (train + test) dari kedua kelas.
   2. Menerapkan metode pengolahan citra:
        a. Konversi & peningkatan kontras : grayscale, histogram equalization, CLAHE
        b. Filtering / reduksi noise      : Gaussian, median, bilateral
        c. Penajaman                      : unsharp masking, Laplacian sharpening
        d. Thresholding                   : global, Otsu, adaptive
        e. Deteksi tepi                   : Sobel, Laplacian, Canny
        f. Morfologi                      : erosi, dilasi, opening, closing, gradien
        g. Segmentasi region gelap (kandidat folikel/kista) dengan
           ROI + Otsu dua tahap + morfologi + analisis kontur
   3. Visualisasi sebelum & sesudah untuk 1 citra perwakilan per kelas.
   4. Statistik deskriptif dari seluruh citra (bukan klasifikasi / machine learning).

 Kebutuhan : Python 3.8+, opencv-python, numpy, matplotlib
             pip install opencv-python numpy matplotlib

 Cara pakai:
   python pcos_image_processing.py
   python pcos_image_processing.py --data "D:/folder/data" --out "hasil"
   python pcos_image_processing.py --simpan-semua      (simpan hasil olah tiap citra)
   python pcos_image_processing.py --tampilkan         (tampilkan figure di layar)
===============================================================================
"""

import argparse
import csv
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # default: simpan ke file; diganti otomatis bila --tampilkan
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import ScaledTranslation


# =============================================================================
# 1. KONFIGURASI
# =============================================================================
DATA_DIR = Path(r"C:\Users\Adeliaw\Documents\Codinganku (py)\dataset pcos\data")
OUTPUT_DIR = Path(__file__).resolve().parent / "hasil_pengolahan"

SPLITS = ("train", "test")
CLASSES = OrderedDict([
    ("infected", "PCOS (infected)"),
    ("notinfected", "Normal (notinfected)"),
])
# Citra perwakilan tiap kelas (dipilih karena strukturnya paling jelas).
# Jika file tidak ditemukan, program memakai citra pertama di kelas tersebut.
REPRESENTATIVE = {
    "infected": "img2.jpg",
    "notinfected": "img3.jpg",
}

IMG_SIZE = 384                 # semua citra diseragamkan ke 384 x 384 piksel
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Warna identitas kelas pada grafik (dipakai konsisten di semua figure)
CLASS_COLOR = {"infected": "#f47230", "notinfected": "#257de0"}
HIGHLIGHT = "#ffb000"          # warna kontur hasil segmentasi
ROI_COLOR = "#5ec8ff"          # warna batas ROI
TEXT = "#1f1f1f"
TEXT_MUTED = "#6b6b6b"
GRID = "#e6e6e6"


def atur_gaya_plot():
    """Gaya visual seragam untuk semua figure."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlepad": 6,
        "axes.edgecolor": "#c8c8c8",
        "axes.labelcolor": TEXT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "text.color": TEXT,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
    })


# =============================================================================
# 2. BACA DATASET (MULTIPLE IMAGE)
# =============================================================================
def baca_citra(path):
    """Membaca citra (aman untuk path Windows yang mengandung spasi/simbol)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:                       # file kosong / rusak
        return None
    try:
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except cv2.error:
        return None


def simpan_citra(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if ok:
        buf.tofile(str(path))


def daftar_file_dataset(data_dir):
    """Mengembalikan {kelas: [(split, path), ...]} dan daftar file kosong yang dilewati."""
    dataset = OrderedDict((k, []) for k in CLASSES)
    kosong = []
    for split in SPLITS:
        for kelas in CLASSES:
            folder = data_dir / split / kelas
            if not folder.is_dir():
                continue
            files = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)
            for p in files:
                if p.stat().st_size == 0:          # file 0 byte tidak bisa dibaca
                    kosong.append(p)
                else:
                    dataset[kelas].append((split, p))
    return dataset, kosong


def pilih_perwakilan(dataset):
    """Memilih 1 citra perwakilan per kelas."""
    hasil = {}
    for kelas, items in dataset.items():
        target = REPRESENTATIVE.get(kelas, "")
        cocok = [p for _, p in items if p.name == target]
        hasil[kelas] = cocok[0] if cocok else items[0][1]
    return hasil


def praproses(img_bgr):
    """Resize ke ukuran seragam dan konversi ke grayscale."""
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


# =============================================================================
# 3. METODE PENGOLAHAN CITRA
# =============================================================================
def kernel(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


# --- 3a. Peningkatan kontras -------------------------------------------------
def histogram_equalization(gray):
    return cv2.equalizeHist(gray)


def clahe(gray, clip=2.0, tile=8):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


# --- 3b. Filtering / reduksi noise speckle ------------------------------------
def gaussian_blur(gray, k=7):
    return cv2.GaussianBlur(gray, (k, k), 0)


def median_filter(gray, k=7):
    return cv2.medianBlur(gray, k)


def bilateral_filter(gray):
    return cv2.bilateralFilter(gray, d=9, sigmaColor=60, sigmaSpace=9)


# --- 3c. Penajaman -------------------------------------------------------------
def unsharp_masking(gray, amount=1.5, k=9):
    blur = cv2.GaussianBlur(gray, (k, k), 0)
    return cv2.addWeighted(gray, 1 + amount, blur, -amount, 0)


def laplacian_sharpening(gray):
    k = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(gray, -1, k)


# --- 3d. Thresholding ------------------------------------------------------------
# Folikel/kista tampak gelap (anechoic) pada USG, sehingga dipakai THRESH_BINARY_INV:
# piksel gelap -> putih (objek), piksel terang -> hitam (latar).
# Thresholding hanya dihitung di dalam ROI (sektor USG) agar latar hitam di luar
# sektor tidak ikut terdeteksi sebagai objek.
def threshold_global(gray, roi, t=70):
    biner = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)[1]
    return cv2.bitwise_and(biner, roi)


def threshold_otsu(gray, roi):
    t, _ = cv2.threshold(gray[roi > 0], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    biner = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)[1]
    return cv2.bitwise_and(biner, roi), t


def threshold_adaptive(gray, roi):
    biner = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, 31, 7)
    return cv2.bitwise_and(biner, roi)


# --- 3e. Deteksi tepi --------------------------------------------------------------
def sobel(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.convertScaleAbs(cv2.magnitude(gx, gy))


def laplacian_edge(gray):
    return cv2.convertScaleAbs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3))


def canny(gray):
    return cv2.Canny(gray, 40, 110)


# --- 3f. Morfologi -----------------------------------------------------------------
def morfologi(biner, k=5):
    se = kernel(k)
    return OrderedDict([
        ("Erosi", cv2.erode(biner, se)),
        ("Dilasi", cv2.dilate(biner, se)),
        ("Opening", cv2.morphologyEx(biner, cv2.MORPH_OPEN, se)),
        ("Closing", cv2.morphologyEx(biner, cv2.MORPH_CLOSE, se)),
        ("Gradien morfologi", cv2.morphologyEx(biner, cv2.MORPH_GRADIENT, se)),
    ])


# --- 3g. Segmentasi region gelap (kandidat folikel/kista) --------------------------
def buat_roi(gray):
    """Mask area sektor USG: membuang latar hitam, padding, dan tepi citra."""
    f = gray.astype(np.float32)
    mean = cv2.blur(f, (7, 7))
    std = np.sqrt(np.maximum(cv2.blur(f * f, (7, 7)) - mean * mean, 0))
    roi = ((std > 3) & (cv2.medianBlur(gray, 5) > 12)).astype(np.uint8) * 255
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kernel(7))
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, kernel(21))

    n, label, stats, _ = cv2.connectedComponentsWithStats(roi)
    if n > 1:                                          # ambil komponen terbesar
        terbesar = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        roi = (label == terbesar).astype(np.uint8) * 255
    kontur, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    penuh = np.zeros_like(roi)
    cv2.drawContours(penuh, kontur, -1, 255, thickness=-1)      # isi lubang
    penuh[:2, :] = penuh[-2:, :] = 0                           # tepi citra = batas ROI
    penuh[:, :2] = penuh[:, -2:] = 0
    return cv2.erode(penuh, kernel(15))


def segmentasi_region_gelap(gray, roi):
    """
    1) median + CLAHE + Gaussian       -> redam speckle, perjelas kontras
    2) Otsu dua tahap di dalam ROI      -> ambang untuk kelompok piksel paling gelap
    3) opening + closing                -> buang bintik kecil, rapikan bentuk
    4) analisis kontur                  -> saring luas, kebulatan, kontras dinding
    """
    halus = cv2.GaussianBlur(clahe(cv2.medianBlur(gray, 7)), (9, 9), 0)
    nilai = halus[roi > 0]
    t1, _ = cv2.threshold(nilai, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t2, _ = cv2.threshold(nilai[nilai < t1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    biner = ((halus < t2) & (roi > 0)).astype(np.uint8) * 255
    biner = cv2.morphologyEx(biner, cv2.MORPH_OPEN, kernel(5), iterations=2)
    biner = cv2.morphologyEx(biner, cv2.MORPH_CLOSE, kernel(5))

    luas_roi = max(cv2.countNonZero(roi), 1)
    tepi_roi = cv2.subtract(roi, cv2.erode(roi, kernel(9)))
    kontur, _ = cv2.findContours(biner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    terpilih = []
    mask_akhir = np.zeros_like(biner)
    for c in kontur:
        luas = cv2.contourArea(c)
        keliling = cv2.arcLength(c, True)
        if keliling == 0 or not (0.002 * luas_roi < luas < 0.08 * luas_roi):
            continue
        if 4 * np.pi * luas / keliling ** 2 < 0.45:       # kebulatan
            continue
        m = np.zeros_like(biner)
        cv2.drawContours(m, [c], -1, 255, thickness=-1)
        if cv2.countNonZero(cv2.bitwise_and(m, tepi_roi)):  # menempel tepi ROI
            continue
        cincin = cv2.subtract(cv2.dilate(m, kernel(9)), m)
        if cv2.mean(halus, cincin)[0] - cv2.mean(halus, m)[0] < 20:  # dinding kurang kontras
            continue
        terpilih.append(c)
        mask_akhir = cv2.bitwise_or(mask_akhir, m)

    return {
        "halus": halus, "ambang": t2, "biner": biner,
        "mask": mask_akhir, "kontur": terpilih,
        "luas_persen": 100.0 * cv2.countNonZero(mask_akhir) / luas_roi,
    }


def overlay_kontur(gray, kontur, roi=None):
    """Gambar kontur hasil segmentasi di atas citra asli (RGB untuk matplotlib)."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    hex2rgb = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
    if roi is not None:
        batas, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, batas, -1, hex2rgb(ROI_COLOR), 1, cv2.LINE_AA)
    cv2.drawContours(rgb, kontur, -1, hex2rgb(HIGHLIGHT), 2, cv2.LINE_AA)
    return rgb


# =============================================================================
# 4. PIPELINE LENGKAP UNTUK SATU CITRA
# =============================================================================
def proses_citra(img_bgr):
    """Menjalankan semua metode dan mengembalikan hasil per tahap."""
    img, gray = praproses(img_bgr)
    h = OrderedDict()
    h["Citra asli"] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h["Grayscale"] = gray

    h["Histogram equalization"] = histogram_equalization(gray)
    h["CLAHE"] = clahe(gray)

    h["Gaussian blur"] = gaussian_blur(gray)
    h["Median filter"] = median_filter(gray)
    h["Bilateral filter"] = bilateral_filter(gray)

    dasar = median_filter(clahe(gray), 5)        # citra bersih sebagai dasar tahap lanjut
    h["CLAHE + median"] = dasar
    h["Unsharp masking"] = unsharp_masking(dasar)
    h["Laplacian sharpening"] = laplacian_sharpening(dasar)

    roi = buat_roi(gray)
    h["Threshold global (T=70)"] = threshold_global(dasar, roi)
    otsu, t_otsu = threshold_otsu(dasar, roi)
    h[f"Threshold Otsu (T={t_otsu:.0f})"] = otsu
    h["Threshold adaptif"] = threshold_adaptive(dasar, roi)

    h["Sobel"] = sobel(dasar)
    h["Laplacian"] = laplacian_edge(dasar)
    h["Canny"] = canny(dasar)

    h.update(morfologi(otsu))

    seg = segmentasi_region_gelap(gray, roi)
    h["ROI sektor USG"] = roi
    h["Mask region gelap"] = seg["mask"]
    h["Hasil segmentasi"] = overlay_kontur(gray, seg["kontur"], roi)
    h["_info_segmentasi"] = (f"{len(seg['kontur'])} region terdeteksi · "
                             f"{seg['luas_persen']:.1f}% luas ROI")
    return h, gray, roi, seg, t_otsu


# =============================================================================
# 5. PEMROSESAN SELURUH DATASET + STATISTIK
# =============================================================================
def entropi(gray, mask):
    hist = cv2.calcHist([gray], [0], mask, [256], [0, 256]).ravel()
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def ukur_citra(img_bgr):
    _, gray = praproses(img_bgr)
    roi = buat_roi(gray)
    seg = segmentasi_region_gelap(gray, roi)
    cl = clahe(gray)
    tepi = canny(median_filter(cl, 5))
    luas_roi = max(cv2.countNonZero(roi), 1)
    return {
        "kontras_sebelum": float(gray[roi > 0].std()),
        "kontras_sesudah": float(cl[roi > 0].std()),
        "entropi_sebelum": entropi(gray, roi),
        "entropi_sesudah": entropi(cl, roi),
        "kepadatan_tepi_persen": 100.0 * cv2.countNonZero(cv2.bitwise_and(tepi, roi)) / luas_roi,
        "jumlah_region_gelap": len(seg["kontur"]),
        "luas_region_gelap_persen": seg["luas_persen"],
    }, gray, seg


def proses_dataset(dataset, out_dir, simpan_semua=False):
    rows = []
    total = sum(len(v) for v in dataset.values())
    n, t0 = 0, time.time()
    gagal = []
    for kelas, items in dataset.items():
        for split, path in items:
            n += 1
            img = baca_citra(path)
            if img is None:
                gagal.append(path.name)
                continue
            metrik, gray, seg = ukur_citra(img)
            rows.append({"file": path.name, "split": split, "kelas": kelas, **metrik})

            if simpan_semua:
                base = out_dir / "citra_hasil" / split / kelas
                simpan_citra(base / "clahe_median" / path.name, seg["halus"])
                simpan_citra(base / "mask" / (path.stem + ".png"), seg["mask"])
                simpan_citra(base / "overlay" / path.name,
                             cv2.cvtColor(overlay_kontur(gray, seg["kontur"]), cv2.COLOR_RGB2BGR))

            if n % 25 == 0 or n == total:
                pct = n / total
                bar = "#" * int(pct * 30)
                print(f"\r   [{bar:<30}] {n:>4}/{total}  ({time.time() - t0:5.1f} s)",
                      end="", flush=True)
    print()
    if gagal:
        print(f"   {len(gagal)} file gagal dibaca dan dilewati: {', '.join(gagal[:5])}"
              + (" ..." if len(gagal) > 5 else ""))
    return rows


def simpan_csv(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def ringkasan_statistik(rows):
    kolom = [k for k in rows[0] if k not in ("file", "split", "kelas")]
    ringkas = OrderedDict()
    for kelas in CLASSES:
        data = [r for r in rows if r["kelas"] == kelas]
        ringkas[kelas] = {k: (np.mean([r[k] for r in data]), np.std([r[k] for r in data]))
                          for k in kolom}
        ringkas[kelas]["n"] = len(data)
    return ringkas, kolom


# =============================================================================
# 6. VISUALISASI
# =============================================================================
def tampil(ax, img, judul=None, sub=None):
    ax.imshow(img, cmap=None if img.ndim == 3 else "gray", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if judul:
        ax.set_title(judul, loc="left")
    if sub:
        ax.text(0, -0.04, sub, transform=ax.transAxes, va="top", ha="left",
                fontsize=8, color=TEXT_MUTED)


def label_baris(ax, kelas):
    """Label kelas di sisi kiri baris: penanda warna + nama kelas."""
    fig = ax.figure
    geser = lambda inci: ax.transAxes + ScaledTranslation(-inci, 0, fig.dpi_scale_trans)
    ax.text(0, 0.5, CLASSES[kelas], transform=geser(0.13), rotation=90,
            ha="center", va="center", fontsize=10, fontweight="bold", color=TEXT)
    fig.add_artist(Line2D([0, 0], [0.36, 0.64], transform=geser(0.29),
                          color=CLASS_COLOR[kelas], lw=4, solid_capstyle="butt"))


def judul_figure(fig, judul, keterangan):
    fig.text(0.012, 0.985, judul, fontsize=14, fontweight="bold", va="top", ha="left")
    fig.text(0.012, 0.985 - 0.042 * (8 / fig.get_figheight()), keterangan,
             fontsize=9.5, color=TEXT_MUTED, va="top", ha="left")


def simpan_figure(fig, path, tampilkan):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.25)
    if not tampilkan:
        plt.close(fig)
    print(f"   - {path.name}")


def fig_sampel_dataset(dataset, path, tampilkan, n_per_kelas=6, seed=7):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(2, n_per_kelas, figsize=(2.1 * n_per_kelas + 0.6, 5.4))
    for r, (kelas, items) in enumerate(dataset.items()):
        pilih = rng.choice(len(items), n_per_kelas, replace=False)
        for c, idx in enumerate(pilih):
            split, p = items[idx]
            img, _ = praproses(baca_citra(p))
            tampil(axes[r, c], cv2.cvtColor(img, cv2.COLOR_BGR2RGB), sub=f"{split}/{p.name}")
        label_baris(axes[r, 0], kelas)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.82, bottom=0.04, wspace=0.06, hspace=0.18)
    judul_figure(fig, "Sampel Dataset USG Ovarium",
                 f"{n_per_kelas} citra acak per kelas, diseragamkan ke {IMG_SIZE}×{IMG_SIZE} piksel")
    simpan_figure(fig, path, tampilkan)


def fig_distribusi_kelas(dataset, path, tampilkan):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(SPLITS))
    w = 0.36
    for i, kelas in enumerate(CLASSES):
        jumlah = [sum(1 for s, _ in dataset[kelas] if s == split) for split in SPLITS]
        pos = x + (i - 0.5) * (w + 0.02)
        bars = ax.bar(pos, jumlah, width=w, color=CLASS_COLOR[kelas], label=CLASSES[kelas],
                      edgecolor="white", linewidth=1.5, zorder=3)
        for b, v in zip(bars, jumlah):
            ax.text(b.get_x() + b.get_width() / 2, v + 15, f"{v:,}".replace(",", "."),
                    ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.set_xticks(x, [s.capitalize() for s in SPLITS])
    ax.set_ylabel("Jumlah citra")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", ".")))
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.02), ncol=2,
              handlelength=1.2, borderaxespad=0)
    total = sum(len(v) for v in dataset.values())
    fig.subplots_adjust(top=0.72)
    judul_figure(fig, "Distribusi Kelas", f"Total {total:,} citra dibaca dari folder train dan test".replace(",", "."))
    simpan_figure(fig, path, tampilkan)


def fig_perbandingan(hasil, tahap, judul, keterangan, path, tampilkan):
    """Grid sebelum & sesudah: baris = kelas, kolom = tahap pengolahan."""
    n = len(tahap)
    fig, axes = plt.subplots(2, n, figsize=(2.55 * n + 0.5, 6.0))
    for r, kelas in enumerate(CLASSES):
        for c, nama in enumerate(tahap):
            sub = hasil[kelas]["_info_segmentasi"] if nama == "Hasil segmentasi" else None
            tampil(axes[r, c], hasil[kelas][nama], judul=nama if r == 0 else None, sub=sub)
            if r == 0:
                axes[r, c].text(0, 1.14, "SEBELUM" if c == 0 else "SESUDAH",
                                transform=axes[r, c].transAxes, fontsize=7.5,
                                fontweight="bold", color=TEXT_MUTED, va="bottom")
        label_baris(axes[r, 0], kelas)
    # garis pemisah tipis antara kolom "sebelum" dan kolom "sesudah"
    fig.subplots_adjust(left=0.065, right=0.995, top=0.79, bottom=0.04, wspace=0.06, hspace=0.12)
    x = (axes[0, 0].get_position().x1 + axes[0, 1].get_position().x0) / 2
    fig.add_artist(Line2D([x, x], [0.02, 0.85], color="#bdbdbd", lw=1, ls=(0, (3, 3))))
    judul_figure(fig, judul, keterangan)
    simpan_figure(fig, path, tampilkan)


def fig_pipeline_kelas(h, kelas, path, tampilkan):
    """Semua tahap untuk 1 citra perwakilan, dikelompokkan per kategori metode."""
    otsu = next(k for k in h if k.startswith("Threshold Otsu ("))
    grup = [
        ("Konversi & kontras", ["Citra asli", "Grayscale", "Histogram equalization", "CLAHE"]),
        ("Reduksi noise", ["Gaussian blur", "Median filter", "Bilateral filter", "CLAHE + median"]),
        ("Penajaman & threshold", ["Unsharp masking", "Laplacian sharpening",
                                   "Threshold global (T=70)", otsu]),
        ("Threshold & deteksi tepi", ["Threshold adaptif", "Sobel", "Laplacian", "Canny"]),
        ("Morfologi", ["Erosi", "Dilasi", "Opening", "Closing"]),
        ("Morfologi & segmentasi", ["Gradien morfologi", "ROI sektor USG", "Mask region gelap",
                                    "Hasil segmentasi"]),
    ]
    ncol = 4
    fig, axes = plt.subplots(len(grup), ncol, figsize=(10.6, 2.75 * len(grup) + 0.9))
    nomor = 0
    for r, (nama_grup, tahap) in enumerate(grup):
        for c in range(ncol):
            ax = axes[r, c]
            nama = tahap[c]
            nomor += 1
            tampil(ax, h[nama], judul=f"{nomor:02d}  {nama}")
        axes[r, 0].annotate(nama_grup.upper(), xy=(-0.05, 0.5), xycoords="axes fraction",
                            rotation=90, ha="center", va="center", fontsize=8,
                            color=TEXT_MUTED, fontweight="bold")
    fig.subplots_adjust(left=0.045, right=0.995, top=1 - 1.15 / fig.get_figheight(),
                        bottom=0.01, wspace=0.05, hspace=0.2)
    judul_figure(fig, f"Pipeline Pengolahan Citra — {CLASSES[kelas]}",
                 "Satu citra perwakilan diproses dengan seluruh metode; urutan nomor menunjukkan tahap")
    simpan_figure(fig, path, tampilkan)


def fig_histogram(hasil, path, tampilkan):
    tahap = [("Grayscale", "#8c8c8c"), ("Histogram equalization", "#6a4ce2"), ("CLAHE", "#00a888")]
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.8),
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.22, 2.2]})
    bins = 64                                      # lebar bin 4 level intensitas
    pusat = np.arange(bins) * (256 / bins) + 256 / bins / 2
    for r, kelas in enumerate(CLASSES):
        roi = hasil[kelas]["ROI sektor USG"]
        for c, (nama, warna) in enumerate(tahap):
            tampil(axes[r, c], hasil[kelas][nama], judul=nama if r == 0 else None)
        label_baris(axes[r, 0], kelas)
        axes[r, 3].axis("off")
        ax = axes[r, 4]
        for nama, warna in tahap:
            hist = cv2.calcHist([hasil[kelas][nama]], [0], roi, [bins], [0, 256]).ravel()
            hist = hist / hist.sum() * 100
            ax.plot(pusat, hist, color=warna, lw=2, label=nama)
        ax.set_xlim(0, 255)
        ax.set_ylim(0, None)
        ax.set_ylabel("Piksel dalam ROI (%)")
        ax.grid(color=GRID)
        if r == 0:
            ax.set_title("Histogram intensitas", loc="left")
            ax.legend(frameon=False, fontsize=8.5)
        else:
            ax.set_xlabel("Intensitas (0–255)")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.82, bottom=0.09, wspace=0.08, hspace=0.12)
    judul_figure(fig, "Histogram Sebelum & Sesudah Peningkatan Kontras",
                 "Histogram dihitung di dalam ROI (64 bin). HE meratakan sebaran secara global, CLAHE secara lokal per ubin 8×8")
    simpan_figure(fig, path, tampilkan)


def fig_statistik(rows, path, tampilkan):
    kelas_list = list(CLASSES)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))

    # (a) kontras sebelum vs sesudah CLAHE
    ax = axes[0]
    w = 0.36
    for i, kelas in enumerate(kelas_list):
        data = [r for r in rows if r["kelas"] == kelas]
        nilai = [np.mean([d["kontras_sebelum"] for d in data]),
                 np.mean([d["kontras_sesudah"] for d in data])]
        pos = np.arange(2) + (i - 0.5) * (w + 0.02)
        bars = ax.bar(pos, nilai, width=w, color=CLASS_COLOR[kelas], label=CLASSES[kelas],
                      edgecolor="white", linewidth=1.5, zorder=3)
        for b, v in zip(bars, nilai):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}", ha="center",
                    va="bottom", fontsize=8.5)
    ax.set_xticks([0, 1], ["Grayscale", "CLAHE"])
    ax.set_ylabel("Rata-rata simpangan baku intensitas")
    ax.set_title("(a) Kontras dalam ROI", loc="left")
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    # (b) & (c) boxplot jumlah dan luas region gelap
    for ax, key, judul, ylabel in [
        (axes[1], "jumlah_region_gelap", "(b) Jumlah region gelap per citra", "Jumlah region"),
        (axes[2], "luas_region_gelap_persen", "(c) Luas region gelap", "Persentase luas ROI (%)"),
    ]:
        data = [[r[key] for r in rows if r["kelas"] == k] for k in kelas_list]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                        medianprops=dict(color="white", lw=2),
                        whiskerprops=dict(color="#9a9a9a"), capprops=dict(color="#9a9a9a"))
        for patch, k in zip(bp["boxes"], kelas_list):
            patch.set(facecolor=CLASS_COLOR[k], edgecolor=CLASS_COLOR[k])
        for i, d in enumerate(data, start=1):
            ax.text(i + 0.3, np.median(d), f"median {np.median(d):.1f}", va="center",
                    fontsize=8, color=TEXT_MUTED)
        ax.set_xticks([1, 2], [CLASSES[k] for k in kelas_list])
        ax.set_xlim(0.5, 2.9)
        ax.set_ylabel(ylabel)
        ax.set_title(judul, loc="left")
        ax.grid(axis="y", color=GRID)

    fig.subplots_adjust(left=0.06, right=0.99, top=0.76, bottom=0.1, wspace=0.3)
    judul_figure(fig, f"Statistik Hasil Pengolahan {len(rows):,} Citra".replace(",", "."),
                 "Dihitung otomatis dari seluruh citra train + test; bersifat deskriptif, bukan klasifikasi")
    simpan_figure(fig, path, tampilkan)


# =============================================================================
# 7. PROGRAM UTAMA
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Pengolahan citra USG ovarium (dataset PCOS)")
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="folder 'data' berisi train/ dan test/")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="folder output")
    parser.add_argument("--simpan-semua", action="store_true",
                        help="simpan hasil olah (CLAHE+median, mask, overlay) untuk tiap citra")
    parser.add_argument("--tampilkan", action="store_true", help="tampilkan figure di layar")
    args = parser.parse_args()

    if args.tampilkan:
        try:
            plt.switch_backend("TkAgg")
        except Exception:
            print("Backend interaktif tidak tersedia; figure hanya disimpan ke file.")
            args.tampilkan = False
    atur_gaya_plot()
    args.out.mkdir(parents=True, exist_ok=True)

    garis = "=" * 66
    print(garis)
    print(" PENGOLAHAN CITRA USG OVARIUM — DATASET PCOS")
    print(garis)

    # --- 1. Baca dataset --------------------------------------------------------
    print(f"\n[1] Membaca dataset dari:\n    {args.data}")
    dataset, kosong = daftar_file_dataset(args.data)
    if not any(dataset.values()):
        raise SystemExit("    Tidak ada citra ditemukan. Periksa path --data "
                         "(harus berisi folder train/ dan test/).")
    print(f"\n    {'Kelas':<24}{'Train':>8}{'Test':>8}{'Total':>8}")
    print(f"    {'-' * 48}")
    for kelas, items in dataset.items():
        tr = sum(1 for s, _ in items if s == "train")
        te = sum(1 for s, _ in items if s == "test")
        print(f"    {CLASSES[kelas]:<24}{tr:>8}{te:>8}{len(items):>8}")
    print(f"    {'-' * 48}")
    print(f"    {'Total':<24}{'':>8}{'':>8}{sum(len(v) for v in dataset.values()):>8}")
    if kosong:
        print(f"\n    Catatan: {len(kosong)} file berukuran 0 byte dilewati (tidak berisi gambar).")

    # --- 2. Proses citra perwakilan ------------------------------------------------
    wakil = pilih_perwakilan(dataset)
    print("\n[2] Citra perwakilan:")
    hasil = {}
    for kelas, p in wakil.items():
        print(f"    {CLASSES[kelas]:<24}{p.name}")
        hasil[kelas], *_ = proses_citra(baca_citra(p))
    otsu_key = {k: [n for n in hasil[k] if n.startswith("Threshold Otsu")][0] for k in CLASSES}

    # --- 3. Visualisasi ------------------------------------------------------------
    print(f"\n[3] Menyimpan visualisasi ke: {args.out}")
    out = args.out
    fig_sampel_dataset(dataset, out / "01_sampel_dataset.png", args.tampilkan)
    fig_distribusi_kelas(dataset, out / "02_distribusi_kelas.png", args.tampilkan)

    # agar kolom Otsu sejajar walau nilai T berbeda tiap kelas, pakai nama seragam
    for k in CLASSES:
        hasil[k]["Threshold Otsu"] = hasil[k][otsu_key[k]]

    fig_perbandingan(hasil, ["Grayscale", "Histogram equalization", "CLAHE"],
                     "Peningkatan Kontras",
                     "Histogram equalization (global) dibandingkan CLAHE (adaptif, clip limit 2.0)",
                     out / "03_peningkatan_kontras.png", args.tampilkan)
    fig_histogram(hasil, out / "04_histogram.png", args.tampilkan)
    fig_perbandingan(hasil, ["Grayscale", "Gaussian blur", "Median filter", "Bilateral filter"],
                     "Filtering untuk Reduksi Noise Speckle",
                     "Kernel 7×7 untuk Gaussian dan median; bilateral d=9 menjaga tepi tetap tajam",
                     out / "05_filtering.png", args.tampilkan)
    fig_perbandingan(hasil, ["CLAHE + median", "Unsharp masking", "Laplacian sharpening"],
                     "Penajaman Citra",
                     "Masukan = CLAHE + median 5×5; unsharp masking amount 1.5, Laplacian kernel 3×3",
                     out / "06_penajaman.png", args.tampilkan)
    fig_perbandingan(hasil, ["CLAHE + median", "Threshold global (T=70)",
                             "Threshold Otsu", "Threshold adaptif"],
                     "Thresholding",
                     "Mode biner terbalik: area gelap (folikel/kista) menjadi putih. "
                     f"Ambang Otsu: PCOS T={otsu_key['infected'].split('=')[1][:-1]}, "
                     f"Normal T={otsu_key['notinfected'].split('=')[1][:-1]}",
                     out / "07_thresholding.png", args.tampilkan)
    fig_perbandingan(hasil, ["CLAHE + median", "Sobel", "Laplacian", "Canny"],
                     "Deteksi Tepi",
                     "Sobel (magnitudo gradien), Laplacian (turunan kedua), Canny (ambang 40–110)",
                     out / "08_deteksi_tepi.png", args.tampilkan)
    fig_perbandingan(hasil, ["Threshold Otsu", "Erosi", "Dilasi", "Opening", "Closing",
                             "Gradien morfologi"],
                     "Operasi Morfologi",
                     "Diterapkan pada citra biner Otsu dengan elemen struktur elips 5×5",
                     out / "09_morfologi.png", args.tampilkan)
    fig_perbandingan(hasil, ["Citra asli", "ROI sektor USG", "Mask region gelap", "Hasil segmentasi"],
                     "Segmentasi Region Gelap (Kandidat Folikel/Kista)",
                     "ROI + Otsu dua tahap + opening/closing + seleksi kontur (luas, kebulatan, kontras dinding)",
                     out / "10_segmentasi.png", args.tampilkan)
    for i, kelas in enumerate(CLASSES):
        fig_pipeline_kelas(hasil[kelas], kelas, out / f"{11 + i}_pipeline_{kelas}.png", args.tampilkan)

    # --- 4. Proses seluruh dataset --------------------------------------------------
    print(f"\n[4] Memproses seluruh citra{' dan menyimpan hasil per citra' if args.simpan_semua else ''} ...")
    rows = proses_dataset(dataset, out, args.simpan_semua)
    simpan_csv(rows, out / "statistik_per_citra.csv")
    fig_statistik(rows, out / "13_statistik_dataset.png", args.tampilkan)
    print("   - statistik_per_citra.csv")

    ringkas, kolom = ringkasan_statistik(rows)
    nama_kolom = {
        "kontras_sebelum": "Kontras grayscale",
        "kontras_sesudah": "Kontras CLAHE",
        "entropi_sebelum": "Entropi grayscale",
        "entropi_sesudah": "Entropi CLAHE",
        "kepadatan_tepi_persen": "Kepadatan tepi (%)",
        "jumlah_region_gelap": "Jumlah region gelap",
        "luas_region_gelap_persen": "Luas region gelap (%)",
    }
    print(f"\n[5] Ringkasan statistik (rata-rata ± simpangan baku)")
    k1, k2 = list(CLASSES)
    print(f"\n    {'Metrik':<24}{CLASSES[k1]:>20}{CLASSES[k2]:>22}")
    print(f"    {'-' * 66}")
    for k in kolom:
        a, b = ringkas[k1][k], ringkas[k2][k]
        print(f"    {nama_kolom[k]:<24}{a[0]:>12.2f} ± {a[1]:<5.2f}{b[0]:>14.2f} ± {b[1]:<5.2f}")
    print(f"\n{garis}\n Selesai. Semua hasil tersimpan di:\n {out}\n{garis}")

    if args.tampilkan:
        plt.show()


if __name__ == "__main__":
    main()

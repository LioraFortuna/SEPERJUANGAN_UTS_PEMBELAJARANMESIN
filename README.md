# Klasifikasi SMS Spam Berbahasa Indonesia (TF-IDF + Classical Machine Learning)

Proyek akhir mata kuliah **IF2116 Pembelajaran Mesin**, Program Studi S-1 Teknik Informatika, Universitas Mikroskil, Semester Ganjil TA 2026/2027.

| | |
|---|---|
| Kelompok | Seperjuangan |
| Anggota | 231110006 – Elvis Florence · 231111763 – Liora Fortuna Tania · 231112281 – Sarah Cicilia |

## Masalah

SMS berbahasa Indonesia banyak dipakai untuk penipuan dan promosi yang tidak diminta. Proyek ini membangun model **klasifikasi teks biner**:

- **Masukan:** isi SMS
- **Keluaran:** `spam` (label asli penipuan + promo) atau `bukan spam` (label asli normal)
- **Pendekatan:** TF-IDF + model Classical Machine Learning (tanpa deep learning)
- **Metrik utama:** F1-score kelas spam

## Dataset

`dataset_sms_spam_v1` dari repositori [ksnugroho/klasifikasi-spam-sms](https://github.com/ksnugroho/klasifikasi-spam-sms). Berkas data **tidak** disalin ke repo ini; notebook mengunduhnya langsung dari:

```
https://raw.githubusercontent.com/ksnugroho/klasifikasi-spam-sms/master/data/dataset_sms_spam_v1.csv
```

| Tahap | Jumlah SMS |
|---|---|
| Data asli | 1.143 (normal 569, penipuan 335, promo 239) |
| Setelah hapus duplikat dan pembersihan | 1.136 (bukan spam 567, spam 569) |
| Data latih / data uji (stratified 80:20, `random_state = 42`) | 908 / 228 |

## Isi repositori

| Berkas | Tahap | Status | Isi |
|---|---|---|---|
| `kode_uts_milestone1.ipynb` | UTS (Milestone 1), versi awal | Versi lama, hanya arsip | Notebook yang dikumpulkan saat UTS. Penentu seri kandidat masih memakai waktu latih tercepat. |
| `revisi_kode_milstone1.ipynb` | UTS (Milestone 1), revisi | **Berlaku untuk UTS** | EDA, preprocessing, TF-IDF, eksperimen awal fitur, 4 model dengan Stratified 5-Fold, kandidat sementara. Penentu seri sudah diperbaiki (model tunggal didahulukan, lalu F1 tertinggi). |
| `kode_uas.ipynb` | UAS (Milestone akhir) | **Berlaku untuk UAS** | Lanjutan notebook UTS: tuning, 2 model tambahan, uji kestabilan, Experiment A–D, konfigurasi final, evaluasi data uji, analisis kesalahan. |

## Ringkasan hasil

**UTS (Milestone 1)**: 4 model dengan parameter bawaan, Stratified 5-Fold pada 908 data latih.

| Model | F1 spam ± std |
|---|---|
| Tebakan kelas terbanyak (batas bawah) | 0,6676 ± 0,0013 |
| Logistic Regression (baseline) | 0,9529 ± 0,0212 |
| Multinomial NB | 0,9464 ± 0,0070 |
| **Linear SVM (kandidat sementara)** | **0,9652 ± 0,0169** |
| Random Forest | 0,9646 ± 0,0133 |

**UAS**: 6 model hasil tuning GridSearchCV, Experiment A–D (fitur asli, fitur tambahan, seleksi chi-square 1.000 kata, gabungan), Repeated Stratified 5-Fold × 3.

- Konfigurasi final: **SGD Classifier (log_loss, alpha = 0,00001) + 1.000 kata terpilih chi-square**, threshold 0,2984.
- F1 validasi 0,9662 ± 0,0169. Hasil ini setara dengan Linear SVM fitur asli (0,9658), tetapi memakai fitur 71% lebih sedikit.
- Data uji (228 SMS, dipakai satu kali): accuracy 0,9825, precision 0,9911, recall 0,9737, **F1 0,9823** (TN 113, FP 1, FN 3, TP 111).
- Dua fitur tambahan (proporsi huruf kapital dan panjang pesan) tidak meningkatkan F1, sehingga tidak dipakai.

## Cara menjalankan ulang

1. Buka notebook di Google Colab (File → Open notebook → GitHub, lalu tempel URL repo ini) atau di Jupyter.
2. Pilih **Runtime → Run all**. Dataset diunduh otomatis lewat variabel `URL`; perlu koneksi internet.
3. `revisi_kode_milstone1.ipynb` memasang `PySastrawi` otomatis (bagian 5.1). Pustaka lain sudah tersedia di Colab: numpy, pandas, scikit-learn, matplotlib.
4. Semua proses acak memakai `random_state = 42`, sehingga skor dapat diulang. Waktu latih bisa berbeda antarkomputer, tetapi hanya dicetak sebagai informasi dan tidak dipakai untuk mengambil keputusan.
5. `kode_uas.ipynb` menyimpan tabel hasil ke folder `hasil/` (misalnya `tabel_eksperimen_ABCD.csv`, `metrik_data_uji.csv`, `konfigurasi_eksperimen.json`). Bagian 10.5 sengaja dilewati (`EVALUASI_DATA_UJI = False`); evaluasi data uji untuk konfigurasi final ada di bagian 14.6.

Lingkungan yang dipakai untuk angka di laporan UAS: Python 3.12.3, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3.

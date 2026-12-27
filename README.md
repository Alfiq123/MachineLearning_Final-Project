# Proyek UAS Machine Learning – Kelompok A9

Aplikasi web sederhana berbasis **Streamlit** yang mengintegrasikan hasil pemodelan **Clustering (DBSCAN)** dan **Classification (AdaBoost)**.

- **Program Studi:** Teknik Informatika
- **Kelas / Kelompok:** 3A / A9
- **Dosen Pengampu:** Danar Putra Pamungkas, M.Kom
- **Clustering:** DBSCAN pada *Wholesale Customers Dataset*
- **Classification:** AdaBoost pada *Banknote Authentication Dataset*

## Struktur File

```text
├── app.py                        # Kode utama aplikasi Streamlit
├── requirements.txt              # Daftar pustaka Python
├── README.md                     # Petunjuk instalasi & penggunaan
├── Wholesale customers data.csv  # Dataset clustering
├── adaboost_model.joblib         # Model AdaBoost hasil training
└── adaboost_eval.json            # Ringkasan evaluasi model AdaBoost
```

## Prasyarat

- Python 3.9 atau lebih baru
- Koneksi internet (saat instalasi pustaka)

## Cara Menjalankan di Komputer Lokal

1. Buka terminal / Command Prompt di dalam folder proyek.
2. (Opsional tapi disarankan) Buat dan aktifkan virtual environment:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```
3. Install semua pustaka yang diperlukan:
   ```bash
   pip install -r requirements.txt
   ```
4. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```
5. Browser akan otomatis terbuka di `http://localhost:8501`.

## Fitur Aplikasi

1. **Beranda:** ringkasan proyek, identitas kelompok, dan status ketersediaan dataset/model.
2. **Clustering (DBSCAN):**
   - Memproses data secara **batch** (dataset bawaan atau unggahan CSV dengan 6 fitur pengeluaran produk).
   - Pengaturan interaktif `eps` (default `1.10`), `min_samples` (default `10`), dan opsi transformasi `log1p`.
   - Menampilkan label cluster, data *noise* (`-1`), *Silhouette Score* (data non-noise), visualisasi PCA 2D, grafik jumlah anggota, grafik *k-distance*, ringkasan rata-rata/median, *cross-tab* `Channel` & `Region` untuk interpretasi, serta tombol unduh CSV.
   - *Catatan:* DBSCAN tidak mengklaim dapat memprediksi satu data baru secara langsung; setiap perubahan parameter/data melakukan clustering ulang secara batch.
3. **Classification (AdaBoost):**
   - Prediksi satu data menggunakan input `variance`, `skewness`, `curtosis`, `entropy` beserta tombol contoh cepat dan probabilitas prediksi.
   - Prediksi *batch* melalui upload file CSV/TXT dan tombol unduh hasil.
   - Ringkasan evaluasi model (*Accuracy*, *Precision*, *Recall*, *F1-Score*, *Confusion Matrix*, *Feature Importance*, dan analisis kesalahan).

## Tautan

- **URL Aplikasi:** [Isi setelah deploy]
- **URL GitHub:** [Isi URL repositori GitHub kelompok]

---

### Langkah 3: Cara Menjalankan & Melihat Hasilnya

#### Opsi A — Jalankan di Laptopmu Sendiri
1. Pastikan **Python** sudah terinstall (cek di Terminal/CMD dengan mengetik `python --version`). Kalau belum punya, download dulu dari [python.org/downloads](https://python.org) — saat install **wajib centang `"Add python.exe to PATH"`**!
2. Buka folder `proyek-uas-ml-a9` di **VS Code** (atau buka CMD/PowerShell lalu masuk ke folder tersebut).
3. Jalankan 2 perintah ini satu per satu:
   ```bash
   pip install -r requirements.txt
   ```
   *(tunggu sampai selesai download pustakanya)*, lalu:
   ```bash
   streamlit run app.py
   ```
4. Browser akan terbuka otomatis dan menampilkan aplikasimu!

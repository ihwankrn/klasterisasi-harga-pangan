# 🌾 Dashboard Klasterisasi Harga Bahan Pangan Indonesia

Aplikasi web interaktif berbasis **Streamlit** untuk menganalisis dan mengelompokkan pola harga bahan pangan di **34 provinsi Indonesia** (10 komoditas utama, periode **2017–2026**) menggunakan pendekatan **CRISP-DM**, algoritma **K-Means**, dan visualisasi **PCA 2D**.

> 🌐 **Live Demo:** [klasterisasi-harga-pangan.streamlit.app](https://klasterisasi-harga-pangan.streamlit.app/)

## ✨ Fitur Utama

1. **📊 Dashboard EDA Interaktif** — Eksplorasi tren harga komoditas per provinsi dan rentang tahun, ringkasan metrik rata-rata/tertinggi/terendah, perbandingan antarwilayah (*region*), serta Top 5 provinsi termahal dan termurah.
2. **🧩 Hasil Klaster K-Means** — Profil 3 klaster harga pangan nasional, visualisasi *scatter plot* PCA 2D, tabel anggota provinsi per klaster, dan grafik perbandingan rata-rata harga 10 komoditas tiap klaster.
3. **📅 Evolusi Klaster Tahunan** — Matriks temporal (heatmap) dan grafik batang bertumpuk untuk melihat pergeseran klaster tiap provinsi dari tahun ke tahun (2017–2026).
4. **🔮 Simulasi Prediksi Spasial** — Input estimasi harga 10 komoditas dan volatilitas (CV) dilengkapi tombol preset cepat (Rata-rata Nasional, Jawa Timur, DKI Jakarta, Papua) untuk memprediksi klaster beserta 3 provinsi paling mirip.

## 📁 Struktur Project

```text
.
├── .streamlit/
│   └── config.toml                     # Konfigurasi tema & server Streamlit
├── assets/
│   └── style.css                       # Styling CSS kustom dashboard
├── data/
│   ├── data_harga_pangan_clean.csv     # Data historis harga pangan bersih (33.880 baris)
│   ├── hasil_klaster_provinsi.csv      # Hasil klasterisasi spasial 34 provinsi + PCA
│   └── hasil_klaster_prov_tahun.csv    # Hasil klasterisasi panel provinsi-tahun (2017–2026)
├── models/
│   ├── kmeans_model.pkl                # Model K-Means terlatih (scikit-learn 1.6.1)
│   └── scaler.pkl                      # StandardScaler terlatih (scikit-learn 1.6.1)
├── src/
│   ├── __init__.py
│   ├── config.py                       # Konstanta path, profil klaster, & helper format
│   ├── data_loader.py                  # Loader dataset/model (cached) & metadata klaster
│   ├── components.py                   # Sidebar, hero banner, & KPI card
│   └── tabs/
│       ├── __init__.py
│       ├── eda.py                      # Tab 1: Dashboard EDA Interaktif
│       ├── clustering.py               # Tab 2: Hasil Klaster K-Means
│       ├── evolution.py                # Tab 3: Evolusi Klaster Tahunan
│       └── prediction.py               # Tab 4: Simulasi Prediksi Spasial
├── .gitignore
├── app.py                              # Entry point utama Streamlit
├── README.md
└── requirements.txt                    # Daftar dependensi Python
```

## 🚀 Menjalankan Secara Lokal

1. Pastikan Python **3.11** atau **3.12** sudah terpasang.
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```

## ☁️ Deploy ke Streamlit Community Cloud

1. Push seluruh isi project ini ke repository GitHub (branch `main`).
2. Buka [share.streamlit.io](https://share.streamlit.io) dan login menggunakan akun GitHub.
3. Klik **Create app** → **Deploy a public app from GitHub**.
4. Atur konfigurasi:
   - **Repository:** `ihwankrn/klasterisasi-harga-pangan`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings → Python version:** `3.11` atau `3.12`
5. Klik **Deploy!** dan tunggu proses build selesai.

## 📝 Catatan Teknis

- Model `.pkl` (`scaler.pkl` dan `kmeans_model.pkl`) dilatih dengan `scikit-learn==1.6.1` dan NumPy 2.x sehingga versi pada `requirements.txt` di-pin agar proses pemuatan model tetap stabil di server cloud.
- File `models/scaler.pkl` ter-fit pada panel tahunan (340 baris), sedangkan `models/kmeans_model.pkl` dilatih pada data spasial provinsi (34 baris). Secara otomatis `src/data_loader.py` menyinkronkan `StandardScaler` pada data 34 provinsi agar hasil prediksi Tab 4 konsisten **34/34 provinsi** dengan label di `data/hasil_klaster_provinsi.csv`.

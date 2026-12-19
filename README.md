# Koffie Kawan — Data Science & Stock Prediction Analytics

Modul analisis data dan prediksi kebutuhan stok bahan baku untuk sistem manajemen operasional **Koffie Kawan** (Tim Capstone A26-CS020).

## Isi Repository

- `CAPSTONE_Koffie_Kawan_DS.ipynb` — Notebook Data Science lengkap (Data Understanding, Cleaning, EDA, Uji Statistik, Cross-Check, serta Evaluasi & Pemilihan Model Prediksi Stok).
- `DATA_DUMMY_CAPSTONE_FIX.xlsx` — Dataset final UMKM Koffie Kawan (26 menu, 21 bahan baku, 112 resep, 1.000 transaksi, dan rekap pemakaian).
- `stock_predictor.py` — Modul runtime Python yang membandingkan 4 model (*Baseline rata-rata latih*, *Rata-rata 7 hari terakhir*, *Regresi Linear*, dan *Random Forest*) menggunakan metrik **WAPE mingguan** pada 28 hari uji terakhir, lalu memprediksi kebutuhan stok 30 hari ke depan (+10% faktor aman).

## Integrasi Sistem

Modul ini dipanggil oleh **AI Service (FastAPI)** melalui task `stock_prediction` pada `POST /internal/v1/inference`, yang kemudian diekspos oleh **Core Backend (Go + Gin)** di `GET /api/v1/analytics/stock-prediction` untuk ditampilkan pada Dashboard Pemilik.

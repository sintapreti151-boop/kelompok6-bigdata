# 🚖 Prediksi Tarif Uber New York

Aplikasi web untuk memperkirakan tarif perjalanan (`fare_amount`, USD) di New York City.
Proyek UAS Big Data - Kelompok 6, UIN Imam Bonjol Padang.

- **Data:** Uber Fares Dataset (Kaggle), 200.000 perjalanan 2009 - pertengahan 2015
- **Model:** HistGradientBoostingRegressor, 29 fitur
- **Hasil uji:** MAE 1,44 USD, RMSE 3,20 USD, R² 0,887

## Menjalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur
| File | Fungsi |
|---|---|
| `app.py` | Antarmuka Streamlit |
| `fitur.py` | Rekayasa fitur (sama dengan notebook) |
| `latih.py` | Melatih ulang model: `python latih.py uber.csv` |
| `model_tarif_uber.joblib` | Model terlatih (scikit-learn 1.9.1) |

## Catatan
Model dilatih dengan data sampai 2015, sehingga tidak mencerminkan tarif saat ini.

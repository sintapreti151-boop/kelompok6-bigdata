"""Aplikasi prediksi tarif Uber (New York) - UAS Big Data Kelompok 6."""
import datetime as dt

import joblib
import pandas as pd
import streamlit as st

from fitur import FITUR, buat_fitur, haversine_km

st.set_page_config(page_title="Prediksi Tarif Uber NYC", page_icon="🚖", layout="centered")

TEMPAT = {
    "Times Square": (40.7580, -73.9855),
    "Central Park": (40.7812, -73.9665),
    "Empire State Building": (40.7484, -73.9857),
    "Bandara JFK": (40.6446, -73.7822),
    "Bandara LaGuardia (LGA)": (40.7769, -73.8740),
    "Bandara Newark (EWR)": (40.6895, -74.1745),
    "Wall Street": (40.7060, -74.0088),
    "Brooklyn Bridge": (40.7061, -73.9969),
    "Columbia University": (40.8075, -73.9626),
    "Grand Central Terminal": (40.7527, -73.9772),
    "Koordinat manual...": None,
}
BATAS_NYC = dict(lat=(39.5, 42.0), lon=(-75.0, -72.0))


@st.cache_resource
def muat_model():
    paket = joblib.load("model_tarif_uber.joblib")
    return paket["model"]


def pilih_lokasi(label, indeks_awal, kunci):
    pilihan = st.selectbox(label, list(TEMPAT), index=indeks_awal, key=f"{kunci}_pilih")
    if TEMPAT[pilihan] is None:
        c1, c2 = st.columns(2)
        lat = c1.number_input("Lintang", value=40.7580, format="%.6f", key=f"{kunci}_lat")
        lon = c2.number_input("Bujur", value=-73.9855, format="%.6f", key=f"{kunci}_lon")
        return lat, lon
    return TEMPAT[pilihan]


def dalam_nyc(lat, lon):
    return BATAS_NYC["lat"][0] <= lat <= BATAS_NYC["lat"][1] and BATAS_NYC["lon"][0] <= lon <= BATAS_NYC["lon"][1]


st.title("🚖 Prediksi Tarif Uber New York")
st.caption(
    "Model HistGradientBoosting dilatih dari Uber Fares Dataset (2009 - pertengahan 2015). "
    "Galat rata-rata pada data uji sekitar 1,44 USD."
)

model = muat_model()

with st.form("form_tarif"):
    jemput = pilih_lokasi("📍 Titik jemput", 0, "jemput")
    tujuan = pilih_lokasi("🏁 Titik tujuan", 1, "tujuan")

    c1, c2, c3 = st.columns(3)
    tanggal = c1.date_input("Tanggal", value=dt.date(2014, 3, 18), min_value=dt.date(2009, 1, 1),
                            max_value=dt.date(2026, 12, 31))
    jam = c2.time_input("Jam (waktu lokal NYC)", value=dt.time(14, 0), step=900)
    penumpang = c3.number_input("Penumpang", min_value=1, max_value=6, value=1, step=1)

    hitung = st.form_submit_button("Hitung estimasi tarif", type="primary", use_container_width=True)

if hitung:
    if not (dalam_nyc(*jemput) and dalam_nyc(*tujuan)):
        st.error("Koordinat di luar area New York. Model hanya valid untuk wilayah NYC.")
    else:
        waktu = pd.Timestamp(dt.datetime.combine(tanggal, jam))
        baris = pd.DataFrame([{
            "pickup_datetime": waktu,
            "pickup_latitude": jemput[0], "pickup_longitude": jemput[1],
            "dropoff_latitude": tujuan[0], "dropoff_longitude": tujuan[1],
            "passenger_count": int(penumpang),
        }])
        jarak = float(haversine_km(jemput[0], jemput[1], tujuan[0], tujuan[1]))
        if jarak < 0.05:
            st.error("Titik jemput dan tujuan terlalu dekat (kurang dari 50 m).")
        else:
            tarif = float(model.predict(buat_fitur(baris)[FITUR])[0])
            m1, m2 = st.columns(2)
            m1.metric("Estimasi tarif", f"${tarif:,.2f}")
            m2.metric("Jarak garis lurus", f"{jarak:,.2f} km")
            st.caption(f"Kisaran wajar sekitar ±1,5 USD (rata-rata kesalahan model: 1,44 USD).")

            if waktu > pd.Timestamp("2015-07-01"):
                st.warning(
                    "Data latih hanya sampai pertengahan 2015. Untuk tanggal setelahnya, "
                    "hasil berupa ekstrapolasi tarif 2015 dan tidak mencerminkan tarif Uber saat ini."
                )
            st.map(pd.DataFrame({"lat": [jemput[0], tujuan[0]], "lon": [jemput[1], tujuan[1]]}), zoom=10)

with st.expander("Tentang model"):
    st.markdown(
        """
- **Fitur:** jarak (haversine & Manhattan), arah, jarak ke JFK/LGA/EWR/Midtown, jam, hari, bulan, tahun,
  kenaikan tarif taksi 4 Sep 2012, akhir pekan, malam, dan jam sibuk.
- **Evaluasi (data uji 38.439 perjalanan):** MAE 1,44 USD, RMSE 3,20 USD, R² 0,887.
- **Batasan:** tarif aktual juga dipengaruhi lalu lintas dan tol yang tidak ada di data.
        """
    )
    st.caption("UAS Big Data - Kelompok 6 - UIN Imam Bonjol Padang")

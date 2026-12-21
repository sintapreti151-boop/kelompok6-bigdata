import numpy as np
import pandas as pd

TITIK = {'jfk': (40.6413, -73.7781), 'lga': (40.7769, -73.8740),
         'ewr': (40.6895, -74.1745), 'midtown': (40.7580, -73.9855)}


def haversine_km(lat1, lon1, lat2, lon2):
    """Jarak garis lurus di permukaan bumi (km)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def buat_fitur(d):
    d = d.copy()
    d['distance_km'] = haversine_km(d.pickup_latitude, d.pickup_longitude, d.dropoff_latitude, d.dropoff_longitude)
    dx = (d.dropoff_longitude - d.pickup_longitude) * 111.32 * np.cos(np.radians(40.75))
    dy = (d.dropoff_latitude - d.pickup_latitude) * 111.32
    sudut = np.radians(29)
    d['delta_timur_km'], d['delta_utara_km'] = dx, dy
    d['manhattan_km'] = np.abs(dx * np.cos(sudut) - dy * np.sin(sudut)) + np.abs(dx * np.sin(sudut) + dy * np.cos(sudut))
    d['arah_derajat'] = np.degrees(np.arctan2(dx, dy))
    for nama, (lat, lon) in TITIK.items():
        d[f'jemput_ke_{nama}_km'] = haversine_km(d.pickup_latitude, d.pickup_longitude, lat, lon)
        d[f'tujuan_ke_{nama}_km'] = haversine_km(d.dropoff_latitude, d.dropoff_longitude, lat, lon)
    w = d.pickup_datetime
    d['jam'], d['hari'], d['bulan'], d['tahun'] = w.dt.hour, w.dt.dayofweek, w.dt.month, w.dt.year
    d['hari_sejak_2009'] = (w - pd.Timestamp('2009-01-01')).dt.total_seconds() / 86400
    d['setelah_kenaikan_tarif'] = (w >= pd.Timestamp('2012-09-04')).astype(int)
    d['akhir_pekan'] = (d.hari >= 5).astype(int)
    d['malam'] = ((d.jam >= 20) | (d.jam < 6)).astype(int)
    d['jam_sibuk'] = ((d.hari < 5) & d.jam.between(16, 19)).astype(int)
    return d


DASAR = ['distance_km', 'pickup_longitude', 'pickup_latitude', 'dropoff_longitude', 'dropoff_latitude',
         'passenger_count', 'jam', 'hari', 'bulan', 'tahun']
GEOMETRI = ['manhattan_km', 'delta_timur_km', 'delta_utara_km', 'arah_derajat']
BANDARA = [f'{a}_ke_{n}_km' for n in TITIK for a in ('jemput', 'tujuan')]
WAKTU = ['hari_sejak_2009', 'setelah_kenaikan_tarif', 'akhir_pekan', 'malam', 'jam_sibuk']
FITUR = DASAR + GEOMETRI + BANDARA + WAKTU


def prediksi_tarif(model, waktu, jemput, tujuan, penumpang=1):
    """waktu: 'YYYY-MM-DD HH:MM'; jemput/tujuan: (lintang, bujur)."""
    d = pd.DataFrame([{'pickup_datetime': pd.Timestamp(waktu), 'pickup_latitude': jemput[0],
                       'pickup_longitude': jemput[1], 'dropoff_latitude': tujuan[0],
                       'dropoff_longitude': tujuan[1], 'passenger_count': penumpang}])
    return float(model.predict(buat_fitur(d)[FITUR])[0])

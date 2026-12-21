"""Latih ulang model final persis seperti notebook, simpan ke model_tarif_uber.joblib"""
import sys, joblib, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from fitur import *

SEED = 42
raw = pd.read_csv(sys.argv[1])
df = raw.drop(columns=['Unnamed: 0', 'key'], errors='ignore').copy()
df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'].astype(str).str.replace(' UTC', '', regex=False), errors='coerce')
df['distance_km'] = haversine_km(df.pickup_latitude, df.pickup_longitude, df.dropoff_latitude, df.dropoff_longitude)
aturan = [
    lambda d: d[['pickup_datetime', 'dropoff_longitude', 'dropoff_latitude']].notna().all(axis=1),
    lambda d: d.fare_amount.between(2.5, 200),
    lambda d: d.passenger_count.between(1, 6),
    lambda d: d.pickup_longitude.between(-75, -72) & d.dropoff_longitude.between(-75, -72)
              & d.pickup_latitude.between(39.5, 42) & d.dropoff_latitude.between(39.5, 42),
    lambda d: d.distance_km.between(0.05, 100),
]
for a in aturan:
    df = df[a(df)]
df = df.reset_index(drop=True)
print('baris bersih:', len(df), '(notebook: 192194)')
data = buat_fitur(df)
train, test = train_test_split(data, test_size=0.2, random_state=SEED)
model = HistGradientBoostingRegressor(early_stopping=False, random_state=SEED, loss='gamma', learning_rate=0.05,
        max_iter=600, max_leaf_nodes=127, min_samples_leaf=40, l2_regularization=1.0, max_features=0.8)
model.fit(train[FITUR], train['fare_amount'])
p = model.predict(test[FITUR]); y = test['fare_amount']
print(f'UJI  MAE {mean_absolute_error(y,p):.4f} RMSE {np.sqrt(mean_squared_error(y,p)):.4f} R2 {r2_score(y,p):.4f}  (notebook: 1.4383 / 3.1979 / 0.8867)')
joblib.dump({'model': model, 'fitur': FITUR}, 'model_tarif_uber.joblib', compress=3)
for n, a, b in [('TS->CP', (40.7580,-73.9855), (40.7812,-73.9665)), ('TS->JFK', (40.7580,-73.9855), (40.6446,-73.7822))]:
    print(n, round(prediksi_tarif(model, '2011-03-15 14:00', a, b), 2), round(prediksi_tarif(model, '2014-03-18 14:00', a, b), 2))

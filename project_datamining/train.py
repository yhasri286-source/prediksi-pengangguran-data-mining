"""
Project Data Mining - Kelompok Kelas #21
Judul  : Prediksi Tingkat Pengangguran Berdasarkan Data Sosial Ekonomi
Metode : Linear Regression, Random Forest Regressor
Anggota: Hasriani (IK2411040), Nadya Pratiwi Riswanto (IK2411049)

Cara pakai:
  python train.py --data data/dataset.csv --target TPT
Kolom target = Tingkat Pengangguran Terbuka (TPT, %). Kolom lain = fitur
sosial ekonomi (mis. IPM, kemiskinan, PDRB, UMP, rata-rata lama sekolah, dst).
Tanpa --data, script membuat data contoh (sintetis) HANYA untuk uji coba kode.
"""
import argparse
import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

OUT = "output"


def buat_data_contoh(n=400, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "IPM": rng.normal(72, 5, n),
        "Kemiskinan": rng.normal(10, 4, n).clip(1),
        "PDRB_per_kapita": rng.normal(45, 15, n).clip(10),
        "Rata_Lama_Sekolah": rng.normal(8.5, 1.5, n),
        "UMP": rng.normal(2.8, 0.6, n),
        "Kepadatan": rng.normal(500, 300, n).clip(20),
    })
    df["TPT"] = (9 - 0.05 * df["IPM"] + 0.15 * df["Kemiskinan"]
                 - 0.02 * df["PDRB_per_kapita"] + 0.002 * df["Kepadatan"]
                 + rng.normal(0, 0.5, n)).clip(0.5)
    df.loc[rng.choice(n, 15, replace=False), "IPM"] = np.nan  # data hilang
    return df


def eda(df, target):
    os.makedirs(OUT, exist_ok=True)
    df.describe().T.to_csv(f"{OUT}/statistik_deskriptif.csv")
    plt.figure(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Korelasi Antar Variabel")
    plt.tight_layout(); plt.savefig(f"{OUT}/korelasi.png", dpi=150); plt.close()
    plt.figure(figsize=(6, 4))
    sns.histplot(df[target], kde=True)
    plt.title(f"Distribusi {target}")
    plt.tight_layout(); plt.savefig(f"{OUT}/distribusi_target.png", dpi=150); plt.close()


def hapus_outlier_iqr(df, cols):
    mask = pd.Series(True, index=df.index)
    for c in cols:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        mask &= df[c].between(q1 - 1.5 * iqr, q3 + 1.5 * iqr) | df[c].isna()
    return df[mask]


def metrik(y, p):
    return {"MAE": mean_absolute_error(y, p),
            "RMSE": float(np.sqrt(mean_squared_error(y, p))),
            "R2": r2_score(y, p)}


def main(path, target):
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(path) if path else buat_data_contoh()
    df = df.drop_duplicates()
    df = df.dropna(subset=[target])
    df = df.select_dtypes(include=[np.number])
    fitur = [c for c in df.columns if c != target]
    n_awal = len(df)
    df = df.dropna(subset=fitur, how="all")   # buang baris tanpa satu pun fitur
    print(f"Data awal: {n_awal} baris | setelah buang baris tanpa fitur: {len(df)}")

    eda(df, target)
    n_sebelum = len(df)
    df = hapus_outlier_iqr(df, fitur + [target])  # preprocessing: outlier
    print(f"Outlier dibuang: {n_sebelum - len(df)} | data dipakai: {len(df)}")
    X, y = df[fitur], df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

    pre = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    lr = Pipeline(pre + [("model", LinearRegression())])
    rf = Pipeline(pre + [("model", RandomForestRegressor(random_state=42))])
    grid = GridSearchCV(
        rf,
        {"model__n_estimators": [100, 300],
         "model__max_depth": [None, 5, 10],
         "model__min_samples_leaf": [1, 3]},
        cv=5, scoring="r2", n_jobs=-1)

    lr.fit(X_tr, y_tr)
    grid.fit(X_tr, y_tr)
    rf_best = grid.best_estimator_

    kf = KFold(5, shuffle=True, random_state=42)
    hasil = {}
    for nama, m in [("Linear Regression", lr), ("Random Forest", rf_best)]:
        p = m.predict(X_te)
        r = metrik(y_te, p)
        r["CV_R2_mean"] = float(cross_val_score(m, X, y, cv=kf, scoring="r2").mean())
        hasil[nama] = r
    hasil["best_params_RF"] = grid.best_params_
    pd.DataFrame({k: v for k, v in hasil.items() if k != "best_params_RF"}).T \
        .to_csv(f"{OUT}/perbandingan_model.csv")
    json.dump(hasil, open(f"{OUT}/hasil_evaluasi.json", "w"), indent=2, default=str)
    print(json.dumps(hasil, indent=2, default=str))

    # Visualisasi evaluasi
    p_rf = rf_best.predict(X_te)
    plt.figure(figsize=(5, 5))
    plt.scatter(y_te, p_rf, alpha=.6)
    lim = [min(y_te.min(), p_rf.min()), max(y_te.max(), p_rf.max())]
    plt.plot(lim, lim, "r--"); plt.xlabel("Aktual"); plt.ylabel("Prediksi")
    plt.title("Aktual vs Prediksi (Random Forest)")
    plt.tight_layout(); plt.savefig(f"{OUT}/aktual_vs_prediksi.png", dpi=150); plt.close()

    imp = pd.Series(rf_best.named_steps["model"].feature_importances_, index=fitur).sort_values()
    imp.plot.barh(figsize=(6, 4), title="Feature Importance (Random Forest)")
    plt.tight_layout(); plt.savefig(f"{OUT}/feature_importance.png", dpi=150); plt.close()

    # Simpan model untuk aplikasi
    joblib.dump({"model": rf_best, "fitur": fitur, "target": target,
                 "ringkasan": df[fitur].describe().to_dict(), "hasil": hasil},
                f"{OUT}/model_rf.joblib")
    print("Selesai. Hasil tersimpan di folder 'output/'.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--target", default="TPT")
    a = ap.parse_args()
    main(a.data, a.target)

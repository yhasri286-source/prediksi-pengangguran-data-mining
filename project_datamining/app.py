import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Pengangguran", page_icon="📊")
st.title("📊 Prediksi Tingkat Pengangguran")
st.caption("Project Data Mining - Kelompok Kelas #21 | Random Forest Regressor")

try:
    paket = joblib.load("output/model_rf.joblib")
except FileNotFoundError:
    st.error("Model belum ada. Jalankan dulu: python train.py")
    st.stop()

model, fitur, target = paket["model"], paket["fitur"], paket["target"]
ring = paket["ringkasan"]

tab1, tab2 = st.tabs(["Prediksi", "Evaluasi Model"])

with tab1:
    st.write("Masukkan data sosial ekonomi:")
    nilai = {}
    for f in fitur:
        mn, mx, mean = ring[f]["min"], ring[f]["max"], ring[f]["mean"]
        nilai[f] = st.number_input(f, value=float(round(mean, 2)),
                                   min_value=float(mn) * 0.5 if mn > 0 else float(mn) * 1.5,
                                   max_value=float(mx) * 1.5 if mx > 0 else float(mx) * 0.5)
    if st.button("Prediksi"):
        hasil = model.predict(pd.DataFrame([nilai]))[0]
        st.success(f"Prediksi {target}: **{hasil:.2f} %**")

with tab2:
    st.dataframe(pd.read_csv("output/perbandingan_model.csv", index_col=0))
    for g, cap in [("aktual_vs_prediksi.png", "Aktual vs Prediksi"),
                   ("feature_importance.png", "Feature Importance"),
                   ("korelasi.png", "Korelasi")]:
        st.image(f"output/{g}", caption=cap)

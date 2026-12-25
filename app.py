from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Radar Game Laris", page_icon="🕹️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Unbounded:wght@700&display=swap');
h1,h2,h3{font-family:'Unbounded',sans-serif!important}
.stApp{background:linear-gradient(160deg,#10243a,#0d1826 55%)}
.hasil{padding:28px;border-radius:20px;color:#0d1826}
.hasil h2{color:#0d1826;margin:0;padding:0}
</style>""", unsafe_allow_html=True)

FILE = Path(__file__).with_name("model.joblib")
if not FILE.exists():
    st.error("model.joblib belum ada. Jalankan `python train.py` dulu.")
    st.stop()
B = st.cache_resource(joblib.load)(FILE)
data = B["data"]

def gaya(f):
    f.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)")
    return f

st.title("Klasifikasi Game Laris Berdasarkan Platform dan Genre")
st.caption(f"Laris berarti penjualan global di atas {B['ambang']:.2f} juta kopi.")
t1, t2, t3 = st.tabs(["Prediksi", "Performa model", "Jelajahi data"])

with t1:
    a, b = st.columns([1, 1.4], gap="large")
    platform = a.selectbox("Platform", sorted(data["Platform"].unique()))
    genre = a.selectbox("Genre", sorted(data["Genre"].unique()))
    x = pd.DataFrame([{"Platform": platform, "Genre": genre}])
    prob = B["model"].predict_proba(x)[0, 1]
    laris = B["model"].predict(x)[0] == 1
    warna, teks = ("#5eead4", "Berpeluang laris") if laris else ("#fca5a5", "Cenderung kurang laris")
    b.markdown(f'<div class="hasil" style="background:{warna}"><h2>{teks}</h2>'
               f'<p>Peluang laris menurut model: <b>{prob:.0%}</b></p></div>', unsafe_allow_html=True)
    b.progress(float(prob))
    mirip = data[(data["Platform"] == platform) & (data["Genre"] == genre)]
    b.metric("Gim serupa di data", len(mirip))
    if len(mirip) < 20:
        b.info("Data kombinasi ini sedikit, jadi hasilnya kurang dapat diandalkan.")

with t2:
    st.subheader(f"Model terpilih: {B['nama']}")
    st.dataframe(B["hasil"].round(3), hide_index=True)
    a, b = st.columns(2)
    a.plotly_chart(gaya(px.bar(B["hasil"], x="Model", y=["Accuracy", "F1", "ROC AUC"],
                               barmode="group", title="Perbandingan model")))
    label = ["Kurang laris", "Laris"]
    b.plotly_chart(gaya(px.imshow(B["cm"], x=label, y=label, text_auto=True,
                                  labels={"x": "Prediksi", "y": "Aktual"}, title="Confusion matrix")))

with t3:
    for kolom in ["Genre", "Platform"]:
        r = data.groupby(kolom)["Laris"].mean().sort_values().reset_index()
        st.plotly_chart(gaya(px.bar(r, x=kolom, y="Laris", title=f"Proporsi gim laris per {kolom}")))

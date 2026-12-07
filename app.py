import re
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.metrics import (confusion_matrix, ConfusionMatrixDisplay,
                             classification_report)

st.set_page_config(page_title="Sentimen Ulasan Thanksinsomnia", layout="wide")

slang = {
    "gak": "tidak", "ga": "tidak", "nggak": "tidak", "tdk": "tidak",
    "bgt": "banget", "yg": "yang", "udh": "sudah", "sdh": "sudah",
    "blm": "belum", "dgn": "dengan", "utk": "untuk", "jg": "juga",
    "krn": "karena", "tp": "tapi", "tpi": "tapi", "sy": "saya",
}
stopwords = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan",
    "saya", "juga", "atau", "pada", "ada", "aku", "sih", "nya",
}

def clean_text(t):
    t = str(t)
    t = re.sub(r"(^|\n)\s*[A-Za-z ]{3,30}:", " ", t)
    t = t.lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1", t)
    tokens = [slang.get(w, w) for w in t.split()]
    tokens = [w for w in tokens if w not in stopwords]
    return " ".join(tokens)

LABELS = ["Negatif", "Netral", "Positif"]

@st.cache_data
def load_data():
    raw = pd.read_csv("FP-DM-B-12-DATASET.csv")
    clean = pd.read_csv("data_bersih.csv")
    hasil = pd.read_csv("hasil_prediksi.csv")
    with open("metrik.json") as f:
        metrik = json.load(f)
    return raw, clean, hasil, metrik

@st.cache_resource
def load_model():
    return joblib.load("model_pipeline.pkl")

raw, clean, hasil, metrik = load_data()
model = load_model()

st.sidebar.title("Menu")
halaman = st.sidebar.radio(
    "Pilih halaman",
    ["Ringkasan", "EDA", "Hasil Model", "Coba Prediksi"]
)

# ======================= RINGKASAN =======================
if halaman == "Ringkasan":
    st.title("Klasifikasi Sentimen Ulasan Pelanggan Produk Thanksinsomnia")
    st.write(
        "Aplikasi ini menampilkan hasil eksplorasi data dan model klasifikasi "
        "Decision Tree untuk tiga kelas sentimen: Negatif, Netral, dan Positif. "
        "Label sentimen diturunkan dari rating (1-2 Negatif, 3 Netral, 4-5 Positif)."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ulasan terkumpul", len(raw))
    c2.metric("Ulasan final (berteks)", len(clean))
    c3.metric("Akurasi testing", f"{metrik['akurasi_test_tuning']*100:.2f}%")
    c4.metric("Macro F1 testing", f"{metrik['macro_f1_test_tuning']:.3f}")
    st.info("Sumber data: ulasan produk Thanksinsomnia di Shopee, diambil manual.")

# ============================ EDA ============================
elif halaman == "EDA":
    st.header("Exploratory Data Analysis")

    raw_eda = raw.copy()
    raw_eda["ada_teks"] = (raw_eda["review"].notna() &
                           (raw_eda["review"].astype(str).str.strip() != ""))

    st.subheader("1. Distribusi rating (data mentah)")
    st.bar_chart(raw_eda["rating"].value_counts().sort_index())
    st.caption("Distribusi ini hasil pengambilan per filter bintang, bukan distribusi alami.")

    st.subheader("2. Ulasan berteks dan tanpa teks per rating")
    st.dataframe(pd.crosstab(raw_eda["rating"], raw_eda["ada_teks"]))

    st.subheader("3. Distribusi sentimen (data final)")
    st.bar_chart(clean["sentimen"].value_counts())

    st.subheader("4. Rata-rata panjang ulasan per sentimen")
    tmp = clean.copy()
    tmp["panjang_kata"] = tmp["review_clean"].astype(str).str.split().str.len()
    st.bar_chart(tmp.groupby("sentimen")["panjang_kata"].mean())

    st.subheader("5. Contoh ulasan")
    pilih = st.selectbox("Pilih sentimen", LABELS)
    st.dataframe(clean[clean["sentimen"] == pilih][["review", "rating"]].head(10))

# ======================= HASIL MODEL =======================
elif halaman == "Hasil Model":
    st.header("Hasil Modeling dan Evaluasi")

    c1, c2, c3 = st.columns(3)
    c1.metric("CV macro F1 (model dasar)", f"{metrik['cv_macro_f1_dasar']:.3f}")
    c2.metric("CV macro F1 (tuning)", f"{metrik['cv_macro_f1_tuning']:.3f}")
    c3.metric("Akurasi testing (tuning)", f"{metrik['akurasi_test_tuning']*100:.2f}%")
    st.write("Parameter terbaik:", metrik["param_terbaik"])

    st.subheader("Confusion matrix (data testing)")
    cm = confusion_matrix(hasil["Actual"], hasil["Prediction"], labels=LABELS)
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, cmap="Blues")
    st.pyplot(fig)

    st.subheader("Precision, recall, F1 per kelas")
    st.text(classification_report(hasil["Actual"], hasil["Prediction"], digits=3))

    st.subheader("15 kata paling berpengaruh")
    tf = model.named_steps["tfidf"]
    dt = model.named_steps["dt"]
    imp = pd.Series(dt.feature_importances_, index=tf.get_feature_names_out())
    st.bar_chart(imp.sort_values(ascending=False).head(15))

    st.subheader("Ulasan yang salah ditebak")
    st.dataframe(hasil[hasil["Actual"] != hasil["Prediction"]])

# ====================== COBA PREDIKSI ======================
elif halaman == "Coba Prediksi":
    st.header("Coba prediksi sentimen")
    teks = st.text_area("Tulis ulasan di sini")
    if st.button("Prediksi"):
        if not teks.strip():
            st.warning("Isi ulasan terlebih dahulu.")
        else:
            bersih = clean_text(teks)
            if not bersih.strip():
                st.warning("Teks kosong setelah pembersihan.")
            else:
                st.write("Teks setelah dibersihkan:", bersih)
                st.success("Prediksi: " + model.predict([bersih])[0])
    st.caption("Model dilatih pada data kecil dengan label dari rating. "
               "Hasil bersifat indikatif.")
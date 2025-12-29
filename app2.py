import streamlit as st
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

# 1. Memuat Dataset Iris yang sudah tersedia di Scikit-learn
iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y = iris.target

# 2. Melatih Model Klasifikasi
model = RandomForestClassifier()
model.fit(X, y)

# 3. Membuat UI dengan Streamlit
st.title("🌸 Klasifikasi Jenis Bunga Iris")
st.write("Geser slider di bawah untuk memprediksi spesies bunga.")

# Sidebar untuk input parameter
st.sidebar.header("Parameter Input")
sepal_l = st.sidebar.slider("Panjang Sepal (cm)", 4.0, 8.0, 5.4)
sepal_w = st.sidebar.slider("Lebar Sepal (cm)", 2.0, 4.5, 3.4)
petal_l = st.sidebar.slider("Panjang Petal (cm)", 1.0, 7.0, 1.3)
petal_w = st.sidebar.slider("Lebar Petal (cm)", 0.1, 2.5, 0.2)

# Prediksi
user_input = [[sepal_l, sepal_w, petal_l, petal_w]]
prediction = model.predict(user_input)
prediction_proba = model.predict_proba(user_input)

# Menampilkan Hasil
st.subheader("Hasil Prediksi")
st.write(f"Bunga ini diprediksi sebagai jenis: **{iris.target_names[prediction][0].upper()}**")

st.subheader("Probabilitas (Keyakinan Model)")
proba_df = pd.DataFrame(prediction_proba, columns=iris.target_names)
st.bar_chart(proba_df)

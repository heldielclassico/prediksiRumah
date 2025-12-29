import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

# 1. Menyiapkan Data Dummy (Contoh)
# Dalam kasus nyata, Anda akan memuat file CSV di sini
data = {
    'luas_tanah': [60, 70, 80, 100, 120, 150, 200],
    'kamar_tidur': [2, 2, 3, 3, 3, 4, 5],
    'harga': [300, 350, 450, 550, 700, 850, 1200] # dalam juta
}
df = pd.DataFrame(data)

# 2. Melatih Model Sederhana
X = df[['luas_tanah', 'kamar_tidur']]
y = df['harga']

model = LinearRegression()
model.fit(X, y)

# 3. Membuat Antarmuka dengan Streamlit
st.title("🏠 Aplikasi Prediksi Harga Rumah")
st.write("Masukkan spesifikasi rumah untuk melihat estimasi harga.")

# Input Pengguna
luas = st.number_input("Luas Tanah (m2)", min_value=50, max_value=500, value=100)
kamar = st.slider("Jumlah Kamar Tidur", 1, 6, 3)

# Tombol Prediksi
if st.button("Hitung Estimasi Harga"):
    input_data = np.array([[luas, kamar]])
    prediksi = model.predict(input_data)
    
    st.success(f"Estimasi Harga Rumah Anda adalah: **Rp {prediksi[0]:.2f} Juta**")

# Menampilkan Data Referensi
if st.checkbox("Lihat Data Referensi"):
    st.table(df)

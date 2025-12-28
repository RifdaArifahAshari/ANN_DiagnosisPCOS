import streamlit as st
import numpy as np
import joblib
import mysql.connector
from tensorflow.keras.models import load_model

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="PCOS Detector AI", page_icon="🏥", layout="centered")

# --- FUNGSI KONEKSI DATABASE (LARAGON) ---
def simpan_ke_database(nama, v1, v2, v3, hasil, persen):
    try:
        # Konfigurasi Database (Default Laragon)
        mydb = mysql.connector.connect(
            host="localhost",
            user="root",      # User default Laragon
            password="",      # Password default biasanya kosong
            database="pcos_system" 
        )
        cursor = mydb.cursor()
        sql = "INSERT INTO riwayat_diagnosa (nama_pasien, beta_hcg_1, beta_hcg_2, amh, hasil_prediksi, persentase_kemungkinan) VALUES (%s, %s, %s, %s, %s, %s)"
        
        # PERBAIKAN: Memastikan semua data dikonversi ke tipe standar Python
        val = (nama, float(v1), float(v2), float(v3), hasil, float(persen))
        
        cursor.execute(sql, val)
        mydb.commit()
        cursor.close()
        mydb.close()
        return True
    except mysql.connector.Error as err:
        st.warning(f"Database error: {err}. (Data tidak disimpan)")
        return False

# --- LOAD MODEL & SCALER ---
try:
    model = load_model('model_pcos.h5')
    scaler = joblib.load('scaler_pcos.pkl')
except FileNotFoundError:
    st.error("File model tidak ditemukan! Pastikan 'model_pcos.h5' dan 'scaler_pcos.pkl' ada di folder ini.")
    st.stop()

# --- TAMPILAN UI ---
st.title("🔬 Sistem Cerdas Diagnosis PCOS")
st.markdown("""
Aplikasi ini menggunakan **Artificial Neural Network (ANN)** untuk mendeteksi risiko PCOS 
berdasarkan parameter hormonal pasien.
""")
st.divider()

# Layout Kolom Input
col1, col2 = st.columns(2)

with col1:
    nama_pasien = st.text_input("Nama Pasien", placeholder="Masukkan nama...")
    beta_1 = st.number_input("Nilai I beta-HCG (mIU/mL)", min_value=0.0, format="%.2f")

with col2:
    beta_2 = st.number_input("Nilai II beta-HCG (mIU/mL)", min_value=0.0, format="%.2f")
    amh = st.number_input("Nilai AMH (ng/mL)", min_value=0.0, format="%.2f")

st.caption("ℹ️ Masukkan data sesuai hasil laboratorium terbaru.")

# Tombol Prediksi
if st.button("🔍 Analisis Sekarang", type="primary"):
    if not nama_pasien:
        st.warning("Mohon isi nama pasien terlebih dahulu.")
    else:
        # 1. Preprocessing Input 
        data_input = np.array([[beta_1, beta_2, amh]])
        data_scaled = scaler.transform(data_input)
        
        # 2. Prediksi dengan Model ANN
        prediksi_raw = model.predict(data_scaled)
        
        # PERBAIKAN UTAMA DI SINI:
        # Kita ambil nilai float murni dari numpy array agar MySQL tidak error
        persen_keyakinan = float(prediksi_raw[0][0]) * 100
        
        # 3. Logika Hasil
        st.divider()
        st.subheader("Hasil Diagnosis AI")
        
        hasil_teks = ""
        
        if persen_keyakinan > 50:
            hasil_teks = "Positif PCOS"
            st.error(f"⚠️ **TERINDIKASI {hasil_teks}**")
            st.write(f"Sistem memprediksi risiko tinggi dengan keyakinan **{persen_keyakinan:.2f}%**.")
            st.markdown("Recomendasi: _Segera konsultasikan dengan dokter spesialis untuk pemeriksaan USG lanjut._")
        else:
            hasil_teks = "Normal (Negatif)"
            st.success(f"✅ **{hasil_teks}**")
            st.write(f"Sistem mendeteksi kondisi hormonal dalam batas wajar (Kemungkinan PCOS hanya {persen_keyakinan:.2f}%).")
            
        # 4. Simpan ke Database
        # Data yang dikirim sekarang sudah aman karena sudah di-convert ke float/string standar
        if simpan_ke_database(nama_pasien, beta_1, beta_2, amh, hasil_teks, persen_keyakinan):
            st.toast("Data riwayat berhasil disimpan ke Database!", icon="💾")
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import os

print("--- MEMULAI PROSES TRAINING AI ---")

# --- 1. LOAD & CLEAN DATA OTOMATIS ---
# Kita baca langsung file aslinya
try:
    print("[1/4] Membaca & Membersihkan Data mentah...")
    
    # Pastikan file ada
    if not os.path.exists("PCOS_data.csv"):
        raise FileNotFoundError("File PCOS_data.csv tidak ditemukan di folder ini.")
        
    data = pd.read_csv("PCOS_data.csv")

    # Bersihkan spasi di nama kolom
    data.columns = data.columns.str.strip()

    # Buang kolom ID yang tidak perlu
    cols_to_drop = ['Sl. No', 'Patient File No.']
    existing_cols_to_drop = [c for c in cols_to_drop if c in data.columns]
    data = data.drop(existing_cols_to_drop, axis=1)

    # Perbaiki kolom AMH (ubah huruf 'a' jadi angka/NaN)
    data['AMH(ng/mL)'] = pd.to_numeric(data['AMH(ng/mL)'], errors='coerce')

    # Hapus baris error
    data = data.dropna()
    print(f"      Data siap! Total baris bersih: {len(data)}")

except Exception as e:
    print(f"FATAL ERROR: {e}")
    print("Pastikan file 'PCOS_data.csv' ada di folder: C:\\laragon\\www\\ANN_PCOS")
    exit()

# --- 2. SPLIT & SCALE ---
print("[2/4] Menyiapkan data latih...")
X = data.drop('PCOS (Y/N)', axis=1)
y = data['PCOS (Y/N)']

# Bagi data: 80% Latih, 20% Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling (PENTING: Kita simpan rumusnya agar web app nanti bisa pakai)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# SIMPAN SCALER
joblib.dump(scaler, 'scaler_pcos.pkl') 

# --- 3. BUAT & LATIH MODEL ---
print("[3/4] Melatih Otak AI (Proses ini butuh waktu sebentar)...")
model = Sequential([
    Dense(16, input_dim=X_train_scaled.shape[1], activation='relu'),
    Dense(8, activation='relu'),
    Dense(1, activation='sigmoid')
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Latih sebanyak 50 kali putaran (epochs)
model.fit(X_train_scaled, y_train, epochs=50, batch_size=10, verbose=1)

# SIMPAN MODEL
model.save('model_pcos.h5')

print("\n[4/4] SELESAI!")
print("Sukses membuat file: 'scaler_pcos.pkl' dan 'model_pcos.h5'")
print("Sekarang kamu bisa jalankan perintah: streamlit run app.py")
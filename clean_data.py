import pandas as pd
import os

print("--- Memulai Pembersihan Data ---")

# 1. Load Data Asli
try:
    df = pd.read_csv("PCOS_data.csv")
    
    # 2. Bersihkan Spasi di Nama Kolom (Contoh: "  I   beta-HCG" jadi "I   beta-HCG")
    df.columns = df.columns.str.strip()
    
    # 3. Buang Kolom Sampah (ID Pasien tidak diperlukan untuk prediksi)
    # Kita hanya butuh: PCOS (Y/N), I beta-HCG, II beta-HCG, AMH
    kolom_dibuang = ['Sl. No', 'Patient File No.']
    df_bersih = df.drop(columns=[col for col in kolom_dibuang if col in df.columns])
    
    # 4. Perbaiki Kolom AMH (Baris 306 huruf 'a')
    # pd.to_numeric dengan errors='coerce' akan mengubah huruf 'a' menjadi NaN (kosong)
    df_bersih['AMH(ng/mL)'] = pd.to_numeric(df_bersih['AMH(ng/mL)'], errors='coerce')
    
    # 5. Hapus Baris yang Kosong/Rusak
    jumlah_awal = len(df_bersih)
    df_bersih = df_bersih.dropna()
    jumlah_akhir = len(df_bersih)
    
    # 6. Simpan ke CSV Baru
    nama_file_baru = "PCOS_data_cleaned.csv"
    df_bersih.to_csv(nama_file_baru, index=False)
    
    print(f"\n[SUKSES] Data berhasil dibersihkan!")
    print(f"Data awal : {jumlah_awal} baris")
    print(f"Data akhir: {jumlah_akhir} baris (1 baris error dihapus)")
    print(f"File tersimpan dengan nama: {nama_file_baru}")
    print(f"Lokasi: {os.getcwd()}")

except FileNotFoundError:
    print("[ERROR] File 'PCOS_data.csv' tidak ditemukan. Pastikan file ada di folder yang sama.")
except Exception as e:
    print(f"[ERROR] Terjadi kesalahan: {e}")
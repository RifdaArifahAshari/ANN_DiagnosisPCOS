from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
import mysql.connector
from tensorflow.keras.models import load_model

app = Flask(__name__)
CORS(app) 

# --- LOAD MODEL & SCALER ---
try:
    model = load_model('model_pcos.h5')
    scaler = joblib.load('scaler_pcos.pkl')
    print("✅ Model AI berhasil dimuat!")
except:
    print("❌ Error: Model tidak ditemukan. Jalankan train_model.py dulu.")

# --- KONEKSI DATABASE ---
def simpan_database(nama, v1, v2, v3, hasil, persen):
    try:
        mydb = mysql.connector.connect(
            host="localhost", user="root", password="", database="pcos_system"
        )
        cursor = mydb.cursor()
        sql = "INSERT INTO riwayat_diagnosa (nama_pasien, beta_hcg_1, beta_hcg_2, amh, hasil_prediksi, persentase_kemungkinan) VALUES (%s, %s, %s, %s, %s, %s)"
        val = (nama, float(v1), float(v2), float(v3), hasil, float(persen))
        cursor.execute(sql, val)
        mydb.commit()
        return True
    except Exception as e:
        print(f"DB Error: {e}")
        return False

# --- ENDPOINT UTAMA (API) ---
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    print(f"Menerima data: {data}") # Debug di terminal

    # Ambil data dari JSON kiriman HTML
    nama = data['nama']
    beta1 = float(data['beta1'])
    beta2 = float(data['beta2'])
    amh = float(data['amh'])

    # 1. Preprocessing (Scaling)
    input_data = np.array([[beta1, beta2, amh]])
    input_scaled = scaler.transform(input_data)

    # 2. Prediksi AI
    prediksi_raw = model.predict(input_scaled)
    persen = float(prediksi_raw[0][0]) * 100

    # 3. Kesimpulan
    if persen > 50:
        hasil = "Positif PCOS"
        pesan = "⚠️ Terindikasi risiko tinggi. Segera konsultasi ke dokter."
        status = "danger"
    else:
        hasil = "Normal (Negatif)"
        pesan = "✅ Kondisi hormonal dalam batas wajar."
        status = "success"

    # 4. Simpan ke DB
    simpan_database(nama, beta1, beta2, amh, hasil, persen)

    # 5. Kirim Balik ke HTML
    return jsonify({
        'hasil': hasil,
        'persen': f"{persen:.2f}%",
        'pesan': pesan,
        'status': status
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
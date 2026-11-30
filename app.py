"""Aplikasi Streamlit. Jalankan: streamlit run app.py"""
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import streamlit as st

from fitur import buat_fitur

DIR = Path(__file__).parent
WIB = ZoneInfo("Asia/Jakarta")
KATEGORI = {22: "People & Blogs", 23: "Comedy", 24: "Entertainment", 1: "Film & Animation",
            20: "Gaming", 17: "Sports", 10: "Music", 15: "Pets & Animals",
            2: "Autos & Vehicles", 26: "Howto & Style"}
WAJIB = ["judul", "tanggal_upload_utc", "durasi_detik", "kategori_id",
         "jumlah_tag", "panjang_deskripsi"]
ANGKA = WAJIB[2:]

st.set_page_config(page_title="Prediksi Video Ramai")


@st.cache_resource
def muat_model():
    return joblib.load(DIR / "model_terbaik.pkl")


@st.cache_data
def muat_contoh():
    return pd.read_csv(DIR / "contoh_input.csv")


model = muat_model()
contoh = muat_contoh()

st.title("Video Raditya Dika: Bakal Ramai atau Tidak?")
st.caption("Ramai = views di atas median video yang diunggah berdekatan waktunya. "
           "Proyek tugas kuliah, tidak berafiliasi dengan Raditya Dika.")
st.warning("Akurasi model pada data uji sekitar 71%. Anggap hasilnya perkiraan.")

tab1, tab2 = st.tabs(["Satu video", "Banyak video (CSV)"])

with tab1:
    i = st.selectbox(
        "Isi dari contoh data uji (ketik untuk mencari judul)", range(-1, len(contoh)),
        format_func=lambda n: "(isi sendiri)" if n < 0 else contoh.judul.iloc[n])
    if i < 0:
        awal = {"judul": "Cerita Horor di Rumah Baru", "waktu": dt.datetime(2026, 12, 1, 19, 0),
                "durasi": 1200, "kategori": 22, "tag": 1, "deskripsi": 200}
    else:
        r = contoh.iloc[i]
        awal = {"judul": r.judul, "durasi": int(r.durasi_detik), "kategori": int(r.kategori_id),
                "waktu": pd.Timestamp(r.tanggal_upload_utc).tz_convert(WIB),
                "tag": int(r.jumlah_tag), "deskripsi": int(r.panjang_deskripsi)}
    # key memuat nomor contoh agar isian ikut berganti saat contoh diganti
    judul = st.text_input("Judul video", awal["judul"], key=f"judul{i}")
    k1, k2 = st.columns(2)
    tanggal = k1.date_input("Tanggal upload", awal["waktu"].date(), key=f"tgl{i}")
    jam = k2.time_input("Jam upload (WIB)", awal["waktu"].time(), key=f"jam{i}")
    menit = k1.number_input("Durasi: menit", min_value=0, value=awal["durasi"] // 60,
                            step=1, key=f"mnt{i}")
    detik = k2.number_input("Durasi: detik", min_value=0, max_value=59,
                            value=awal["durasi"] % 60, step=1, key=f"dtk{i}")
    kategori = st.selectbox("Kategori", list(KATEGORI), format_func=KATEGORI.get,
                            index=list(KATEGORI).index(awal["kategori"]), key=f"kat{i}")
    tag = k1.number_input("Jumlah tag", min_value=0, value=awal["tag"], step=1, key=f"tag{i}")
    deskripsi = k2.number_input("Panjang deskripsi (karakter)", min_value=0,
                                value=awal["deskripsi"], step=10, key=f"des{i}")
    if i >= 0:
        asli = "ramai" if contoh.ramai.iloc[i] == 1 else "tidak ramai"
        st.caption(f"Label asli contoh ini: {asli} ({contoh.views.iloc[i]:,} views)")

    if st.button("Prediksi", type="primary"):
        durasi = int(menit) * 60 + int(detik)
        if not judul.strip() or durasi == 0:
            st.error("Judul harus diisi dan durasi harus lebih dari 0.")
        else:
            waktu = dt.datetime.combine(tanggal, jam, tzinfo=WIB).astimezone(dt.timezone.utc)
            baru = pd.DataFrame([{
                "judul": judul, "tanggal_upload_utc": waktu.isoformat(),
                "durasi_detik": durasi, "kategori_id": kategori,
                "jumlah_tag": int(tag), "panjang_deskripsi": int(deskripsi)}])
            x = buat_fitur(baru)
            prob = float(model.predict_proba(x)[0, 1])
            if int(model.predict(x)[0]) == 1:
                st.success(f"Diprediksi RAMAI (peluang {prob:.0%})")
            else:
                st.info(f"Diprediksi TIDAK RAMAI (peluang ramai {prob:.0%})")
            st.progress(prob)

with tab2:
    st.write("Kolom wajib: " + ", ".join(WAJIB) + ". Contoh: contoh_input.csv.")
    berkas = st.file_uploader("File CSV", type="csv")
    if berkas is not None:
        try:
            df = pd.read_csv(berkas)
            kurang = [c for c in WAJIB if c not in df.columns]
            if kurang:
                st.error("Kolom berikut tidak ada: " + ", ".join(kurang))
            elif df.empty or df[WAJIB].isna().any().any() or \
                    not all(pd.api.types.is_numeric_dtype(df[c]) for c in ANGKA) or \
                    (df[ANGKA] < 0).any().any():
                st.error("Data tidak boleh kosong, dan kolom angka harus berisi angka positif.")
            else:
                x = buat_fitur(df)
                hasil = df.copy()
                hasil["prediksi"] = ["Ramai" if p else "Tidak ramai" for p in model.predict(x)]
                hasil["peluang_ramai"] = model.predict_proba(x)[:, 1].round(3)
                st.dataframe(hasil[["judul", "prediksi", "peluang_ramai"]])
                st.download_button("Unduh hasil", hasil.to_csv(index=False),
                                   "hasil_prediksi.csv", "text/csv")
        except (ValueError, TypeError):
            st.error("File tidak bisa dibaca. Periksa format CSV dan tanggalnya.")

"""Feature engineering: hanya memakai informasi yang diketahui saat video diunggah.
views, likes, dan komentar sengaja TIDAK dipakai sebagai fitur (mencegah leakage)."""
import numpy as np
import pandas as pd

TEKS = "judul"
KATEGORI = ["jam_wib", "hari", "kategori_id"]
NUMERIK = ["log_durasi", "video_pendek", "jumlah_tag", "log_deskripsi", "panjang_judul",
           "jumlah_kata", "rasio_kapital", "jumlah_angka", "ada_tanya", "ada_seru",
           "ada_emoji", "ada_ft"]


def buat_fitur(df):
    judul = df["judul"].fillna("").astype(str)
    waktu = pd.to_datetime(df["tanggal_upload_utc"], utc=True).dt.tz_convert("Asia/Jakarta")
    huruf = judul.map(lambda s: sum(c.isalpha() for c in s))
    kapital = judul.map(lambda s: sum(c.isupper() for c in s))
    return pd.DataFrame({
        "judul": judul,
        "jam_wib": waktu.dt.hour,
        "hari": waktu.dt.dayofweek,
        "kategori_id": df["kategori_id"].astype(int),
        "log_durasi": np.log1p(df["durasi_detik"]),
        "video_pendek": (df["durasi_detik"] <= 180).astype(int),
        "jumlah_tag": df["jumlah_tag"],
        "log_deskripsi": np.log1p(df["panjang_deskripsi"]),
        "panjang_judul": judul.str.len(),
        "jumlah_kata": judul.str.split().str.len(),
        "rasio_kapital": (kapital / huruf.where(huruf > 0)).fillna(0),
        "jumlah_angka": judul.str.count(r"\d"),
        "ada_tanya": judul.str.contains("?", regex=False).astype(int),
        "ada_seru": judul.str.contains("!", regex=False).astype(int),
        "ada_emoji": judul.str.contains("[\U0001F000-\U0001FAFF☀-➿]").astype(int),
        "ada_ft": judul.str.contains(r"\b(?:ft|feat)\b", case=False).astype(int),
    }, index=df.index)

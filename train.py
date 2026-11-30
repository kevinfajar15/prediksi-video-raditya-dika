"""Mini Project ML: memprediksi video YouTube Raditya Dika ramai atau tidak.
Jalankan: python train.py
"""
import json, time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, TimeSeriesSplit,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from fitur import KATEGORI, NUMERIK, TEKS, buat_fitur

SEED = 42
JENDELA = 101        # video itu sendiri + sekitar 50 sebelum dan 50 sesudahnya
UMUR_MINIMAL = 30    # hari; video terlalu baru view-nya masih bertambah

# 1. Data dan pembersihan
mentah = pd.read_csv("data_video_raditya_dika.csv")
df = mentah.drop_duplicates("video_id").copy()
waktu = pd.to_datetime(df.tanggal_upload_utc, utc=True)
diambil = pd.to_datetime(df.diambil_pada_utc, utc=True)
df = df[(diambil - waktu).dt.days >= UMUR_MINIMAL]
df = df[df.durasi_detik > 0].sort_values("tanggal_upload_utc").reset_index(drop=True)

# 2. Label: views di atas median video yang diunggah berdekatan
df["median_sekitar"] = df.views.rolling(JENDELA, center=True, min_periods=JENDELA // 2 + 1).median()
df["ramai"] = (df.views > df.median_sekitar).astype(int)
df.to_csv("data_bersih_berlabel.csv", index=False)
X, y = buat_fitur(df), df.ramai

def pra():
    return ColumnTransformer([
        ("judul", TfidfVectorizer(min_df=3, sublinear_tf=True), TEKS),
        ("kat", OneHotEncoder(handle_unknown="ignore"), KATEGORI),
        ("num", StandardScaler(), NUMERIK)])

ngram = [(1, 1), (1, 2)]
configs = {
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
        {"pra__judul__ngram_range": ngram, "model__max_depth": [3, 5, 10, 20, None],
         "model__min_samples_leaf": [1, 5, 10, 20], "model__criterion": ["gini", "entropy"]}),
    "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=SEED),
        {"pra__judul__ngram_range": ngram, "model__max_depth": [20, None],
         "model__min_samples_leaf": [1, 3, 5], "model__max_features": ["sqrt", 0.1]}),
    "SVM": (SVC(), [
        {"pra__judul__ngram_range": ngram, "model__kernel": ["linear"],
         "model__C": [0.03, 0.1, 0.3, 1]},
        {"pra__judul__ngram_range": ngram, "model__kernel": ["rbf"],
         "model__C": [0.3, 1, 3, 10], "model__gamma": ["scale", 0.01, 0.1]}]),
}
scoring = ["f1_macro", "accuracy", "precision", "recall", "f1", "roc_auc"]

def metrik(model, Xt, yt):
    p = model.predict(Xt)
    s = (model.predict_proba(Xt)[:, 1] if hasattr(model, "predict_proba")
         else model.decision_function(Xt))
    tn, fp, fn, tp = confusion_matrix(yt, p).ravel()
    return dict(accuracy=accuracy_score(yt, p), precision=precision_score(yt, p, zero_division=0),
                recall=recall_score(yt, p), f1=f1_score(yt, p),
                f1_macro=f1_score(yt, p, average="macro"),
                roc_auc=roc_auc_score(yt, s), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def eksperimen(Xtr, ytr, Xte, yte, cv):
    rows, best = [], {}
    for nama, (model, grid) in configs.items():
        t = time.time()
        gs = GridSearchCV(Pipeline([("pra", pra()), ("model", model)]), grid, cv=cv,
                          scoring=scoring, refit="f1_macro", n_jobs=-1, return_train_score=True)
        gs.fit(Xtr, ytr)
        i, r = gs.best_index_, gs.cv_results_
        row = dict(model=nama, kombinasi=len(r["params"]), detik=round(time.time() - t, 1),
                   cv_std=r["std_test_f1_macro"][i], train_f1_macro=r["mean_train_f1_macro"][i])
        row.update({f"cv_{m}": r[f"mean_test_{m}"][i] for m in scoring})
        row.update({f"test_{m}": v for m, v in metrik(gs.best_estimator_, Xte, yte).items()})
        row["params"] = {a.split("__")[-1]: b for a, b in gs.best_params_.items()}
        rows.append(row); best[nama] = gs.best_estimator_
        print(nama, row["detik"], "detik", flush=True)
    return rows, best

# 3. Protokol utama: split stratified + Stratified 5-Fold
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, best = eksperimen(Xtr, ytr, Xte, yte, cv)
res = pd.DataFrame(rows)
res.to_csv("hasil_perbandingan_model.csv", index=False)
base = metrik(DummyClassifier(strategy="most_frequent").fit(Xtr, ytr), Xte, yte)

# Pembanding sederhana tanpa ML: video berdurasi di atas 3 menit dianggap ramai
def aturan_durasi(Xt, yt):
    p = 1 - Xt.video_pendek
    return dict(accuracy=accuracy_score(yt, p), precision=precision_score(yt, p),
                recall=recall_score(yt, p), f1=f1_score(yt, p),
                f1_macro=f1_score(yt, p, average="macro"))

# 4. Uji tambahan berbasis waktu: latih 80% video terlama, uji 20% terbaru
n = int(len(X) * 0.8)
rows_w, _ = eksperimen(X.iloc[:n], y.iloc[:n], X.iloc[n:], y.iloc[n:], TimeSeriesSplit(5))
pd.DataFrame(rows_w).to_csv("hasil_uji_waktu.csv", index=False)
aturan = dict(utama=aturan_durasi(Xte, yte), waktu=aturan_durasi(X.iloc[n:], y.iloc[n:]))

# 5. Model terbaik dipilih dari cross-validation protokol utama
winner = res.loc[res.cv_f1_macro.idxmax(), "model"]
final = best[winner]
if not hasattr(final, "predict_proba"):
    final = CalibratedClassifierCV(final, cv=cv, ensemble=False).fit(Xtr, ytr)
final_m = metrik(final, Xte, yte)
joblib.dump(final, "model_terbaik.pkl", compress=3)
contoh = df.loc[Xte.index]
contoh.to_csv("contoh_input.csv", index=False)

# 6. EDA (data latih) dan grafik
tr = df.loc[Xtr.index].join(Xtr[["jam_wib", "hari", "video_pendek"]])
tr["durasi_grup"] = pd.cut(tr.durasi_detik, [0, 60, 180, 600, 1200, 2400, 10**7],
                           labels=["<=1 mnt", "1-3 mnt", "3-10 mnt", "10-20 mnt", "20-40 mnt", ">40 mnt"])
dg = tr.groupby("durasi_grup", observed=True).ramai.agg(["size", "mean"])
hg = tr.groupby("hari").ramai.agg(["size", "mean"])
th = df.assign(tahun=df.tanggal_upload_utc.str[:4]).groupby("tahun").views.agg(["size", "median"])

def simpan(fig, nama):
    fig.tight_layout(); fig.savefig(nama, dpi=180); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.8))
b = ax.bar(th.index, th["median"] / 1000, color="#2c5f8a")
ax.bar_label(b, fmt="%.0f", fontsize=7); ax.set_ylabel("Median views (ribu)")
ax.set_title("Median views per tahun upload"); simpan(fig, "gambar_1_views_per_tahun.png")

fig, ax = plt.subplots(figsize=(7, 3.8))
b = ax.bar(dg.index.astype(str), dg["mean"] * 100, color="#2c5f8a")
ax.bar_label(b, fmt="%.0f%%", fontsize=8); ax.axhline(50, ls="--", c="#c0504d")
ax.set_ylim(0, 100); ax.set_ylabel("Video ramai (%)")
ax.set_title("Proporsi video ramai menurut durasi (data latih)"); simpan(fig, "gambar_2_durasi.png")

fig, ax = plt.subplots(figsize=(7, 4))
res.set_index("model")[["cv_f1_macro", "test_f1_macro", "test_roc_auc"]].rename(columns={
    "cv_f1_macro": "F1 macro (CV)", "test_f1_macro": "F1 macro (uji)", "test_roc_auc": "ROC-AUC (uji)"}
).plot.bar(ax=ax, rot=0, color=["#2c5f8a", "#7fa8c9", "#c0504d"])
for c in ax.containers: ax.bar_label(c, fmt="%.3f", fontsize=7)
ax.set_ylim(0, 1.12); ax.set_xlabel(""); ax.legend(ncol=3, loc="upper center", fontsize=8)
ax.set_title("Perbandingan model"); simpan(fig, "gambar_3_perbandingan_model.png")

fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, (nama, m) in zip(axes, best.items()):
    ConfusionMatrixDisplay.from_estimator(m, Xte, yte, display_labels=["Tidak", "Ramai"],
                                          cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(nama); ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
simpan(fig, "gambar_4_confusion_matrix.png")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for nama, m in best.items():
    RocCurveDisplay.from_estimator(m, Xte, yte, name=nama, ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_title("Kurva ROC (data uji)")
simpan(fig, "gambar_5_roc.png")

pi = permutation_importance(final, Xte, yte, scoring="f1_macro", n_repeats=20,
                            random_state=SEED, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 4))
imp.head(10)[::-1].plot.barh(ax=ax, color="#2c5f8a")
ax.set_xlabel("Penurunan F1 macro saat fitur diacak"); ax.set_title(f"Permutation importance: {winner}")
simpan(fig, "gambar_6_feature_importance.png")

eda = dict(n_mentah=len(mentah), n=len(df), dibuang=len(mentah) - len(df),
           awal=df.tanggal_upload_utc.min(), akhir=df.tanggal_upload_utc.max(),
           diambil=mentah.diambil_pada_utc.iloc[0],
           kosong=mentah.isna().sum()[lambda s: s > 0].to_dict(),
           ramai=int(y.sum()), tidak=int((y == 0).sum()),
           n_train=len(Xtr), n_test=len(Xte), train_ramai=int(ytr.sum()), test_ramai=int(yte.sum()),
           views_min=int(df.views.min()), views_median=float(df.views.median()), views_max=int(df.views.max()),
           durasi_median=float(df.durasi_detik.median()),
           durasi=dg.reset_index().to_dict("records"), hari=hg.reset_index().to_dict("records"),
           tahun=th.reset_index().to_dict("records"),
           uji_waktu_mulai=df.tanggal_upload_utc.iloc[n], uji_waktu_n=len(X) - n,
           uji_waktu_ramai=int(y.iloc[n:].sum()))
json.dump(dict(sklearn=sklearn.__version__, eda=eda, baseline=base, aturan_durasi=aturan, hasil=rows, hasil_waktu=rows_w,
               pemenang=winner, model_final=final_m, importance=imp.round(4).to_dict()),
          open("ringkasan.json", "w"), indent=2, default=float)
for judul, r in (("UTAMA", rows), ("WAKTU", rows_w)):
    print(judul); print(pd.DataFrame(r).drop(columns="params").set_index("model").round(4).T.to_string())
    for a in r: print(a["model"], a["params"])
print("Model terbaik:", winner, final_m)

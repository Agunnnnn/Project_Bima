import warnings

warnings.filterwarnings("ignore")

from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

st.set_page_config(page_title="Klasifikasi Pelanggan Grosir", page_icon=":shopping_trolley:", layout="wide")
sns.set_style("whitegrid")

# =============== ISI DATA KELOMPOK DI SINI ===============
NAMA_KELOMPOK = "Kelompok 11"
PEMBUAT = [("Bima Arya Kusuma", "241011400466"), ("Chelvin Barron Rizano", "241011402837")]
DOSEN = "Farizi Ilham S.Kom., M.Kom"
KAMPUS = "Teknik Informatika, Fakultas Ilmu Komputer, Universitas Pamulang"
# =========================================================

SEED = 42
BASE = Path(__file__).resolve().parent
FILE_LOKAL = BASE / "Wholesale_customers_data.csv"
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv"
NUM_COLS = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
FITUR = ["Region"] + NUM_COLS
WILAYAH = {1: "Lisbon", 2: "Oporto", 3: "Wilayah lain"}
LABELS = {0: "Horeca", 1: "Retail"}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
MODEL_NAMES = ["Logistic Regression", "K-NN", "SVC (RBF)", "Decision Tree", "Random Forest", "HistGradientBoosting"]

KAMUS = pd.DataFrame([
    ("Channel", "Target", "Saluran pelanggan (1 = Horeca: hotel/restoran/kafe, 2 = Retail)", "Dijadikan target (0 = Horeca, 1 = Retail)"),
    ("Region", "Fitur", "Wilayah (1 = Lisbon, 2 = Oporto, 3 = wilayah lain)", "Dipakai (one-hot)"),
    ("Fresh", "Fitur", "Pengeluaran tahunan produk segar", "Dipakai (log1p + standardisasi)"),
    ("Milk", "Fitur", "Pengeluaran tahunan produk susu", "Dipakai (log1p + standardisasi)"),
    ("Grocery", "Fitur", "Pengeluaran tahunan bahan makanan pokok", "Dipakai (log1p + standardisasi)"),
    ("Frozen", "Fitur", "Pengeluaran tahunan produk beku", "Dipakai (log1p + standardisasi)"),
    ("Detergents_Paper", "Fitur", "Pengeluaran tahunan deterjen dan produk kertas", "Dipakai (log1p + standardisasi)"),
    ("Delicassen", "Fitur", "Pengeluaran tahunan produk delicatessen", "Dipakai (log1p + standardisasi)"),
    ("target", "Turunan", "Label biner dari Channel", "Dibuat saat load data"),
    ("saluran", "Turunan", "Teks Horeca / Retail", "Dibuat saat load data (untuk grafik)"),
    ("total", "Turunan", "Jumlah enam kategori pengeluaran", "Dibuat saat load data (hanya untuk EDA)"),
], columns=["Kolom", "Kelompok", "Keterangan", "Keputusan"])


# ============================ LOGIKA ML ============================
def make_prep():
    num = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("skala", StandardScaler())])
    reg = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer([("num", num, NUM_COLS), ("reg", reg, ["Region"])])


def make_models(balanced=True):
    cw = "balanced" if balanced else None
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight=cw, random_state=SEED),
        "K-NN": KNeighborsClassifier(n_neighbors=9, weights="distance"),
        "SVC (RBF)": SVC(probability=True, class_weight=cw, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, class_weight=cw, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=3,
                                                class_weight=cw, random_state=SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.05, max_depth=3,
                                                               class_weight=cw, random_state=SEED),
    }


def build_pipe(name, balanced=True, pca_k=None):
    steps = [("prep", make_prep())]
    if pca_k:
        steps.append(("pca", PCA(n_components=pca_k, random_state=SEED)))
    steps.append(("clf", make_models(balanced)[name]))
    return Pipeline(steps)


def metrik(y, proba, thr=0.5):
    pred = (np.asarray(proba) >= thr).astype(int)
    return {"Accuracy": accuracy_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, proba), "PR-AUC": average_precision_score(y, proba)}


def iqr_table(data, cols):
    rec = []
    for c in cols:
        s = data[c].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = int(((s < lo) | (s > hi)).sum())
        rec.append({"Fitur": c, "Batas bawah": round(lo, 1), "Batas atas": round(hi, 1),
                    "Pencilan": n, "Persen": round(n / len(s) * 100, 2), "Maks": s.max()})
    return pd.DataFrame(rec)


def tampil(fig):
    st.pyplot(fig)
    plt.close(fig)


def siapkan_X(data):
    """Pastikan kolom fitur numerik dan tidak negatif (log1p)."""
    X = data[FITUR].copy()
    for c in FITUR:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X[NUM_COLS] = X[NUM_COLS].clip(lower=0)
    return X


# ============================ CACHE ============================
@st.cache_data
def load_data():
    d = pd.read_csv(FILE_LOKAL if FILE_LOKAL.exists() else URL)
    d["target"] = (d["Channel"] == 2).astype(int)
    d["saluran"] = d["target"].map(LABELS)
    d["wilayah"] = d["Region"].map(WILAYAH)
    d["total"] = d[NUM_COLS].sum(axis=1)
    return d


@st.cache_data
def get_split():
    d = load_data()
    return train_test_split(d[FITUR], d["target"], test_size=0.2, random_state=SEED, stratify=d["target"])


@st.cache_resource
def get_models():
    Xtr, Xte, ytr, yte = get_split()
    return {n: build_pipe(n).fit(Xtr, ytr) for n in MODEL_NAMES}


@st.cache_data
def get_probas():
    Xtr, Xte, ytr, yte = get_split()
    return {n: m.predict_proba(Xte)[:, 1] for n, m in get_models().items()}


@st.cache_data
def tabel_uji():
    Xtr, Xte, ytr, yte = get_split()
    rows = [{"Model": n, **metrik(yte, p)} for n, p in get_probas().items()]
    return pd.DataFrame(rows).sort_values("F1", ascending=False).reset_index(drop=True)


@st.cache_data
def get_cv():
    Xtr, Xte, ytr, yte = get_split()
    rows = []
    for n in MODEL_NAMES:
        s = cross_validate(build_pipe(n), Xtr, ytr, cv=CV, scoring=SCORING)
        for i in range(CV.get_n_splits()):
            rows.append({"Model": n, "Fold": i + 1, **{k: s[f"test_{k}"][i] for k in SCORING}})
    return pd.DataFrame(rows)


@st.cache_data
def get_oof(name):
    Xtr, Xte, ytr, yte = get_split()
    return cross_val_predict(build_pipe(name), Xtr, ytr, cv=CV, method="predict_proba")[:, 1]


@st.cache_data
def kurva_threshold(name):
    Xtr, Xte, ytr, yte = get_split()
    oof = get_oof(name)
    rows = []
    for t in np.arange(0.05, 0.951, 0.01):
        m = metrik(ytr, oof, t)
        rows.append({"Threshold": round(float(t), 2), "Precision": m["Precision"], "Recall": m["Recall"], "F1": m["F1"]})
    return pd.DataFrame(rows)


@st.cache_data
def get_pca():
    Xtr, Xte, ytr, yte = get_split()
    prep = make_prep().fit(Xtr)
    Z = prep.transform(Xtr)
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    pca = PCA(random_state=SEED).fit(Z)
    load = pd.DataFrame(pca.components_, columns=names, index=[f"PC{i + 1}" for i in range(pca.n_components_)])
    return pca.explained_variance_ratio_, load, pca.transform(Z)[:, :2], ytr.values


@st.cache_data
def get_pca_bench(name):
    Xtr, Xte, ytr, yte = get_split()
    n_feat = get_pca()[1].shape[1]
    rows = []
    for k in [None] + [k for k in (2, 3, 4, 5, 6) if k < n_feat]:
        s = cross_validate(build_pipe(name, pca_k=k), Xtr, ytr, cv=CV,
                           scoring={"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"})
        rows.append({"Praproses": "Tanpa PCA" if k is None else f"PCA {k} komponen",
                     "Accuracy": s["test_accuracy"].mean(), "F1": s["test_f1"].mean(), "ROC-AUC": s["test_roc_auc"].mean()})
    return pd.DataFrame(rows)


@st.cache_data
def eksperimen_imbalance():
    Xtr, Xte, ytr, yte = get_split()
    out = []
    p = build_pipe("Random Forest", balanced=False).fit(Xtr, ytr)
    out.append(("Tanpa penanganan", len(ytr), metrik(yte, p.predict_proba(Xte)[:, 1])))
    p = build_pipe("Random Forest", balanced=True).fit(Xtr, ytr)
    out.append(("Class weight = balanced", len(ytr), metrik(yte, p.predict_proba(Xte)[:, 1])))
    tr = pd.concat([Xtr, ytr], axis=1)
    mayor, minor = tr[tr["target"] == 0], tr[tr["target"] == 1]
    bal = pd.concat([mayor, resample(minor, replace=True, n_samples=len(mayor), random_state=SEED)])
    bal = bal.sample(frac=1, random_state=SEED)
    p = build_pipe("Random Forest", balanced=False).fit(bal[FITUR], bal["target"])
    out.append(("Random oversampling", len(bal), metrik(yte, p.predict_proba(Xte)[:, 1])))
    return pd.DataFrame([{"Strategi": n, "Data latih": k, **m} for n, k, m in out])


@st.cache_resource
def model_penuh(name):
    d = load_data()
    return build_pipe(name).fit(d[FITUR], d["target"])


try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset gagal dimuat: {e}. Letakkan Wholesale_customers_data.csv di folder yang sama dengan app.py "
             "atau pastikan internet aktif.")
    st.stop()


# ============================ 1. BERANDA ============================
def page_beranda():
    best = tabel_uji().iloc[0]
    st.title("Klasifikasi Saluran Pelanggan Grosir")
    st.caption("Implementasi Machine Learning berbasis web dengan Streamlit - dataset Wholesale Customers")
    st.markdown(
        "Website ini memaparkan seluruh tahapan proyek **klasifikasi saluran pelanggan grosir** (Horeca atau Retail) "
        "pada dataset *Wholesale Customers*: mulai dari pengenalan data, eksplorasi, preprocessing, reduksi dimensi (PCA), "
        "perbandingan enam algoritma klasifikasi, hingga **prediksi langsung** yang bisa dicoba pengguna.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah pelanggan", f"{len(df):,}")
    c2.metric("Proporsi Retail", f"{df['target'].mean() * 100:.1f}%")
    c3.metric("Model terbaik (F1)", best["Model"])
    c4.metric("ROC-AUC model terbaik", f"{best['ROC-AUC']:.3f}")

    st.divider()
    st.subheader("Dataset")
    st.write("Dataset berisi **440 pelanggan** sebuah distributor grosir di Portugal (sumber: UCI Machine Learning Repository). "
             "Setiap baris memuat pengeluaran tahunan pada enam kategori produk, wilayah, dan saluran pelanggan. Tugasnya adalah "
             "klasifikasi biner dengan target `Channel` (0 = Horeca: hotel/restoran/kafe, 1 = Retail).")

    st.subheader("Alur pengerjaan")
    a, b, c, d = st.columns(4)
    for kol, (jd, isi) in zip([a, b, c, d], [
        ("1. Dataset", "Karakteristik data: 440 baris, 8 kolom asli, tanpa nilai kosong, klasifikasi biner."),
        ("2. EDA & Preprocessing", "Menangani data menceng (log1p), standardisasi, one-hot wilayah, split stratified, dan ketidakseimbangan kelas."),
        ("3. Reduksi PCA", "Fitur hasil preprocessing dipadatkan menjadi beberapa komponen utama lalu diuji."),
        ("4. Modelling", "Enam algoritma dibandingkan, dievaluasi, di-tuning threshold-nya, lalu dipakai untuk prediksi."),
    ]):
        with kol.container(border=True):
            st.markdown(f"**{jd}**")
            st.write(isi)

    st.divider()
    st.subheader(f"Anggota {NAMA_KELOMPOK}")
    cols = st.columns(len(PEMBUAT))
    for kol, (nama, nim) in zip(cols, PEMBUAT):
        with kol.container(border=True):
            st.markdown(f"**{nama}**")
            st.caption(f"NIM {nim}")
    st.write(f"Dosen pengampu: **{DOSEN}**")
    st.caption(KAMPUS)

    with st.expander("Mengapa mengklasifikasi saluran pelanggan?"):
        st.markdown(
            "- Pelanggan Horeca dan Retail punya pola belanja berbeda, sehingga strategi penjualan dan stok bisa disesuaikan.\n"
            "- Pelanggan baru yang belum diketahui salurannya dapat dikategorikan otomatis dari pola pengeluarannya.\n"
            f"- Kelas Retail hanya {df['target'].mean() * 100:.1f}% dari data, sehingga model dinilai dengan **Recall, F1, dan ROC-AUC**, bukan akurasi saja.")


# ============================ 2. TENTANG DATASET ============================
def page_dataset():
    st.title("Tentang Dataset")
    st.caption("Sumber: UCI Machine Learning Repository - Wholesale customers (format CSV)")
    tab1, tab2, tab3, tab4 = st.tabs(["Ringkasan", "Kamus Kolom", "Lihat Data", "Kualitas Data"])

    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris", f"{df.shape[0]:,}")
        c2.metric("Kolom asli", 8)
        c3.metric("Pelanggan Retail", f"{int(df['target'].sum()):,}")
        c4.metric("Rasio kelas", f"{(df['target'] == 0).sum() / (df['target'] == 1).sum():.2f} : 1")
        st.markdown(
            "- **Jenis masalah:** klasifikasi biner (supervised learning)\n"
            "- **Target:** `Channel` (0 = Horeca, 1 = Retail)\n"
            "- **Tujuan:** memprediksi saluran pelanggan dari wilayah dan pola pengeluaran tahunan\n"
            f"- **Rasio sampel terhadap fitur:** {df.shape[0]} / {len(FITUR)} = {df.shape[0] / len(FITUR):.0f} : 1\n"
            f"- **Wilayah:** {(df['Region'] == 1).sum()} di Lisbon, {(df['Region'] == 2).sum()} di Oporto, {(df['Region'] == 3).sum()} di wilayah lain\n"
            "- **Catatan:** kelas tidak seimbang, jadi akurasi saja tidak cukup")
        fig, ax = plt.subplots(figsize=(5, 3))
        sns.countplot(data=df, x="saluran", order=["Horeca", "Retail"], ax=ax, color="steelblue")
        ax.set_title("Distribusi kelas target")
        ax.set_xlabel("")
        tampil(fig)
        st.dataframe(df[NUM_COLS].describe().round(2))

    with tab2:
        kamus = KAMUS.copy()
        kamus["Tipe data"] = kamus["Kolom"].map(lambda c: str(df[c].dtype))
        pilih = st.multiselect("Filter kelompok", sorted(kamus["Kelompok"].unique()), default=sorted(kamus["Kelompok"].unique()))
        st.dataframe(kamus[kamus["Kelompok"].isin(pilih)], hide_index=True)

    with tab3:
        kiri, kanan = st.columns(2)
        wil = kiri.multiselect("Wilayah", [1, 2, 3], default=[1, 2, 3], format_func=lambda x: WILAYAH[x])
        status = kanan.radio("Saluran", ["Semua", "Horeca", "Retail"], horizontal=True)
        sub = df[df["Region"].isin(wil)]
        if status != "Semua":
            sub = sub[sub["saluran"] == status]
        tampil_df = sub.drop(columns=["wilayah"])
        st.write(f"Menampilkan {len(sub):,} baris")
        st.dataframe(tampil_df.head(500))
        st.download_button("Download data terfilter (CSV)", tampil_df.to_csv(index=False).encode("utf-8"),
                           file_name="wholesale_terfilter.csv", mime="text/csv")

    with tab4:
        st.subheader("Data hilang dan duplikat")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total nilai kosong", int(df[["Channel", "Region"] + NUM_COLS].isna().sum().sum()))
        c2.metric("Baris duplikat", int(df.duplicated(subset=["Channel", "Region"] + NUM_COLS).sum()))
        c3.metric("Kolom bertipe angka", len(["Channel", "Region"] + NUM_COLS))
        st.subheader("Kemiringan distribusi (skewness)")
        sk = df[NUM_COLS].skew().rename("Skewness").round(2)
        sk_log = np.log1p(df[NUM_COLS]).skew().rename("Skewness setelah log1p").round(2)
        st.dataframe(pd.concat([sk, sk_log], axis=1))
        st.subheader("Pencilan (metode IQR)")
        st.dataframe(iqr_table(df, NUM_COLS), hide_index=True)
        st.warning("Seluruh fitur pengeluaran **sangat menceng ke kanan** (mis. Fresh maksimum "
                   f"{df['Fresh'].max():,} dengan median {df['Fresh'].median():,.0f}). Pencilan adalah pelanggan besar yang sah, "
                   "bukan kesalahan data, sehingga tidak dihapus. Dampaknya diredam dengan transformasi log1p.")


# ============================ 3. EDA ============================
def page_eda():
    st.title("Eksplorasi Data (EDA)")
    st.caption("Pola apa yang membedakan pelanggan Horeca dan Retail?")

    with st.sidebar:
        st.header("Filter EDA")
        wil = st.multiselect("Wilayah", [1, 2, 3], default=[1, 2, 3], format_func=lambda x: WILAYAH[x])
        tmin, tmax = st.slider("Rentang total belanja", 0, int(df["total"].max()), (0, int(df["total"].max())), step=1000)
    dff = df[df["Region"].isin(wil) & df["total"].between(tmin, tmax)]
    if dff.empty:
        st.warning("Tidak ada data untuk filter ini. Ubah filter di sidebar.")
        st.stop()

    c1, c2, c3 = st.columns(3)
    base, rate = df["target"].mean() * 100, dff["target"].mean() * 100
    c1.metric("Pelanggan terfilter", f"{len(dff):,}")
    c2.metric("Proporsi Retail terfilter", f"{rate:.1f}%", f"{rate - base:+.1f} poin vs keseluruhan")
    c3.metric("Rata-rata total belanja", f"{dff['total'].mean():,.0f}")

    t1, t2, t3, t4, t5 = st.tabs(["Distribusi Target", "Fitur Kategorikal", "Fitur Numerik", "Korelasi", "Sebaran"])
    with t1:
        cnt = dff["saluran"].value_counts()
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(4.5, 3.5))
            ax.pie(cnt, labels=cnt.index, autopct="%1.1f%%", startangle=90)
            tampil(fig)
        with b:
            if len(cnt) == 2:
                st.metric("Rasio mayoritas : minoritas", f"{cnt.max() / cnt.min():.2f} : 1")
            st.info("Kelas tidak seimbang: model yang menebak semua pelanggan 'Horeca' sudah akurat sekitar 67,7% tetapi "
                    "recall kelas Retail-nya 0. Karena itu yang dipantau adalah Recall, F1, dan ROC-AUC.")
    with t2:
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.countplot(data=dff, x="wilayah", hue="saluran", order=list(WILAYAH.values()), ax=ax)
            ax.set_title("Jumlah pelanggan per wilayah")
            ax.set_xlabel("")
            tampil(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.barplot(data=dff.groupby("wilayah")["target"].mean().reset_index(), x="wilayah", y="target",
                        order=[w for w in WILAYAH.values() if w in dff["wilayah"].unique()], ax=ax, color="steelblue")
            ax.set_ylabel("Proporsi Retail")
            ax.set_xlabel("")
            ax.set_title("Proporsi Retail per wilayah")
            tampil(fig)
        with st.expander("Lihat tabel angka"):
            tb = dff.groupby("wilayah")["target"].agg(Jumlah="count", Retail="sum", Proporsi_Retail="mean")
            tb["Proporsi_Retail"] = (tb["Proporsi_Retail"] * 100).round(1)
            st.dataframe(tb)
    with t3:
        kolom = st.radio("Pilih fitur pengeluaran", NUM_COLS, horizontal=True)
        pakai_log = st.checkbox("Skala logaritmik", value=True)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.histplot(data=dff, x=kolom, hue="saluran", bins=30, log_scale=pakai_log, ax=ax)
            tampil(fig)
        with b:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.boxplot(data=dff, x="saluran", y=kolom, ax=ax)
            if pakai_log:
                ax.set_yscale("log")
            tampil(fig)
        st.caption(f"Skewness {kolom} = {dff[kolom].skew():.2f}. Distribusi sangat menceng ke kanan, sehingga skala log memperjelas perbedaannya.")
    with t4:
        kiri, kanan = st.columns([1, 1])
        corr = dff[NUM_COLS + ["target"]].corr()
        with kiri:
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
            tampil(fig)
        with kanan:
            top = corr["target"].drop("target").sort_values(ascending=False)
            st.markdown("**Korelasi fitur dengan target (Retail = 1):**")
            st.dataframe(top.rename("Korelasi").round(3))
            st.markdown("- Grocery, Detergents_Paper, dan Milk saling berkorelasi positif kuat (multikolinearitas) dan paling berkaitan dengan Retail.\n"
                        "- Fresh dan Frozen berkorelasi negatif lemah dengan Retail, artinya belanja produk segar dan beku besar cenderung Horeca.")
    with t5:
        a, b = st.columns(2)
        with a:
            st.markdown("**Grocery vs Detergents_Paper**")
            st.altair_chart(alt.Chart(dff).mark_circle(size=50, opacity=0.7).encode(
                x=alt.X("Grocery", scale=alt.Scale(type="symlog")), y=alt.Y("Detergents_Paper", scale=alt.Scale(type="symlog")),
                color="saluran", tooltip=["Grocery", "Detergents_Paper", "Milk", "saluran"]).interactive())
        with b:
            st.markdown("**Proporsi Retail menurut kelompok total belanja**")
            kel = pd.cut(dff["total"], bins=[0, 15000, 25000, 35000, 50000, 1e9],
                         labels=["<=15rb", "15-25rb", "25-35rb", "35-50rb", ">50rb"])
            st.bar_chart(pd.crosstab(kel, dff["saluran"]))
        st.markdown("**Sebaran wilayah (ilustrasi)**")
        jml = dff["Region"].value_counts()
        lokasi = pd.DataFrame({"lat": [38.7223, 41.1579], "lon": [-9.1393, -8.6291],
                               "ukuran": [int(jml.get(1, 0)) * 400, int(jml.get(2, 0)) * 400]})
        st.map(lokasi, latitude="lat", longitude="lon", size="ukuran")
        st.caption("Titik: Lisbon dan Oporto, ukuran sesuai jumlah pelanggan. Dataset tidak memiliki kolom koordinat, "
                   "peta hanya ilustrasi.")

    with st.expander("Ringkasan temuan utama"):
        mh, mr = df[df["target"] == 0], df[df["target"] == 1]
        st.markdown(
            f"- **Fresh:** rata-rata Horeca {mh['Fresh'].mean():,.0f} vs Retail {mr['Fresh'].mean():,.0f}.\n"
            f"- **Grocery:** rata-rata Horeca {mh['Grocery'].mean():,.0f} vs Retail {mr['Grocery'].mean():,.0f} "
            f"({mr['Grocery'].mean() / mh['Grocery'].mean():.1f} kali lipat).\n"
            f"- **Detergents_Paper:** Horeca {mh['Detergents_Paper'].mean():,.0f} vs Retail {mr['Detergents_Paper'].mean():,.0f}.\n"
            f"- Pelanggan dengan total belanja <= 15rb hampir seluruhnya Horeca; proporsi Retail naik seiring total belanja.")


# ============================ 4. PREPROCESSING ============================
def page_preprocessing():
    Xtr, Xte, ytr, yte = get_split()
    st.title("Preprocessing")
    st.caption("Menyiapkan data agar siap dilatih dan bebas dari kebocoran informasi (data leakage).")
    st.progress(1.0, text="Alur: Cleaning -> Split -> Transformasi log -> Pencilan -> Encoding & scaling -> Ketidakseimbangan kelas")

    with st.expander("1. Data cleaning", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Nilai kosong", int(df[["Channel", "Region"] + NUM_COLS].isna().sum().sum()))
        c2.metric("Baris duplikat", int(df.duplicated(subset=["Channel", "Region"] + NUM_COLS).sum()))
        c3.metric("Fitur dipakai", len(FITUR))
        st.write("Dataset sudah bersih. Kolom `Channel` diubah menjadi target biner (`target` = 1 jika Retail). Kolom `Channel` "
                 "tidak dipakai sebagai fitur karena itu adalah target itu sendiri. Kolom `total` dan `saluran` hanya untuk EDA "
                 "dan tidak dipakai sebagai fitur, karena `total` adalah turunan langsung dari fitur lain.")
        st.dataframe(df[FITUR + ["target"]].head(8))

    with st.expander("2. Train-test split", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Data latih", f"{len(Xtr):,}")
        c2.metric("Data uji", f"{len(Xte):,}")
        c3.metric("Proporsi Retail", f"{ytr.mean() * 100:.1f}% / {yte.mean() * 100:.1f}%")
        st.write("Pembagian 80:20 dengan `stratify` agar proporsi kelas sama di data latih dan uji. "
                 "Split dilakukan **sebelum** transformasi agar tidak ada kebocoran dari data uji.")

    with st.expander("3. Transformasi log1p"):
        sk = pd.DataFrame({"Skewness awal": Xtr[NUM_COLS].skew(), "Skewness setelah log1p": np.log1p(Xtr[NUM_COLS]).skew()}).round(2)
        st.dataframe(sk)
        kolom = st.selectbox("Bandingkan distribusi fitur", NUM_COLS, index=0)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(4.5, 3))
            sns.histplot(Xtr[kolom], bins=30, ax=ax)
            ax.set_title("Sebelum")
            tampil(fig)
        with b:
            fig, ax = plt.subplots(figsize=(4.5, 3))
            sns.histplot(np.log1p(Xtr[kolom]), bins=30, ax=ax, color="darkorange")
            ax.set_title("Sesudah log1p")
            tampil(fig)
        st.caption("log1p = log(1 + x) aman untuk nilai 0 dan memampatkan ekor panjang sehingga distribusi mendekati simetris.")

    with st.expander("4. Pencilan"):
        st.dataframe(iqr_table(Xtr, NUM_COLS), hide_index=True)
        st.info("Pencilan tidak dihapus karena merupakan pelanggan besar yang sah. Transformasi log1p dan standardisasi "
                "meredam pengaruhnya, dan model berbasis pohon tidak sensitif terhadapnya.")

    with st.expander("5. Encoding dan scaling"):
        enc = pd.get_dummies(Xtr["Region"].map(WILAYAH)).astype(int)
        scaled = pd.DataFrame(StandardScaler().fit_transform(np.log1p(Xtr[NUM_COLS])), columns=NUM_COLS)
        a, b = st.columns(2)
        with a:
            st.markdown("**One-hot Region**")
            st.dataframe(pd.concat([Xtr["Region"].head(6).reset_index(drop=True), enc.head(6).reset_index(drop=True)], axis=1))
        with b:
            st.markdown("**Standardisasi setelah log1p**")
            st.dataframe(scaled.describe().loc[["mean", "std"]].round(2))
        st.code('''num_pipe = Pipeline([("log", FunctionTransformer(np.log1p)),
                     ("skala", StandardScaler())])
preprocess = ColumnTransformer([("num", num_pipe, num_cols),
                                ("reg", OneHotEncoder(handle_unknown="ignore"), ["Region"])])''', language="python")

    with st.expander("6. Penanganan ketidakseimbangan kelas", expanded=True):
        cnt = ytr.map(LABELS).value_counts()
        st.write(f"Rasio kelas pada data latih **{cnt.max() / cnt.min():.2f} : 1**. Penanganan yang dipakai: `stratify` saat split, "
                 "`class_weight='balanced'` pada model yang mendukungnya, serta evaluasi dengan Recall, F1, ROC-AUC, dan PR-AUC.")
        if st.button("Bandingkan strategi (Random Forest)"):
            st.dataframe(eksperimen_imbalance().set_index("Strategi").style.format(
                {c: "{:.3f}" for c in ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]}))
            st.caption("Class weight dipilih karena tidak menggandakan data sehingga aman untuk cross-validation.")


# ============================ 5. PCA ============================
def page_pca():
    evr, load, pc2, ysplit = get_pca()
    cum = np.cumsum(evr)
    n = len(evr)
    k90, k95 = int(np.argmax(cum >= 0.90) + 1), int(np.argmax(cum >= 0.95) + 1)
    st.title("Reduksi Dimensi dengan PCA")
    st.caption("Pipeline bebas leakage: log1p + scaling + one-hot -> PCA -> model. Semua fit hanya pada data latih.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitur sebelum PCA", n)
    c2.metric("Komponen untuk 90% varians", k90, f"-{(1 - k90 / n) * 100:.0f}% dimensi", delta_color="off")
    c3.metric("Komponen untuk 95% varians", k95, f"-{(1 - k95 / n) * 100:.0f}% dimensi", delta_color="off")
    c4.metric("Varians PC1 + PC2", f"{evr[:2].sum() * 100:.1f}%")

    t1, t2, t3, t4 = st.tabs(["Scree Plot", "Interpretasi Komponen", "Benchmark Model", "Kesimpulan PCA"])
    with t1:
        k = st.slider("Pilih jumlah komponen", 1, n, k95)
        a, b = st.columns(2)
        a.metric("Varians yang dipertahankan", f"{cum[k - 1] * 100:.1f}%")
        b.metric("Pengurangan dimensi", f"{(1 - k / n) * 100:.0f}%")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        x = np.arange(1, n + 1)
        ax.bar(x, evr, color="steelblue", label="Varians per komponen")
        ax.plot(x, cum, "o-", color="darkorange", label="Kumulatif")
        ax.axvline(k, color="red", ls="--", label=f"k = {k}")
        ax.axhline(0.95, color="gray", ls=":")
        ax.set_xlabel("Komponen utama")
        ax.set_ylabel("Proporsi varians")
        ax.legend()
        tampil(fig)
    with t2:
        st.write("Fitur dengan *loading* terbesar menentukan makna tiap komponen.")
        kol = st.columns(3)
        for i in range(3):
            top = load.iloc[i].abs().sort_values(ascending=False).head(3).index.tolist()
            with kol[i]:
                st.markdown(f"**PC{i + 1}** ({evr[i] * 100:.1f}%)")
                st.caption("Dominan: " + ", ".join(top))
                st.dataframe(load.iloc[i].round(3).rename("Loading"))
        fig, ax = plt.subplots(figsize=(7, 3.5))
        sns.heatmap(load.iloc[:4], annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
        tampil(fig)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for v, lab, col in [(0, "Horeca", "#1f77b4"), (1, "Retail", "#d62728")]:
            ax.scatter(pc2[ysplit == v, 0], pc2[ysplit == v, 1], s=14, alpha=0.6, label=lab, color=col)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend()
        tampil(fig)
        st.caption("Proyeksi 2D menunjukkan pemisahan Horeca dan Retail sudah terlihat, tetapi masih ada daerah tumpang tindih.")
    with t3:
        model = st.selectbox("Lihat benchmark untuk model", MODEL_NAMES, index=0)
        b = get_pca_bench(model)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        b.set_index("Praproses")[["Accuracy", "F1", "ROC-AUC"]].plot(kind="bar", ax=ax)
        ax.set_ylim(0.5, 1)
        ax.set_xlabel("")
        plt.xticks(rotation=20)
        tampil(fig)
        st.dataframe(b.style.format({c: "{:.4f}" for c in ["Accuracy", "F1", "ROC-AUC"]}), hide_index=True)
        st.caption("Skor adalah rata-rata 5-fold cross-validation pada data latih.")
    with t4:
        b = get_pca_bench("Logistic Regression").set_index("Praproses")
        best_p = b["F1"].idxmax()
        st.markdown(
            f"- **Reduksi dimensi:** {n} kolom (setelah one-hot) menjadi {k90} komponen (90% varians) atau {k95} komponen (95%).\n"
            f"- **Kinerja:** pada Logistic Regression, F1 CV tanpa PCA = {b.loc['Tanpa PCA', 'F1']:.3f}; skenario terbaik = **{best_p}** "
            f"(F1 {b.loc[best_p, 'F1']:.3f}).\n"
            "- **PCA 2 komponen** hanya layak untuk visualisasi.")
        st.info("Fitur pengeluaran saling berkorelasi (Grocery, Milk, Detergents_Paper), sehingga PCA wajar dipakai untuk meringkasnya. "
                "Namun komponen utama sulit dijelaskan, jadi model prediksi memakai **fitur asli** agar input pengguna tetap bermakna.")


# ============================ 6. MODELLING & EVALUASI ============================
def page_modelling():
    Xtr, Xte, ytr, yte = get_split()
    probas = get_probas()
    tabel = tabel_uji()
    best = tabel.loc[0, "Model"]
    st.title("Modelling & Evaluasi")
    st.caption("Enam algoritma klasifikasi dibandingkan pada data uji (20%) dengan metrik yang relevan untuk data tidak seimbang.")

    alasan = pd.DataFrame({"Algoritma": MODEL_NAMES, "Alasan dipilih": [
        "Baseline parametrik, koefisien mudah diinterpretasi", "Berbasis jarak, menangkap pola lokal",
        "Batas keputusan non-linear (kernel RBF)", "Aturan if-then yang mudah dijelaskan",
        "Ensemble bagging, stabil dan tahan overfitting", "Ensemble boosting, standar untuk data tabular"]})
    with st.expander("Enam algoritma yang dipakai"):
        st.dataframe(alasan, hide_index=True)

    mb = tabel.iloc[0]
    st.success(f"Model terbaik berdasarkan F1 (kelas Retail): **{best}** (F1 {mb['F1']:.3f}, Recall {mb['Recall']:.3f}, ROC-AUC {mb['ROC-AUC']:.3f}).")

    t1, t2, t3, t4, t5 = st.tabs(["Perbandingan", "Confusion Matrix", "Kurva ROC & PR", "Cross-validation", "Tuning Threshold"])
    with t1:
        st.dataframe(tabel.set_index("Model").style.format("{:.4f}").highlight_max(axis=0, color="#CFE0FB"))
        st.bar_chart(tabel.set_index("Model")[["Accuracy", "F1", "ROC-AUC"]], horizontal=True)
        st.caption("Fokus pada Recall, F1, dan ROC-AUC untuk kelas Retail.")
    with t2:
        pilih = st.selectbox("Pilih model", MODEL_NAMES, index=MODEL_NAMES.index(best), key="cm")
        norm = st.checkbox("Normalisasi per baris")
        pred = (probas[pilih] >= 0.5).astype(int)
        a, b = st.columns(2)
        with a:
            fig, ax = plt.subplots(figsize=(4.5, 4))
            ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=list(LABELS.values()),
                                                    normalize="true" if norm else None, cmap="Blues", ax=ax)
            tampil(fig)
        with b:
            tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
            st.metric("TP - Retail terdeteksi benar", int(tp))
            st.metric("FN - Retail yang terlewat", int(fn), help="Pelanggan Retail yang diprediksi Horeca")
            st.metric("FP - Horeca salah ditandai Retail", int(fp))
            st.metric("TN - Horeca terdeteksi benar", int(tn))
    with t3:
        dipilih = st.multiselect("Model yang ditampilkan", MODEL_NAMES, default=MODEL_NAMES)
        if dipilih:
            a, b = st.columns(2)
            with a:
                fig, ax = plt.subplots(figsize=(5, 4))
                for n in dipilih:
                    RocCurveDisplay.from_predictions(yte, probas[n], name=n, ax=ax)
                ax.plot([0, 1], [0, 1], "k--", lw=0.8)
                ax.legend(fontsize=7)
                ax.set_title("Kurva ROC")
                tampil(fig)
            with b:
                fig, ax = plt.subplots(figsize=(5, 4))
                for n in dipilih:
                    PrecisionRecallDisplay.from_predictions(yte, probas[n], name=n, ax=ax)
                ax.legend(fontsize=7)
                ax.set_title("Kurva Precision-Recall")
                tampil(fig)
        else:
            st.info("Pilih minimal satu model.")
    with t4:
        st.write("Stratified 5-Fold pada data latih, menampilkan rata-rata dan simpangan baku.")
        cv = get_cv()
        rows = []
        for n in MODEL_NAMES:
            s = cv[cv["Model"] == n]
            rows.append({"Model": n, **{k.capitalize().replace("_auc", "-AUC"): f"{s[k].mean():.4f} ± {s[k].std():.4f}" for k in SCORING}})
        st.dataframe(pd.DataFrame(rows).set_index("Model"))
        fig, ax = plt.subplots(figsize=(7, 3.6))
        sns.boxplot(data=cv, x="f1", y="Model", ax=ax)
        ax.set_xlabel("F1 per fold")
        tampil(fig)
    with t5:
        st.write("Threshold dicari dari **prediksi out-of-fold data latih** (bukan data uji) agar tidak bocor, lalu diuji di data uji.")
        pilih = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best), key="th")
        curve = kurva_threshold(pilih)
        opt = float(curve.loc[curve["F1"].idxmax(), "Threshold"])
        thr = st.slider("Threshold klasifikasi", 0.05, 0.95, 0.50, 0.01)
        a, b = st.columns(2)
        with a:
            st.line_chart(curve.set_index("Threshold")[["Precision", "Recall", "F1"]])
        with b:
            cmp = pd.DataFrame({"Default (0,50)": metrik(yte, probas[pilih], 0.5),
                                f"Optimal ({opt:.2f})": metrik(yte, probas[pilih], opt),
                                f"Pilihan Anda ({thr:.2f})": metrik(yte, probas[pilih], thr)}).T
            st.dataframe(cmp[["Accuracy", "Precision", "Recall", "F1"]].round(4))
            st.caption("Menurunkan threshold menaikkan Recall Retail tetapi menurunkan Precision.")


# ============================ 7. PREDIKSI ============================
def page_prediksi():
    st.title("Prediksi Saluran Pelanggan")
    st.caption("Prediksi satu pelanggan lewat formulir, atau banyak pelanggan sekaligus lewat unggah CSV.")
    a, b = st.columns(2)
    nama_model = a.selectbox("Model yang dipakai", MODEL_NAMES, index=MODEL_NAMES.index(tabel_uji().loc[0, "Model"]),
                             help="Model terbaik berdasarkan F1 dipilih secara bawaan.")
    ambang = b.slider("Threshold Retail", 0.1, 0.9, 0.5, 0.05)
    model = model_penuh(nama_model)
    tab1, tab2 = st.tabs(["Satu Pelanggan", "Massal (CSV)"])

    with tab1:
        CONTOH = {
            "Isi manual (nilai mendekati median)": {},
            "Contoh: pola Horeca": {"Region": 3, "Fresh": 22000, "Milk": 3000, "Grocery": 3500, "Frozen": 3000, "Detergents_Paper": 500, "Delicassen": 1500},
            "Contoh: pola Retail": {"Region": 3, "Fresh": 3000, "Milk": 12000, "Grocery": 18000, "Frozen": 1000, "Detergents_Paper": 8000, "Delicassen": 1500},
        }
        contoh = st.selectbox("Profil awal", list(CONTOH))
        d = {"Region": 3, "Fresh": 8500, "Milk": 3600, "Grocery": 4750, "Frozen": 1500, "Detergents_Paper": 800, "Delicassen": 950}
        d.update(CONTOH[contoh])
        k = contoh[:12].replace(" ", "_").replace(":", "")
        with st.form("form_prediksi"):
            c1, c2 = st.columns(2)
            region = c1.selectbox("Wilayah (Region)", [1, 2, 3], index=d["Region"] - 1, format_func=lambda x: WILAYAH[x], key=f"{k}_r")
            fresh = c1.number_input("Fresh", 0, 120000, int(d["Fresh"]), key=f"{k}_f")
            milk = c1.number_input("Milk", 0, 80000, int(d["Milk"]), key=f"{k}_m")
            grocery = c1.number_input("Grocery", 0, 100000, int(d["Grocery"]), key=f"{k}_g")
            frozen = c2.number_input("Frozen", 0, 70000, int(d["Frozen"]), key=f"{k}_fr")
            deterjen = c2.number_input("Detergents_Paper", 0, 45000, int(d["Detergents_Paper"]), key=f"{k}_d")
            delic = c2.number_input("Delicassen", 0, 50000, int(d["Delicassen"]), key=f"{k}_de")
            kirim = st.form_submit_button("Prediksi", type="primary")
        if kirim:
            baris = pd.DataFrame([{"Region": region, "Fresh": fresh, "Milk": milk, "Grocery": grocery, "Frozen": frozen,
                                   "Detergents_Paper": deterjen, "Delicassen": delic}])[FITUR]
            proba = float(model.predict_proba(siapkan_X(baris))[0, 1])
            st.divider()
            st.subheader(f"Hasil prediksi - {nama_model}")
            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilitas Retail", f"{proba * 100:.1f}%")
            m2.metric("Threshold", f"{ambang:.2f}")
            m3.metric("Keputusan", "RETAIL" if proba >= ambang else "HORECA")
            st.progress(min(max(proba, 0.0), 1.0), text="Probabilitas Retail")
            if proba >= ambang:
                st.info("Pelanggan ini diprediksi **Retail**.")
            else:
                st.success("Pelanggan ini diprediksi **Horeca**.")
            with st.expander("Bandingkan dengan semua model"):
                rows = []
                for n in MODEL_NAMES:
                    pr = float(model_penuh(n).predict_proba(siapkan_X(baris))[0, 1])
                    rows.append({"Model": n, "Probabilitas Retail (%)": round(pr * 100, 1), "Prediksi": "Retail" if pr >= ambang else "Horeca"})
                st.dataframe(pd.DataFrame(rows).set_index("Model"))
            st.caption("Hasil prediksi adalah estimasi statistik untuk pembelajaran, bukan kepastian.")

    with tab2:
        with st.expander("Kolom yang dibutuhkan"):
            st.write(", ".join(f"`{c}`" for c in FITUR))
            st.caption("Kolom lain (mis. Channel) boleh ada dan akan dibawa ke hasil. Format sama dengan Wholesale_customers_data.csv.")
            st.download_button("Download template CSV", df[FITUR].head(10).to_csv(index=False).encode("utf-8"),
                               file_name="template_pelanggan.csv", mime="text/csv")
        file = st.file_uploader("Unggah file CSV", type=["csv"])
        pakai_contoh = st.checkbox("Tidak punya file? Pakai 50 baris contoh dari dataset")
        data = None
        if file is not None:
            try:
                data = pd.read_csv(file)
            except Exception as e:
                st.error(f"File tidak dapat dibaca: {e}")
        elif pakai_contoh:
            data = df[["Channel"] + FITUR].sample(50, random_state=7).reset_index(drop=True)
        if data is None:
            st.info("Unggah file CSV atau centang contoh data untuk memulai.")
            return
        hilang = [c for c in FITUR if c not in data.columns]
        if hilang:
            st.error("Kolom berikut tidak ada di file: " + ", ".join(hilang))
            return
        X = siapkan_X(data)
        if X.isna().any().any():
            st.warning("Ada nilai kosong/non-angka pada kolom fitur. Baris tersebut diisi nilai 0 sementara untuk prediksi.")
            X = X.fillna(0)
        proba = model.predict_proba(X)[:, 1]
        label = (proba >= ambang).astype(int)
        out = data.copy()
        out["Probabilitas Retail"] = proba.round(4)
        out["Prediksi"] = pd.Series(label, index=out.index).map(LABELS)
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah pelanggan", f"{len(out):,}")
        c2.metric("Diprediksi Retail", f"{int(label.sum()):,}")
        c3.metric("Persentase Retail", f"{label.mean() * 100:.1f}%")
        if "Channel" in data.columns:
            yt = (pd.to_numeric(data["Channel"], errors="coerce") == 2).astype(int)
            st.subheader("Kecocokan dengan label asli (kolom Channel ada di file)")
            d1, d2, d3 = st.columns(3)
            d1.metric("Accuracy", f"{accuracy_score(yt, label):.3f}")
            d2.metric("Recall Retail", f"{recall_score(yt, label):.3f}")
            d3.metric("F1", f"{f1_score(yt, label):.3f}")
            st.caption("Jika file berisi data yang dipakai melatih model, angka ini lebih optimistis daripada hasil pada data uji.")
        t1, t2 = st.tabs(["Tabel hasil", "Sebaran probabilitas"])
        with t1:
            awal = [c for c in ["Channel"] if c in out.columns]
            st.dataframe(out[awal + ["Probabilitas Retail", "Prediksi"] + FITUR].sort_values("Probabilitas Retail", ascending=False).head(200))
            st.download_button("Download hasil prediksi (CSV)", out.to_csv(index=False).encode("utf-8"),
                               file_name="hasil_prediksi_saluran.csv", mime="text/csv")
        with t2:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.hist(proba, bins=20, color="steelblue", edgecolor="white")
            ax.axvline(ambang, color="red", ls="--", label=f"threshold {ambang:.2f}")
            ax.set_xlabel("Probabilitas Retail")
            ax.legend()
            tampil(fig)


# ============================ 8. KESIMPULAN ============================
def page_kesimpulan():
    tabel = tabel_uji()
    mb = tabel.iloc[0]
    evr = get_pca()[0]
    cum = np.cumsum(evr)
    k90, k95 = int(np.argmax(cum >= 0.90) + 1), int(np.argmax(cum >= 0.95) + 1)
    mh, mr = df[df["target"] == 0], df[df["target"] == 1]
    st.title("Kesimpulan & Saran")

    st.subheader("Kesimpulan")
    st.markdown(
        f"1. **Model terbaik** berdasarkan F1 kelas Retail adalah **{mb['Model']}** dengan F1 {mb['F1']:.3f}, Recall {mb['Recall']:.3f}, "
        f"Precision {mb['Precision']:.3f}, dan ROC-AUC {mb['ROC-AUC']:.3f}.\n"
        f"2. Akurasi ({mb['Accuracy']:.3f}) tampak tinggi tetapi tidak cukup karena kelas tidak seimbang; **Recall** "
        f"menunjukkan model menangkap {mb['Recall'] * 100:.0f}% pelanggan Retail yang sebenarnya.\n"
        f"3. **Karakter pelanggan:** Retail membelanjakan Grocery rata-rata {mr['Grocery'].mean():,.0f} (Horeca {mh['Grocery'].mean():,.0f}), "
        f"sedangkan Horeca lebih banyak belanja Fresh ({mh['Fresh'].mean():,.0f} vs {mr['Fresh'].mean():,.0f}).\n"
        "4. Fitur pengeluaran sangat menceng ke kanan, sehingga transformasi **log1p** dan standardisasi menjadi langkah kunci preprocessing.\n"
        f"5. **PCA** memadatkan {len(evr)} fitur menjadi {k90}-{k95} komponen (90-95% varians), namun tidak meningkatkan kinerja secara berarti "
        "dan menyulitkan interpretasi. Karena itu model prediksi memakai fitur asli.\n"
        "6. Menurunkan *threshold* meningkatkan Recall Retail tetapi menurunkan Precision, sehingga pilihannya bergantung pada tujuan penggunaan.")

    st.subheader("Perbandingan ringkas enam model")
    st.dataframe(tabel.set_index("Model")[["Recall", "F1", "ROC-AUC"]].style.format("{:.3f}"))

    st.subheader("Saran")
    st.markdown(
        "- Tambahkan **feature engineering**, misalnya proporsi tiap kategori terhadap total belanja (Grocery / total) dan rasio Fresh terhadap Grocery.\n"
        "- Lakukan **hyperparameter tuning** (GridSearchCV/RandomizedSearchCV) pada model terbaik.\n"
        "- Kumpulkan **lebih banyak data**, karena 440 pelanggan relatif kecil dan hasil bisa berubah antar split.\n"
        "- Gunakan threshold lebih rendah bila lebih penting menjaring pelanggan Retail (Recall tinggi), misalnya untuk kampanye khusus Retail.")

    st.subheader("Keterbatasan")
    st.markdown(
        "- Data berasal dari satu distributor di Portugal sehingga belum tentu berlaku untuk wilayah atau pasar lain.\n"
        "- Satuan moneter pengeluaran tidak dijelaskan rinci pada sumber data.\n"
        "- Model memprediksi **kemungkinan**, bukan sebab-akibat, dan hanya untuk pembelajaran.")


halaman = {
    "Pengantar": [
        st.Page(page_beranda, title="Beranda", icon=":material/home:", url_path="beranda", default=True),
        st.Page(page_dataset, title="Tentang Dataset", icon=":material/database:", url_path="dataset"),
        st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:", url_path="eda"),
    ],
    "Pengolahan & Model": [
        st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:", url_path="preprocessing"),
        st.Page(page_pca, title="Reduksi Dimensi (PCA)", icon=":material/scatter_plot:", url_path="pca"),
        st.Page(page_modelling, title="Modelling & Evaluasi", icon=":material/model_training:", url_path="modelling"),
    ],
    "Penerapan": [
        st.Page(page_prediksi, title="Prediksi (Satu & Massal)", icon=":material/upload_file:", url_path="prediksi"),
        st.Page(page_kesimpulan, title="Kesimpulan & Saran", icon=":material/task_alt:", url_path="kesimpulan"),
    ],
}
nav = st.navigation(halaman)
with st.sidebar:
    st.caption(f"Tugas Machine Learning - {NAMA_KELOMPOK}  \n{KAMPUS}")
nav.run()

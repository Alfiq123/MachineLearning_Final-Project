import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN & KONSTANTA
# ==========================================================
st.set_page_config(
    page_title="UAS Machine Learning - Kelompok A9",
    page_icon="📊",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
WS_DEFAULT_PATH = BASE_DIR / "Wholesale customers data.csv"
ADABOOST_MODEL_PATH = BASE_DIR / "adaboost_model.joblib"
ADABOOST_EVAL_PATH = BASE_DIR / "adaboost_eval.json"

WS_FEATURES = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
BN_FEATURES = ["variance", "skewness", "curtosis", "entropy"]

CHANNEL_MAP = {1: "Horeca (Hotel/Resto/Kafe)", 2: "Retail"}
REGION_MAP = {1: "Lisbon", 2: "Oporto", 3: "Other"}


# ==========================================================
# FUNGSI PEMUATAN DATA & MODEL (DI-CACHE)
# ==========================================================
@st.cache_data
def load_default_wholesale() -> pd.DataFrame:
    return pd.read_csv(WS_DEFAULT_PATH)


@st.cache_resource
def load_adaboost_model():
    return joblib.load(ADABOOST_MODEL_PATH)


@st.cache_data
def load_adaboost_eval() -> dict:
    with open(ADABOOST_EVAL_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def set_banknote_sample(variance: float, skewness: float, curtosis: float, entropy: float):
    st.session_state["bn_variance"] = variance
    st.session_state["bn_skewness"] = skewness
    st.session_state["bn_curtosis"] = curtosis
    st.session_state["bn_entropy"] = entropy


# ==========================================================
# SIDEBAR NAVIGASI
# ==========================================================
st.sidebar.title("🧭 Navigasi")
menu = st.sidebar.radio(
    "Pilih Modul:",
    ["Beranda", "Clustering (DBSCAN)", "Classification (AdaBoost)"],
)

st.sidebar.divider()
st.sidebar.markdown(
    """
    **Identitas Penugasan**
    - **Kelas / Kelompok:** 3A / A9
    - **Clustering:** DBSCAN *(Wholesale Customers)*
    - **Classification:** AdaBoost *(Banknote Authentication)*
    - **Dosen:** Danar Putra Pamungkas, M.Kom
    """
)


# ==========================================================
# HALAMAN 1: BERANDA
# ==========================================================
if menu == "Beranda":
    st.title("📊 Aplikasi Pemodelan Machine Learning")
    st.subheader("Proyek UAS – Kelompok A9 (Kelas 3A, Teknik Informatika)")

    st.write(
        "Aplikasi ini mengintegrasikan dua alur pemodelan Machine Learning sesuai "
        "penugasan UAS: **Clustering pelanggan grosir menggunakan DBSCAN** dan "
        "**Classification keaslian uang kertas menggunakan AdaBoost**."
    )

    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("### 🧩 Modul Clustering")
            st.markdown(
                """
                - **Algoritma:** DBSCAN
                - **Dataset:** *Wholesale Customers* (440 data)
                - **Fitur Utama:** 6 fitur pengeluaran produk (`Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`)
                - **Kolom Interpretasi:** `Channel` dan `Region` *(tidak dipakai untuk clustering)*
                - **Mode Proses:** **Batch** (sekumpulan data / clustering ulang)
                """
            )
            if WS_DEFAULT_PATH.exists():
                st.success("Dataset bawaan tersedia.")
            else:
                st.error("File `Wholesale customers data.csv` belum ditemukan.")

    with col2:
        with st.container(border=True):
            st.markdown("### 💵 Modul Classification")
            st.markdown(
                """
                - **Algoritma:** AdaBoost (*Adaptive Boosting*)
                - **Dataset:** *Banknote Authentication*
                - **Fitur Input:** `variance`, `skewness`, `curtosis`, `entropy`
                - **Target:** `0` = Uang Asli, `1` = Uang Palsu
                - **Mode Proses:** Prediksi satu data, batch CSV/TXT, & evaluasi model
                """
            )
            if ADABOOST_MODEL_PATH.exists() and ADABOOST_EVAL_PATH.exists():
                eval_info = load_adaboost_eval()
                st.success(
                    f"Model siap digunakan — Akurasi uji: **{eval_info['accuracy'] * 100:.2f}%**"
                )
            else:
                st.error(
                    "File `adaboost_model.joblib` atau `adaboost_eval.json` belum ditemukan."
                )

    st.info(
        "**Catatan Teknis Penting:** Algoritma DBSCAN bekerja dengan mengelompokkan "
        "sekumpulan data secara **batch** berdasarkan kepadatan. Aplikasi ini **tidak** "
        "mengklaim DBSCAN dapat memprediksi satu data baru secara langsung; setiap kali "
        "dataset atau parameter diubah, aplikasi melakukan **clustering ulang** pada seluruh data."
    )

    with st.expander("👥 Daftar Anggota Kelompok (Silakan Sesuaikan)"):
        st.markdown(
            """
            1. [Nama Anggota 1] – [NPM] – [Peran]
            2. [Nama Anggota 2] – [NPM] – [Peran]
            3. [Nama Anggota 3] – [NPM] – [Peran]
            4. [Nama Anggota 4] – [NPM] – [Peran]
            5. [Nama Anggota 5] – [NPM] – [Peran]
            """
        )


# ==========================================================
# HALAMAN 2: CLUSTERING (DBSCAN)
# ==========================================================
elif menu == "Clustering (DBSCAN)":
    st.title("🧩 Modul Clustering: DBSCAN")
    st.caption("Segmentasi Pelanggan Grosir (*Wholesale Customers Dataset*)")

    st.warning(
        "**Mekanisme Pemrosesan Batch:** DBSCAN tidak mendukung prediksi satu data baru "
        "secara langsung tanpa mekanisme tambahan. Modul ini menjalankan **clustering ulang "
        "secara batch** pada seluruh baris dataset yang dipilih atau diunggah."
    )

    # Sumber data
    col_src, col_param = st.columns([1.2, 1])
    with col_src:
        sumber_data = st.radio(
            "Pilih Sumber Data:",
            ["Gunakan dataset bawaan (Wholesale Customers)", "Upload file CSV sendiri"],
            horizontal=True,
        )

        df_input = None
        if sumber_data.startswith("Gunakan"):
            if not WS_DEFAULT_PATH.exists():
                st.error(
                    "File `Wholesale customers data.csv` tidak ditemukan di folder aplikasi."
                )
                st.stop()
            df_input = load_default_wholesale().copy()
        else:
            uploaded_ws = st.file_uploader(
                "Upload file CSV (wajib memiliki 6 kolom pengeluaran produk)",
                type=["csv"],
                key="ws_uploader",
            )
            st.caption(f"Kolom wajib: `{', '.join(WS_FEATURES)}`")
            if uploaded_ws is None:
                st.info("Silakan unggah file CSV untuk menjalankan clustering batch.")
                st.stop()
            try:
                df_input = pd.read_csv(uploaded_ws)
            except Exception as e:
                st.error(f"Gagal membaca file CSV: {e}")
                st.stop()

    # Validasi kolom wajib
    missing_cols = [c for c in WS_FEATURES if c not in df_input.columns]
    if missing_cols:
        st.error(
            f"Kolom wajib tidak ditemukan pada file CSV: `{', '.join(missing_cols)}`. "
            "Pastikan nama kolom sesuai (termasuk ejaan `Delicassen`)."
        )
        st.stop()

    # Bersihkan nilai non-numerik / kosong di 6 fitur
    for col in WS_FEATURES:
        df_input[col] = pd.to_numeric(df_input[col], errors="coerce")
    jml_awal = len(df_input)
    df_ws = df_input.dropna(subset=WS_FEATURES).reset_index(drop=True)
    if len(df_ws) < jml_awal:
        st.warning(
            f"Sebanyak {jml_awal - len(df_ws)} baris dengan nilai kosong/tidak valid "
            "pada fitur pengeluaran dihapus sebelum proses clustering."
        )

    if len(df_ws) < 3:
        st.error("Minimal diperlukan 3 baris data valid untuk menjalankan DBSCAN dan PCA 2D.")
        st.stop()

    with col_param:
        st.markdown("**Parameter DBSCAN & Preprocessing**")
        eps = st.slider(
            "eps (radius ketetanggaan)",
            min_value=0.30,
            max_value=2.50,
            value=1.10,
            step=0.05,
            help="Jarak maksimum antar dua titik agar dianggap bertetangga. Default 1.10 dari hasil eksperimen.",
        )
        min_samples = st.slider(
            "min_samples (jumlah titik minimum)",
            min_value=3,
            max_value=min(20, len(df_ws)),
            value=min(10, len(df_ws)),
            step=1,
            help="Jumlah minimum titik dalam radius eps untuk membentuk inti cluster. Default 10 dari hasil eksperimen.",
        )
        use_log = st.checkbox(
            "Terapkan transformasi log1p sebelum StandardScaler",
            value=True,
            help="Membantu meredam kemiringan (skewness) dan outlier ekstrem pada angka pengeluaran.",
        )

    # Preprocessing
    X_raw = df_ws[WS_FEATURES].copy()
    applied_log = False
    if use_log:
        if (X_raw < 0).any().any():
            st.warning(
                "Terdapat nilai negatif pada data unggahan sehingga transformasi `log1p` "
                "dilewati secara otomatis. Hanya `StandardScaler` yang diterapkan."
            )
            X_proc = X_raw.copy()
        else:
            X_proc = np.log1p(X_raw)
            applied_log = True
    else:
        X_proc = X_raw.copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_proc)

    # Proses DBSCAN (batch)
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(X_scaled)
    df_result = df_ws.copy()
    df_result["Cluster"] = labels

    mask = labels != -1
    n_clusters = len(set(labels[mask]))
    n_noise = int((labels == -1).sum())
    pct_noise = n_noise / len(df_result) * 100

    if n_clusters >= 2 and mask.sum() > n_clusters:
        sil_score = float(silhouette_score(X_scaled[mask], labels[mask]))
        sil_text = f"{sil_score:.4f}"
    else:
        sil_score = None
        sil_text = "N/A"

    # Ringkasan metrik
    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Data Diproses", f"{len(df_result)} baris")
    m2.metric("Jumlah Cluster (tanpa noise)", f"{n_clusters}")
    m3.metric("Data Noise (-1)", f"{n_noise} ({pct_noise:.2f}%)")
    m4.metric("Silhouette Score (non-noise)", sil_text)

    if sil_score is None:
        st.info(
            "Silhouette Score tidak dapat dihitung karena jumlah cluster non-noise kurang dari 2. "
            "Coba geser parameter `eps` atau `min_samples`."
        )
    elif sil_score < 0.3:
        st.caption(
            "Catatan: Nilai Silhouette Score tergolong rendah (< 0.3), yang menunjukkan batas "
            "antarkelompok kurang tegas atau kepadatan data antar pelanggan saling berdekatan."
        )

    prep_desc = "log1p + StandardScaler" if applied_log else "StandardScaler"
    st.caption(
        f"Konfigurasi aktif: `eps={eps}`, `min_samples={min_samples}`, preprocessing: `{prep_desc}`."
    )

    # Tab hasil
    tab_vis, tab_summary, tab_data = st.tabs(
        ["📈 Visualisasi", "📋 Ringkasan Karakteristik", "🗂️ Data Berlabel & Unduh"]
    )

    with tab_vis:
        c_left, c_right = st.columns([1.3, 1])

        with c_left:
            pca = PCA(n_components=2, random_state=42)
            X_pca = pca.fit_transform(X_scaled)
            var_pc1 = pca.explained_variance_ratio_[0] * 100
            var_pc2 = pca.explained_variance_ratio_[1] * 100

            fig_pca, ax_pca = plt.subplots(figsize=(7, 5))
            for lbl in sorted(df_result["Cluster"].unique()):
                sub_mask = labels == lbl
                if lbl == -1:
                    ax_pca.scatter(
                        X_pca[sub_mask, 0],
                        X_pca[sub_mask, 1],
                        label=f"Noise (-1) [n={sub_mask.sum()}]",
                        c="gray",
                        marker="x",
                        alpha=0.75,
                        s=45,
                    )
                else:
                    ax_pca.scatter(
                        X_pca[sub_mask, 0],
                        X_pca[sub_mask, 1],
                        label=f"Cluster {lbl} [n={sub_mask.sum()}]",
                        alpha=0.8,
                        s=45,
                    )
            ax_pca.set_title(
                f"Visualisasi Cluster DBSCAN (PCA 2D)\n"
                f"Total varians dijelaskan: {var_pc1 + var_pc2:.2f}%"
            )
            ax_pca.set_xlabel(f"PCA 1 ({var_pc1:.2f}%)")
            ax_pca.set_ylabel(f"PCA 2 ({var_pc2:.2f}%)")
            ax_pca.legend()
            ax_pca.grid(True, linestyle="--", alpha=0.4)
            fig_pca.tight_layout()
            st.pyplot(fig_pca)
            plt.close(fig_pca)

        with c_right:
            counts = df_result["Cluster"].value_counts().sort_index()
            nama_label = [
                "Noise (-1)" if idx == -1 else f"Cluster {idx}"
                for idx in counts.index
            ]
            warna_bar = ["gray" if idx == -1 else "#2E86AB" for idx in counts.index]

            fig_bar, ax_bar = plt.subplots(figsize=(5.5, 4.5))
            bars = ax_bar.bar(nama_label, counts.values, color=warna_bar)
            for bar, val in zip(bars, counts.values):
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    str(val),
                    ha="center",
                    va="bottom",
                    fontweight="bold",
                )
            ax_bar.set_title("Jumlah Anggota Tiap Cluster")
            ax_bar.set_ylabel("Jumlah Pelanggan")
            ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
            fig_bar.tight_layout()
            st.pyplot(fig_bar)
            plt.close(fig_bar)

        with st.expander("📐 Lihat Grafik K-Distance (Bantu Memilih eps)"):
            k_nn = min(min_samples, len(X_scaled))
            nn = NearestNeighbors(n_neighbors=k_nn)
            nn.fit(X_scaled)
            distances, _ = nn.kneighbors(X_scaled)
            k_dist = np.sort(distances[:, -1])

            fig_kd, ax_kd = plt.subplots(figsize=(8, 3.8))
            ax_kd.plot(k_dist, color="#1D3557", linewidth=2)
            ax_kd.axhline(
                y=eps, color="crimson", linestyle="--", label=f"eps aktif = {eps}"
            )
            ax_kd.set_title(f"K-Distance Graph (k = {k_nn})")
            ax_kd.set_xlabel("Indeks Data (diurutkan)")
            ax_kd.set_ylabel(f"Jarak ke tetangga ke-{k_nn}")
            ax_kd.legend()
            ax_kd.grid(True, linestyle="--", alpha=0.4)
            fig_kd.tight_layout()
            st.pyplot(fig_kd)
            plt.close(fig_kd)
            st.caption(
                "Titik lengkungan tajam ('siku') pada grafik menunjukkan perkiraan nilai "
                "`eps` yang baik sebagai batas antara area padat dan noise."
            )

    with tab_summary:
        st.markdown("#### Rata-rata Pengeluaran Asli per Cluster (termasuk `-1 = Noise`)")
        st.dataframe(
            df_result.groupby("Cluster")[WS_FEATURES].mean().round(2),
            width="stretch",
        )

        st.markdown("#### Median Pengeluaran Asli per Cluster")
        st.dataframe(
            df_result.groupby("Cluster")[WS_FEATURES].median().round(2),
            width="stretch",
        )

        if "Channel" in df_result.columns or "Region" in df_result.columns:
            st.markdown("#### Interpretasi Tambahan (`Channel` & `Region`)")
            st.caption(
                "Kolom `Channel` dan `Region` **tidak digunakan** saat membentuk cluster, "
                "melainkan hanya dipakai untuk membantu membaca karakteristik tiap kelompok."
            )
            c_ch, c_rg = st.columns(2)
            if "Channel" in df_result.columns:
                with c_ch:
                    st.write("**Cross-tab dengan Channel (1=Horeca, 2=Retail)**")
                    ct_ch = pd.crosstab(
                        df_result["Cluster"], df_result["Channel"], margins=True
                    )
                    st.dataframe(ct_ch, width="stretch")
            if "Region" in df_result.columns:
                with c_rg:
                    st.write("**Cross-tab dengan Region (1=Lisbon, 2=Oporto, 3=Other)**")
                    ct_rg = pd.crosstab(
                        df_result["Cluster"], df_result["Region"], margins=True
                    )
                    st.dataframe(ct_rg, width="stretch")

    with tab_data:
        filter_pilihan = ["Semua"] + [
            "Noise (-1)" if c == -1 else f"Cluster {c}"
            for c in sorted(df_result["Cluster"].unique())
        ]
        pilih_filter = st.selectbox("Filter tampilan cluster:", filter_pilihan)
        if pilih_filter == "Semua":
            df_show = df_result
        elif pilih_filter == "Noise (-1)":
            df_show = df_result[df_result["Cluster"] == -1]
        else:
            lbl_num = int(pilih_filter.replace("Cluster ", ""))
            df_show = df_result[df_result["Cluster"] == lbl_num]

        st.dataframe(df_show, width="stretch")

        csv_bytes = df_result.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Seluruh Hasil Clustering (CSV)",
            data=csv_bytes,
            file_name=f"hasil_dbscan_eps{eps}_ms{min_samples}.csv",
            mime="text/csv",
            width="stretch",
        )


# ==========================================================
# HALAMAN 3: CLASSIFICATION (ADABOOST)
# ==========================================================
elif menu == "Classification (AdaBoost)":
    st.title("💵 Modul Classification: AdaBoost")
    st.caption("Deteksi Keaslian Uang Kertas (*Banknote Authentication Dataset*)")

    if not ADABOOST_MODEL_PATH.exists() or not ADABOOST_EVAL_PATH.exists():
        st.error(
            "File model `adaboost_model.joblib` atau ringkasan `adaboost_eval.json` "
            "tidak ditemukan di folder aplikasi. Unduh dari Google Colab lalu letakkan "
            "sejajar dengan `app.py`."
        )
        st.stop()

    model = load_adaboost_model()
    eval_data = load_adaboost_eval()
    ranges = eval_data.get("feature_ranges", {})

    # Inisialisasi state input 1 kali (hindari konflik dengan parameter value)
    defaults = {
        "bn_variance": float(ranges.get("variance", {}).get("median", 0.5)),
        "bn_skewness": float(ranges.get("skewness", {}).get("median", 2.3)),
        "bn_curtosis": float(ranges.get("curtosis", {}).get("median", 0.6)),
        "bn_entropy": float(ranges.get("entropy", {}).get("median", -0.6)),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    tab_single, tab_batch, tab_eval = st.tabs(
        ["🔍 Prediksi Satu Data", "📂 Prediksi Batch (CSV/TXT)", "📊 Ringkasan Evaluasi Model"]
    )

    # ---- TAB 1: PREDIKSI SATU DATA ----
    with tab_single:
        st.markdown("#### Masukkan Nilai Fitur Citra Wavelet Uang Kertas")
        st.caption(
            "Atau klik salah satu tombol contoh di bawah ini untuk mengisi angka secara otomatis saat demo:"
        )
        b1, b2, b3 = st.columns(3)
        b1.button(
            "✅ Contoh Uang Asli (0)",
            on_click=set_banknote_sample,
            args=(3.6216, 8.6661, -2.8073, -0.44699),
            width="stretch",
        )
        b2.button(
            "🚨 Contoh Uang Palsu (1)",
            on_click=set_banknote_sample,
            args=(-1.3971, 3.3191, -1.3927, -1.9948),
            width="stretch",
        )
        b3.button(
            "⚠️ Kasus Sulit (Salah Uji)",
            on_click=set_banknote_sample,
            args=(-1.8584, 7.886, -1.6643, -1.8384),
            width="stretch",
        )

        with st.form("form_prediksi_bn"):
            c1, c2 = st.columns(2)
            with c1:
                variance = st.number_input(
                    "variance",
                    format="%.5f",
                    key="bn_variance",
                    help=(
                        f"Rentang dataset: {ranges.get('variance', {}).get('min', '-')} "
                        f"s.d. {ranges.get('variance', {}).get('max', '-')}"
                    ),
                )
                curtosis = st.number_input(
                    "curtosis",
                    format="%.5f",
                    key="bn_curtosis",
                    help=(
                        f"Rentang dataset: {ranges.get('curtosis', {}).get('min', '-')} "
                        f"s.d. {ranges.get('curtosis', {}).get('max', '-')}"
                    ),
                )
            with c2:
                skewness = st.number_input(
                    "skewness",
                    format="%.5f",
                    key="bn_skewness",
                    help=(
                        f"Rentang dataset: {ranges.get('skewness', {}).get('min', '-')} "
                        f"s.d. {ranges.get('skewness', {}).get('max', '-')}"
                    ),
                )
                entropy = st.number_input(
                    "entropy",
                    format="%.5f",
                    key="bn_entropy",
                    help=(
                        f"Rentang dataset: {ranges.get('entropy', {}).get('min', '-')} "
                        f"s.d. {ranges.get('entropy', {}).get('max', '-')}"
                    ),
                )

            submit = st.form_submit_button(
                "🚀 Prediksi Keaslian Uang", type="primary", width="stretch"
            )

        if submit:
            X_new = pd.DataFrame(
                [
                    {
                        "variance": variance,
                        "skewness": skewness,
                        "curtosis": curtosis,
                        "entropy": entropy,
                    }
                ]
            )
            pred = int(model.predict(X_new)[0])
            proba = model.predict_proba(X_new)[0]
            prob_asli = float(proba[0])
            prob_palsu = float(proba[1])

            st.divider()
            if pred == 0:
                st.success("### Hasil Prediksi: UANG ASLI (Kelas 0)")
            else:
                st.error("### Hasil Prediksi: UANG PALSU (Kelas 1)")

            p1, p2 = st.columns(2)
            p1.metric("Probabilitas Asli (Kelas 0)", f"{prob_asli * 100:.2f}%")
            p1.progress(min(max(prob_asli, 0.0), 1.0))
            p2.metric("Probabilitas Palsu (Kelas 1)", f"{prob_palsu * 100:.2f}%")
            p2.progress(min(max(prob_palsu, 0.0), 1.0))

            st.caption(
                "Catatan: Prediksi ini merupakan keluaran probabilistik model Machine Learning "
                "pada fitur numerik hasil transformasi wavelet (bukan alat verifikasi fisik bank)."
            )

    # ---- TAB 2: PREDIKSI BATCH ----
    with tab_batch:
        st.markdown("#### Upload Sekumpulan Data untuk Diprediksi Sekaligus")
        st.caption(
            "Mendukung file `.csv` dengan header `variance, skewness, curtosis, entropy` "
            "atau file `.txt`/`.csv` tanpa header (seperti `data_banknote_authentication.txt`)."
        )
        uploaded_bn = st.file_uploader(
            "Pilih file CSV atau TXT", type=["csv", "txt"], key="bn_uploader"
        )
        if uploaded_bn is not None:
            try:
                df_batch = pd.read_csv(uploaded_bn)
                if not set(BN_FEATURES).issubset(df_batch.columns):
                    uploaded_bn.seek(0)
                    df_batch = pd.read_csv(uploaded_bn, header=None)
                    if df_batch.shape[1] == 4:
                        df_batch.columns = BN_FEATURES
                    elif df_batch.shape[1] == 5:
                        df_batch.columns = BN_FEATURES + ["class"]
                    else:
                        st.error(
                            "Format tidak dikenali. Pastikan file memiliki 4 kolom fitur "
                            "(variance, skewness, curtosis, entropy) atau 5 kolom (+ class)."
                        )
                        st.stop()

                for col in BN_FEATURES:
                    df_batch[col] = pd.to_numeric(df_batch[col], errors="coerce")
                df_batch = df_batch.dropna(subset=BN_FEATURES).reset_index(drop=True)
                if len(df_batch) == 0:
                    st.error("Tidak ada baris numerik valid yang dapat diprediksi.")
                    st.stop()

                preds = model.predict(df_batch[BN_FEATURES])
                probas = model.predict_proba(df_batch[BN_FEATURES])
                df_out = df_batch.copy()
                df_out["Prediksi_Kelas"] = preds
                df_out["Label_Prediksi"] = np.where(preds == 0, "Asli", "Palsu")
                df_out["Prob_Palsu"] = np.round(probas[:, 1], 4)

                b_m1, b_m2, b_m3 = st.columns(3)
                b_m1.metric("Total Data", f"{len(df_out)}")
                b_m2.metric("Diprediksi Asli (0)", f"{int((preds == 0).sum())}")
                b_m3.metric("Diprediksi Palsu (1)", f"{int((preds == 1).sum())}")

                if "class" in df_batch.columns:
                    y_true = pd.to_numeric(df_batch["class"], errors="coerce")
                    valid_y = y_true.notna()
                    if valid_y.any():
                        batch_acc = accuracy_score(
                            y_true[valid_y].astype(int), preds[valid_y.to_numpy()]
                        )
                        st.info(
                            f"Kolom `class` terdeteksi! Akurasi pada file unggahan ini: "
                            f"**{batch_acc * 100:.2f}%** *(Catatan: gunakan evaluasi data uji di tab sebelah "
                            "untuk menilai performa model secara objektif tanpa data latih).*"
                        )

                st.dataframe(df_out.head(100), width="stretch")
                st.download_button(
                    label="⬇️ Unduh Hasil Prediksi Batch (CSV)",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name="hasil_prediksi_adaboost.csv",
                    mime="text/csv",
                    width="stretch",
                )
            except Exception as e:
                st.error(f"Gagal memproses file unggahan: {e}")

    # ---- TAB 3: RINGKASAN EVALUASI MODEL ----
    with tab_eval:
        st.markdown("#### Metrik Evaluasi pada Data Uji (20% Hold-out)")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Accuracy", f"{eval_data['accuracy'] * 100:.2f}%")
        e2.metric("Precision (Palsu)", f"{eval_data['precision']:.4f}")
        e3.metric("Recall (Palsu)", f"{eval_data['recall']:.4f}")
        e4.metric("F1-Score (Palsu)", f"{eval_data['f1_score']:.4f}")

        st.markdown(
            f"""
            - **Data Awal:** {eval_data['dataset_rows_raw']} baris &nbsp;|&nbsp;
              **Duplikat Dihapus (sebelum split):** {eval_data['dataset_rows_duplicates_removed']} baris &nbsp;|&nbsp;
              **Data Bersih:** {eval_data['dataset_rows_clean']} baris
            - **Pembagian Data:** {eval_data['train_size']} data latih / {eval_data['test_size']} data uji (rasio 80:20, `stratify=y`, `random_state=42`)
            - **Parameter Terbaik (5-Fold Stratified CV):** `{eval_data['best_params']}` (CV F1-Score: `{eval_data['cv_f1_score']}`)
            """
        )

        g1, g2 = st.columns(2)
        with g1:
            cm = np.array(eval_data["confusion_matrix"])
            fig_cm, ax_cm = plt.subplots(figsize=(4.8, 3.8))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["0 - Asli", "1 - Palsu"],
                yticklabels=["0 - Asli", "1 - Palsu"],
                ax=ax_cm,
                cbar=False,
            )
            ax_cm.set_xlabel("Prediksi Model")
            ax_cm.set_ylabel("Kelas Aktual")
            ax_cm.set_title("Confusion Matrix (Data Uji)")
            fig_cm.tight_layout()
            st.pyplot(fig_cm)
            plt.close(fig_cm)

        with g2:
            imp_dict = eval_data.get("feature_importances", {})
            imp_series = pd.Series(imp_dict).sort_values(ascending=True)
            fig_imp, ax_imp = plt.subplots(figsize=(5.2, 3.8))
            imp_series.plot(kind="barh", color="#2A9D8F", ax=ax_imp)
            ax_imp.set_title("Feature Importance (AdaBoost)")
            ax_imp.set_xlabel("Tingkat Kepentingan")
            ax_imp.grid(axis="x", linestyle="--", alpha=0.4)
            fig_imp.tight_layout()
            st.pyplot(fig_imp)
            plt.close(fig_imp)

        with st.expander("⚠️ Analisis Kesalahan & Keterbatasan Model"):
            st.markdown(
                """
                - Pada 270 data uji, terdapat **1 uang asli (kelas 0)** yang salah diprediksi sebagai
                  **uang palsu (kelas 1)** (*False Positive*), sementara **0 uang palsu** yang lolos (*False Negative = 0*).
                - Sampel tersebut (indeks data bersih `106`) memiliki nilai `variance = -1.8584`, yang mirip dengan
                  kecenderungan mayoritas data uang palsu sehingga memengaruhi keputusan model.
                - Fitur `entropy` memiliki kontribusi sangat kecil dibanding `variance`, `skewness`, dan `curtosis`.
                - Model dilatih dari dataset fitur wavelet spesifik (bukan gambar fisik mata uang rupiah secara langsung),
                  sehingga tidak dapat menggantikan alat uji fisik resmi.
                """
            )
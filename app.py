"""
FP-DM-B-11 — Dashboard Segmentasi Desa Jawa Barat
Menampilkan hasil EDA (notebook 1) dan hasil Cluster Analysis (notebook 2).
Jalankan lokal:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

st.set_page_config(page_title="Segmentasi Desa Jawa Barat", page_icon="🗺️", layout="wide")

# ------------------------------------------------------------------
# 1. LOAD DATA (file hasil notebook 1 & 2, satu folder dengan app.py)
# ------------------------------------------------------------------
@st.cache_data
def load_data():
    raw = pd.read_csv("FP-DM-B-11-DATASET.csv")            # data mentah
    hasil = pd.read_csv("FP-DM-B-11-HASIL-KLASTER.csv")     # identitas + fitur + klaster
    scaled = pd.read_csv("FP-DM-B-11-DATA-SCALED.csv")      # fitur hasil scaling (untuk PCA)
    pemilihan_k = pd.read_csv("FP-DM-B-11-PEMILIHAN-K.csv") # metrik k = 2..10
    return raw, hasil, scaled, pemilihan_k

raw, hasil, scaled, pemilihan_k = load_data()

FITUR = [c for c in scaled.columns if c != "id_desa"]
URUT_KLASTER = (hasil[["klaster", "nama_klaster"]].drop_duplicates()
                .sort_values("klaster")["nama_klaster"].tolist())
WARNA = dict(zip(URUT_KLASTER, px.colors.qualitative.Set2))
URUT_IDM = ["BERKEMBANG", "MAJU", "MANDIRI"]

LABEL = {  # nama fitur yang lebih mudah dibaca
    "rasio_jenis_kelamin": "Rasio jenis kelamin (L per 100 P)",
    "rata_anggota_kk": "Rata-rata anggota KK",
    "migrasi_neto_per1000": "Migrasi neto per 1.000 penduduk",
    "pmi_per1000": "PMI per 1.000 penduduk",
    "rasio_bekerja": "Rasio penduduk bekerja",
    "pct_sektor_agraris": "% pekerja agraris",
    "pct_buruh_pabrik": "% buruh pabrik",
    "pct_formal": "% pekerja formal",
    "pct_wiraswasta": "% wiraswasta",
    "pct_pekerja_perempuan": "% pekerja perempuan",
    "pct_kk_miskin": "% KK miskin",
    "pct_kk_perempuan": "% KK perempuan",
    "pct_kk_blt": "% KK penerima BLT",
    "pktd_per1000": "Penerima Padat Karya Tunai per 1.000",
    "pct_pekerja_lain": "% pekerja lainnya",
}
DESKRIPSI_KLASTER = {
    "Desa Agraris Rentan Miskin": "Mayoritas pekerja di sektor pertanian dan proporsi KK miskin tertinggi. Banyak di Jabar selatan (Garut, Cianjur, Tasikmalaya).",
    "Desa Partisipasi Kerja Tinggi (Pekerja Lainnya)": "Rasio penduduk bekerja sangat tinggi, didominasi kategori 'pekerja lainnya' dan pekerja perempuan.",
    "Desa Wirausaha & Jasa": "Proporsi wiraswasta tertinggi dan pekerja formal di atas rata-rata. Dominan di Kuningan dan Sumedang.",
    "Desa Agraris Basis Pekerja Migran": "Agraris dengan jumlah Pekerja Migran Indonesia (PMI) tertinggi. Dominan di Indramayu, Karawang, Subang.",
    "Desa Industri-Urban Maju": "Buruh pabrik dan pekerja formal tertinggi, KK miskin terendah. Koridor Bogor–Bandung–Bekasi–Karawang.",
}
REKOMENDASI = {
    "Desa Agraris Rentan Miskin": "Prioritas bantuan sosial & Padat Karya Tunai, penguatan produktivitas pertanian, diversifikasi pekerjaan.",
    "Desa Partisipasi Kerja Tinggi (Pekerja Lainnya)": "Perbaikan pendataan pekerjaan, pemberdayaan ekonomi perempuan, perlindungan pekerja informal.",
    "Desa Wirausaha & Jasa": "Pengembangan UMKM, akses permodalan, pelatihan pemasaran digital, BUMDes.",
    "Desa Agraris Basis Pekerja Migran": "Informasi migrasi aman bagi calon PMI, pengelolaan remitansi produktif, pemberdayaan purna-PMI.",
    "Desa Industri-Urban Maju": "Pelatihan keterampilan industri bagi warga lokal, layanan dasar bagi pendatang.",
}

# ------------------------------------------------------------------
# 2. SIDEBAR NAVIGASI
# ------------------------------------------------------------------
st.sidebar.title("🗺️ Segmentasi Desa Jabar")
halaman = st.sidebar.radio("Pilih halaman", ["Ringkasan", "EDA", "Hasil Klaster", "Cari Desa"])
st.sidebar.markdown("---")
st.sidebar.caption("FP Data Mining · Kelas B · Kelompok 11\n\n"
                   "Sumber data: Portal Data Desa Jawa Barat, Profil Desa Bidang Demografi 2024.")

# ------------------------------------------------------------------
# 3. HALAMAN RINGKASAN
# ------------------------------------------------------------------
if halaman == "Ringkasan":
    st.title("Segmentasi Desa di Provinsi Jawa Barat")
    st.markdown("Berdasarkan profil **sosio-ekonomi**, **struktur ketenagakerjaan**, dan **kerentanan kemiskinan** "
                "menggunakan **K-Means Clustering** (framework CRISP-DM).")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Desa (data mentah)", f"{len(raw):,}".replace(",", "."))
    c2.metric("Desa dianalisis", f"{len(hasil):,}".replace(",", "."), f"-{len(raw) - len(hasil)} tidak valid")
    c3.metric("Fitur clustering", len(FITUR))
    c4.metric("Jumlah klaster", hasil["klaster"].nunique())

    st.subheader("Lima tipe desa yang terbentuk")
    jumlah = hasil["nama_klaster"].value_counts().reindex(URUT_KLASTER)
    for i, nama in enumerate(URUT_KLASTER, start=1):
        with st.container(border=True):
            a, b = st.columns([3, 1])
            a.markdown(f"**Klaster {i} — {nama}**  \n{DESKRIPSI_KLASTER.get(nama, '')}")
            b.metric("Jumlah desa", int(jumlah[nama]))

    st.subheader("Alur pengerjaan")
    st.markdown(
        "1. **Data Understanding** – 5.311 desa × 66 kolom, cek kualitas & konsistensi\n"
        "2. **Data Preparation** – hapus 23 kolom & 356 desa tidak logis, 14 fitur rasio, capping, Yeo-Johnson, standardisasi\n"
        "3. **Modeling** – K-Means, k dipilih dengan Elbow, Silhouette, DBI, CH, stabilitas bootstrap\n"
        "4. **Evaluation** – metrik internal, PCA, Kruskal-Wallis, perbandingan dengan status IDM\n"
        "5. **Deployment** – dashboard ini")

# ------------------------------------------------------------------
# 4. HALAMAN EDA
# ------------------------------------------------------------------
elif halaman == "EDA":
    st.title("Exploratory Data Analysis")
    tab1, tab2, tab3 = st.tabs(["Data mentah", "Distribusi fitur", "Korelasi"])

    with tab1:
        st.markdown(f"Data mentah: **{raw.shape[0]:,} desa × {raw.shape[1]} kolom**".replace(",", "."))
        kol1, kol2 = st.columns([2, 1])
        kab = raw["kabupaten"].value_counts().sort_values().reset_index()
        kab.columns = ["kabupaten", "jumlah_desa"]
        kol1.plotly_chart(px.bar(kab, x="jumlah_desa", y="kabupaten", orientation="h",
                                 title="Jumlah desa per kabupaten/kota", height=550))
        idm = raw["strata_desa_22"].value_counts().reindex(URUT_IDM).reset_index()
        idm.columns = ["status", "jumlah_desa"]
        kol2.plotly_chart(px.bar(idm, x="status", y="jumlah_desa", color="status",
                                 title="Status desa (IDM 2022)", height=550))

        st.markdown("**Kualitas data mentah**")
        kosong = raw.columns[raw.isna().all()].tolist()
        st.write(f"- Kolom kosong 100%: {', '.join(kosong)}")
        st.write(f"- Baris duplikat: {raw.duplicated().sum()}")
        st.write(f"- Desa dengan penduduk usia 19–59 tahun = 0: {(raw['total_19-59_thn'] == 0).sum():,}".replace(",", "."))

    with tab2:
        f = st.selectbox("Pilih fitur", FITUR, format_func=lambda c: LABEL.get(c, c))
        kol1, kol2 = st.columns(2)
        kol1.plotly_chart(px.histogram(hasil, x=f, nbins=50, title=f"Distribusi {LABEL.get(f, f)}",
                                       labels={f: LABEL.get(f, f)}))
        kol2.plotly_chart(px.box(hasil, x="strata_desa_22", y=f, color="strata_desa_22",
                                 category_orders={"strata_desa_22": URUT_IDM}, points=False,
                                 title=f"{LABEL.get(f, f)} per status desa",
                                 labels={f: LABEL.get(f, f), "strata_desa_22": "Status desa"}))
        st.caption("Distribusi ditampilkan setelah data dibersihkan (4.955 desa), dalam satuan asli.")

    with tab3:
        corr = hasil[FITUR].corr(method="spearman").round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                                  title="Korelasi Spearman antarfitur", height=650))
        st.caption("Tidak ada pasangan fitur dengan |r| > 0,8, sehingga ke-14 fitur dipertahankan.")

# ------------------------------------------------------------------
# 5. HALAMAN HASIL KLASTER
# ------------------------------------------------------------------
elif halaman == "Hasil Klaster":
    st.title("Hasil Cluster Analysis (K-Means, k = 5)")
    tab1, tab2, tab3, tab4 = st.tabs(["Pemilihan k", "Sebaran klaster", "Profil klaster", "Wilayah & IDM"])

    with tab1:
        metrik = st.radio("Metrik", ["inertia", "silhouette", "davies_bouldin", "calinski_harabasz", "ARI_rata2"],
                          horizontal=True)
        st.plotly_chart(px.line(pemilihan_k, x="k", y=metrik, markers=True, title=f"{metrik} untuk k = 2–10"))
        st.dataframe(pemilihan_k.drop(columns=["ukuran_klaster"], errors="ignore").round(3), hide_index=True)
        st.info("k = 5 dipilih: titik siku Elbow di k = 5 dan stabilitas bootstrap (ARI) tertinggi untuk k ≥ 3.")

    with tab2:
        X = scaled.set_index("id_desa").loc[hasil["id_desa"], FITUR].values
        pc = PCA(n_components=2, random_state=42).fit(X)
        koordinat = pc.transform(X)
        plot_df = hasil.assign(PC1=koordinat[:, 0], PC2=koordinat[:, 1])
        st.plotly_chart(px.scatter(plot_df, x="PC1", y="PC2", color="nama_klaster", opacity=0.6,
                                   category_orders={"nama_klaster": URUT_KLASTER}, color_discrete_map=WARNA,
                                   hover_data=["desa", "kabupaten"], height=600,
                                   title=f"Proyeksi PCA 2D ({pc.explained_variance_ratio_.sum():.1%} variansi)"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Silhouette", "0,075")
        c2.metric("Davies-Bouldin", "2,769")
        c3.metric("Stabilitas (ARI)", "0,905")

    with tab3:
        kolom = FITUR + ["pct_pekerja_lain"]
        rata = hasil.groupby("nama_klaster")[kolom].mean().reindex(URUT_KLASTER)
        z = (rata - hasil[kolom].mean()) / hasil[kolom].std()
        st.plotly_chart(px.imshow(z.rename(columns=LABEL).round(2), text_auto=True, aspect="auto",
                                  color_continuous_scale="RdBu_r", zmin=-1.5, zmax=1.5, height=450,
                                  title="Profil klaster dibanding rata-rata Jawa Barat (z-score)"))
        st.markdown("**Rata-rata fitur per klaster (satuan asli)**")
        st.dataframe(rata.T.rename(index=LABEL).round(3))
        st.markdown("**Rekomendasi program per klaster**")
        st.dataframe(pd.DataFrame({"Klaster": URUT_KLASTER,
                                   "Rekomendasi": [REKOMENDASI.get(n, "-") for n in URUT_KLASTER]}),
                     hide_index=True)

    with tab4:
        prop = pd.crosstab(hasil["kabupaten"], hasil["nama_klaster"], normalize="index")[URUT_KLASTER]
        st.plotly_chart(px.imshow((prop * 100).round(0), text_auto=True, aspect="auto",
                                  color_continuous_scale="YlGnBu", height=650,
                                  title="Proporsi desa (%) per klaster di setiap kabupaten/kota"))
        ct = pd.crosstab(hasil["nama_klaster"], hasil["strata_desa_22"], normalize="index").reindex(URUT_KLASTER)
        ct = (ct[URUT_IDM] * 100).round(1).reset_index().melt(id_vars="nama_klaster", var_name="status", value_name="persen")
        st.plotly_chart(px.bar(ct, y="nama_klaster", x="persen", color="status", orientation="h",
                               category_orders={"status": URUT_IDM, "nama_klaster": URUT_KLASTER},
                               title="Komposisi status desa (IDM) di setiap klaster (%)"))
        st.caption("Uji Chi-square: p < 0,001, Cramér's V = 0,196 (hubungan signifikan tetapi lemah).")

# ------------------------------------------------------------------
# 6. HALAMAN CARI DESA
# ------------------------------------------------------------------
elif halaman == "Cari Desa":
    st.title("Cari Klaster Suatu Desa")
    c1, c2, c3 = st.columns(3)
    kab = c1.selectbox("Kabupaten/kota", sorted(hasil["kabupaten"].unique()))
    kec = c2.selectbox("Kecamatan", sorted(hasil.loc[hasil["kabupaten"] == kab, "kecamatan"].unique()))
    pilihan = hasil[(hasil["kabupaten"] == kab) & (hasil["kecamatan"] == kec)]
    desa = c3.selectbox("Desa", sorted(pilihan["desa"].unique()))
    d = pilihan[pilihan["desa"] == desa].iloc[0]

    st.success(f"**{d['desa'].title()}**, Kec. {d['kecamatan'].title()}, {d['kabupaten'].title()} → "
               f"**Klaster {d['klaster']}: {d['nama_klaster']}** (status IDM: {d['strata_desa_22'].title()})")
    st.write(DESKRIPSI_KLASTER.get(d["nama_klaster"], ""))
    st.write(f"**Rekomendasi:** {REKOMENDASI.get(d['nama_klaster'], '-')}")

    utama = ["pct_kk_miskin", "pct_sektor_agraris", "pct_buruh_pabrik", "pct_formal", "pct_wiraswasta", "rasio_bekerja"]
    banding = pd.DataFrame({
        "Fitur": [LABEL[f] for f in utama],
        "Desa ini": [d[f] for f in utama],
        "Rata-rata klasternya": [hasil.loc[hasil["klaster"] == d["klaster"], f].mean() for f in utama],
        "Rata-rata Jabar": [hasil[f].mean() for f in utama],
    }).melt(id_vars="Fitur", var_name="Pembanding", value_name="Nilai")
    st.plotly_chart(px.bar(banding, x="Fitur", y="Nilai", color="Pembanding", barmode="group",
                           title="Perbandingan profil desa"))

    st.markdown(f"**Desa lain di Kecamatan {kec.title()}**")
    st.dataframe(pilihan[["desa", "strata_desa_22", "nama_klaster"]].sort_values("desa"), hide_index=True)

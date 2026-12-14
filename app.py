import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine

importlib.reload(engine)

st.set_page_config(page_title="CabaiCast · SARIMAX", page_icon="🌶️", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;700;800&display=swap');
html, body, h1, h2, h3, p, label, button { font-family: 'Plus Jakarta Sans', sans-serif; }
.block-container { padding-top: 2rem; padding-bottom: 2.5rem; }

/* Sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f0c3d, #1e1b7a); }
[data-testid="stSidebar"] :is(h1, h2, h3, p, label, small) { color: #e8e7ff; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: rgba(232, 231, 255, 0.78); }
[data-testid="stSidebar"] hr { border-color: rgba(232, 231, 255, 0.18); }
[data-testid="stSidebar"] [data-baseweb] *,
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] button,
[data-testid="stSidebar"] button p { color: #12103a; }
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] :is(span, small, div, p) { color: #12103a; }

/* Metric cards */
.kartu-judul { font-size: 0.92rem; font-weight: 700; color: #12103a; margin: 0.4rem 0 0.5rem 0; display: flex; align-items: center; gap: 8px; }
.kartu-badge { font-size: 0.72rem; font-weight: 600; color: #4338ca; background: #e8e7ff; padding: 2px 9px; border-radius: 999px; }
.kartu-wrap { margin-bottom: 1rem; }
.kartu {
    background: #ffffff;
    border-radius: 16px;
    padding: 16px 18px;
    border: 1px solid #e6e5f5;
    min-height: 128px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 4px 14px rgba(18, 16, 58, 0.05);
}
.kartu.utama { background: linear-gradient(135deg, #2a23a8, #5148e8); border-color: transparent; }
.kartu.utama * { color: #ffffff; }
.kartu span { font-size: 0.85rem; font-weight: 600; opacity: 0.85; display: block; }
.kartu b { font-size: 1.75rem; font-weight: 800; display: block; margin: 4px 0; line-height: 1.2; }
.kartu small { font-size: 0.78rem; opacity: 0.72; display: block; line-height: 1.35; }

/* Tabs */
[data-baseweb="tab-list"] { gap: 8px; margin-bottom: 0.5rem; }

/* Charts */
[data-testid="stPlotlyChart"] {
    background: #ffffff;
    border: 1px solid #e6e5f5;
    border-radius: 16px;
    padding: 12px 14px 8px 14px;
    box-shadow: 0 4px 14px rgba(18, 16, 58, 0.05);
    overflow: hidden;
}
</style>""", unsafe_allow_html=True)

CONTOH = Path(__file__).parent / "data" / "Dataset_Cabai_Rawit_Singkawang.xlsx"


def angka(v, d=0):
    if pd.isna(v):
        return "–"
    return f"{v:,.{d}f}".translate(str.maketrans(",.", ".,"))


def tebak(cols, kata, cadangan):
    return next((i for i, c in enumerate(cols) if any(k in c.lower() for k in kata)), min(cadangan, len(cols) - 1))


with st.sidebar:
    st.header("🌶️ CabaiCast")
    st.caption("Peramalan SARIMAX")
    st.subheader("Sumber data")
    up = st.file_uploader("Unggah XLSX, XLS, atau CSV", type=["xlsx", "xls", "csv"])
    src = up or CONTOH
    try:
        if up and up.name.lower().endswith(".csv"):
            raw = pd.read_csv(up, sep=None, engine="python")
        else:
            book = pd.ExcelFile(src)
            names = book.sheet_names
            sheet = st.selectbox("Sheet", names, index=names.index("Dataset") if "Dataset" in names else 0)
            raw = book.parse(sheet)
    except Exception as err:
        st.error(f"Berkas tidak dapat dibaca: {err}")
        st.stop()
    raw.columns = [str(c).strip() for c in raw.columns]
    raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")].dropna(how="all")
    cols = list(raw.columns)
    if len(cols) < 3:
        st.error("Data harus memiliki minimal 3 kolom: tanggal, target (Y), dan eksogen (X).")
        st.stop()
    cd = st.selectbox("Kolom tanggal", cols, index=tebak(cols, ["month", "bulan", "tanggal", "date"], 0))
    cy = st.selectbox("Kolom target (Y)", cols, index=tebak(cols, ["price", "harga"], 2))
    cx = st.selectbox("Kolom eksogen (X)", cols, index=tebak(cols, ["rainfall", "curah"], 1))

if len({cd, cy, cx}) < 3:
    st.error("Pilih tiga kolom yang berbeda.")
    st.stop()

df = pd.DataFrame({
    "t": pd.to_datetime(raw[cd], errors="coerce"),
    "y": pd.to_numeric(raw[cy], errors="coerce"),
    "x": pd.to_numeric(raw[cx], errors="coerce"),
})
if df.isna().any().any():
    st.error(f"Terdapat {int(df.isna().any(axis=1).sum())} baris kosong atau bernilai bukan tanggal/angka. Perbaiki data, lalu unggah kembali.")
    st.stop()
df = df.sort_values("t").set_index("t")
if df.index.duplicated().any():
    st.error("Terdapat tanggal ganda. Setiap periode hanya boleh muncul satu kali.")
    st.stop()
if len(df) < 30:
    st.error("Data harus terdiri atas minimal 30 periode.")
    st.stop()
freq = pd.infer_freq(df.index)
if freq is None:
    st.error("Interval tanggal tidak teratur (kemungkinan terdapat periode yang hilang).")
    st.stop()

with st.sidebar:
    st.divider()
    st.subheader("Pengaturan model")
    n_uji = st.number_input(
        "Jumlah data uji",
        min_value=4,
        max_value=len(df) - 24,
        value=min(12, len(df) - 24),
        help="Jumlah periode terakhir yang disisihkan untuk evaluasi akurasi model.",
    )
    otomatis = st.radio(
        "Pemilihan orde",
        ["Otomatis (AIC)", "Manual"],
        help="Pemilihan otomatis menentukan pasangan (p, q) dengan nilai AIC terkecil.",
    ) == "Otomatis (AIC)"
    if not otomatis:
        p_m = st.selectbox("p (AR)", [1, 2])
        q_m = st.selectbox("q (MA)", [0, 1, 2], index=1)
    metode = st.radio(
        "Metode evaluasi",
        ["Satu langkah", "Multi-langkah"],
        help="Evaluasi satu langkah memperbarui lag menggunakan data aktual; multi-langkah menggunakan hasil prediksi sebelumnya.",
    )

latih, uji = df.iloc[:-n_uji], df.iloc[-n_uji:]
try:
    models, tabel = engine.kandidat(latih.y.astype(float), latih.x.astype(float))
    best_idx = int(tabel["AIC"].idxmin())
    p, q = (int(tabel.loc[best_idx, "p"]), int(tabel.loc[best_idx, "q"])) if otomatis else (p_m, q_m)
    fit = models[(p, q)]
    satu, e_akhir = engine.ramal(fit.params, latih.y, fit.resid, uji.x, uji.y.to_numpy(float))
    multi, _ = engine.ramal(fit.params, latih.y, fit.resid, uji.x)
except Exception as err:
    st.error(f"Model tidak dapat dihitung dari data ini: {err}")
    st.stop()

naif = np.r_[latih.y.iloc[-1], uji.y.iloc[:-1]]
pred = satu if metode == "Satu langkah" else multi
m_satu = engine.metrik(uji.y, satu)
m_multi = engine.metrik(uji.y, multi)
m = m_satu if metode == "Satu langkah" else m_multi

nama_model = str(tabel.loc[(tabel["p"] == p) & (tabel["q"] == q), "Model"].iloc[0])
sumber_pilih = "Otomatis (AIC)" if otomatis else "Manual"

st.title("Dasbor Peramalan SARIMAX")
st.caption(
    f"Model aktif: {nama_model} — SARIMAX({p},0,{q})(0,0,0)[12] ({sumber_pilih}) "
    f"· {len(latih)} data latih · {len(uji)} data uji · fokus tabel: {metode.lower()}"
)


def kategori_mape(nilai):
    if pd.isna(nilai):
        return "–"
    return "Sangat baik" if nilai < 10 else "Baik" if nilai < 20 else "Cukup" if nilai <= 50 else "Kurang"


def tampilkan_kartu(label, metrik_uji, aktif):
    badge = '<span class="kartu-badge">Aktif pada tabel</span>' if aktif else ""
    st.markdown(f'<div class="kartu-judul">{label}{badge}</div>', unsafe_allow_html=True)
    kartu = [
        ("MAE", angka(metrik_uji["MAE"]), "Rata-rata galat absolut"),
        ("RMSE", angka(metrik_uji["RMSE"]), "Akar rata-rata galat kuadrat"),
        ("MAPE", angka(metrik_uji["MAPE"], 2) + "%", f"Kategori akurasi: {kategori_mape(metrik_uji['MAPE'])}"),
        ("Determinasi R² (uji)", angka(metrik_uji["R2"], 3), f"R = {angka(metrik_uji['R'], 3)} · R² latih = {angka(fit.rsquared, 3)}"),
    ]
    for i, (col, (judul, nilai, ket)) in enumerate(zip(st.columns(4, gap="medium"), kartu)):
        col.markdown(
            f'<div class="kartu {"utama" if i == 2 else ""}">'
            f'<span>{judul}</span><b>{nilai}</b><small>{ket}</small></div>',
            unsafe_allow_html=True,
        )


tampilkan_kartu("Evaluasi Satu Langkah", m_satu, metode == "Satu langkah")
tampilkan_kartu("Evaluasi Multi-Langkah", m_multi, metode == "Multi-langkah")
st.markdown('<div class="kartu-wrap"></div>', unsafe_allow_html=True)

r2_negatif = [
    nama for nama, metrik_uji in [("satu langkah", m_satu), ("multi-langkah", m_multi)]
    if metrik_uji["R2"] < 0
]
if r2_negatif:
    label_r2 = " dan ".join(r2_negatif)
    st.info(f"R² uji bernilai negatif pada evaluasi {label_r2}: pada periode ini, galat model lebih besar daripada estimasi menggunakan rata-rata data uji.")


def grafik(seri):
    fig = go.Figure()
    for nama, x, y, warna, garis in seri:
        fig.add_scatter(
            name=nama,
            x=x,
            y=y,
            mode="lines+markers",
            line=dict(color=warna, dash=garis, width=2.5),
            marker=dict(size=5),
        )
    fig.update_layout(
        height=420,
        margin=dict(l=12, r=12, t=44, b=16),
        hovermode="x unified",
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0),
        xaxis=dict(title=dict(text="Periode", standoff=12), automargin=True, gridcolor="#eeedf8", showline=True, linecolor="#d9d8ec"),
        yaxis=dict(title=dict(text=cy, standoff=12), automargin=True, gridcolor="#eeedf8", separatethousands=True),
        font_color="#12103a",
    )
    st.plotly_chart(fig, width="stretch", theme=None)


t1, t2, t3, t4 = st.tabs(["Aktual vs. Prediksi", "Detail Pengujian", "Peramalan", "Konfigurasi Model"])

with t1:
    semua = st.toggle("Tampilkan seluruh data", True)
    akt = df if semua else uji
    seri = [
        ("Aktual", akt.index, akt.y, "#2a23a8", "solid"),
        ("Prediksi satu langkah", uji.index, satu, "#8b83ff", "dot"),
        ("Prediksi multi-langkah", uji.index, multi, "#e0483e", "dash"),
    ]
    if semua:
        seri.insert(1, ("Fitted (latih)", fit.fittedvalues.index, fit.fittedvalues, "#b4b2d6", "dot"))
    grafik(seri)

    st.subheader("Tabel perbandingan aktual dan prediksi")
    hasil = pd.DataFrame({
        "Periode": uji.index.strftime("%Y-%m-%d"),
        "Aktual": uji.y.to_numpy(),
        cx: uji.x.to_numpy(),
        "Prediksi": pred,
        "Galat": uji.y.to_numpy() - pred,
        "APE (%)": np.abs(uji.y.to_numpy() - pred) / np.abs(uji.y.to_numpy()) * 100,
    })
    st.dataframe(
        hasil,
        hide_index=True,
        width="stretch",
        column_config={
            "Aktual": st.column_config.NumberColumn(format="%.2f"),
            cx: st.column_config.NumberColumn(format="%.2f"),
            "Prediksi": st.column_config.NumberColumn(format="%.2f"),
            "Galat": st.column_config.NumberColumn(format="%.2f"),
            "APE (%)": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )
    st.download_button("Unduh hasil prediksi (CSV)", hasil.to_csv(index=False).encode(), "prediksi.csv", mime="text/csv")

with t2:
    st.subheader("Perbandingan metode pada data uji")
    banding = pd.DataFrame({
        n: engine.metrik(uji.y, f)
        for n, f in [("Satu langkah", satu), ("Multi-langkah", multi), ("Pembanding naif", naif)]
    }).T
    st.dataframe(
        banding,
        width="stretch",
        column_config={
            "MAE": st.column_config.NumberColumn(format="%.2f"),
            "RMSE": st.column_config.NumberColumn(format="%.2f"),
            "MAPE": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
            "R2": st.column_config.NumberColumn("R²", format="%.3f"),
            "R": st.column_config.NumberColumn(format="%.3f"),
        },
    )
    if engine.metrik(uji.y, naif)["MAPE"] < m["MAPE"]:
        st.warning("Metode pembanding naif (nilai periode sebelumnya) masih lebih akurat dibandingkan model.")

    st.subheader("Uji diagnostik residual (α = 5%)")
    diag = engine.diagnostik(fit.resid, p, q)
    st.dataframe(
        diag,
        hide_index=True,
        width="stretch",
        column_config={
            "Statistik": st.column_config.NumberColumn(format="%.4f"),
            "P-value": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    st.subheader("Uji stasioneritas ADF (data latih)")
    adf_df = pd.DataFrame({cy: engine.adf(latih.y), cx: engine.adf(latih.x)}).T
    st.dataframe(
        adf_df,
        width="stretch",
        column_config={
            "ADF": st.column_config.NumberColumn(format="%.4f"),
            "P-value": st.column_config.NumberColumn(format="%.4f"),
            "Lag": st.column_config.NumberColumn(format="%d"),
            "Kritis 5%": st.column_config.NumberColumn(format="%.4f"),
        },
    )

with t3:
    h = st.slider("Jumlah periode ke depan", 1, 24, 12)
    depan = pd.date_range(df.index[-1], periods=h + 1, freq=freq)[1:]
    bulanan = df.x.groupby(df.index.month).mean()
    st.write(f"Masukkan perkiraan **{cx}** untuk setiap periode. Nilai awal diisi otomatis berdasarkan rata-rata historis pada bulan yang sama.")
    isi = st.data_editor(
        pd.DataFrame({
            "Periode": depan.strftime("%Y-%m-%d"),
            cx: bulanan.reindex(depan.month).fillna(df.x.mean()).round(1).to_numpy(),
        }),
        hide_index=True,
        disabled=["Periode"],
        width="stretch",
        key=f"x{h}{cx}{df.index[-1]}",
    )
    if isi[cx].isna().any():
        st.error("Lengkapi semua nilai eksogen.")
    else:
        fc, _ = engine.ramal(fit.params, df.y, e_akhir, isi[cx])
        grafik([("Aktual", df.index, df.y, "#2a23a8", "solid"), ("Peramalan", depan, fc, "#e0483e", "dash")])
        st.subheader("Tabel hasil peramalan")
        out = isi.assign(**{"Hasil Peramalan": fc.round(2)})
        st.dataframe(
            out,
            hide_index=True,
            width="stretch",
            column_config={
                cx: st.column_config.NumberColumn(format="%.1f"),
                "Hasil Peramalan": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        st.download_button("Unduh hasil peramalan (CSV)", out.to_csv(index=False).encode(), "peramalan.csv", mime="text/csv")
        st.caption("Koefisien diperoleh dari data latih; lag diperbarui hingga data aktual terakhir.")

with t4:
    st.subheader("Perbandingan kandidat model (Model 1–6)")
    tabel_tampil = tabel.copy()
    is_aktif = (tabel_tampil["p"] == p) & (tabel_tampil["q"] == q)
    is_best = tabel_tampil.index == best_idx
    tabel_tampil.insert(
        1,
        "Status",
        np.where(is_aktif & is_best, "Aktif (AIC terkecil)", np.where(is_aktif, "Aktif (Manual)", "")),
    )
    st.dataframe(
        tabel_tampil,
        hide_index=True,
        width="stretch",
        column_config={
            "Status": st.column_config.TextColumn(width="medium"),
            "p": st.column_config.NumberColumn(format="%d"),
            "q": st.column_config.NumberColumn(format="%d"),
            "n": st.column_config.NumberColumn(format="%d"),
            "k": st.column_config.NumberColumn(format="%d"),
            "Varians galat": st.column_config.NumberColumn(format="%.2f"),
            "Log-likelihood": st.column_config.NumberColumn(format="%.3f"),
            "AIC": st.column_config.NumberColumn(format="%.3f"),
            "BIC": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.subheader(f"Koefisien {nama_model}: SARIMAX({p},0,{q})")
    nama = {"const": "Konstanta", "Y_lag_1": "AR-1", "Y_lag_2": "AR-2", "X_t": "Eksogen (β)", "e_lag_1": "MA-1", "e_lag_2": "MA-2"}
    koef = pd.DataFrame({
        "Koefisien": fit.params,
        "Std. error": fit.bse,
        "t-hitung": fit.tvalues,
        "P-value": fit.pvalues,
    }).rename(index=nama)
    st.dataframe(
        koef,
        width="stretch",
        column_config={
            "Koefisien": st.column_config.NumberColumn(format="%.5f"),
            "Std. error": st.column_config.NumberColumn(format="%.5f"),
            "t-hitung": st.column_config.NumberColumn(format="%.4f"),
            "P-value": st.column_config.NumberColumn(format="%.5f"),
        },
    )

    st.subheader("Persamaan model")
    simbol = {"Y_lag_1": "Y(t−1)", "Y_lag_2": "Y(t−2)", "X_t": "X(t)", "e_lag_1": "e(t−1)", "e_lag_2": "e(t−2)"}
    st.code(f"Ŷ(t) = {fit.params['const']:.4f} " + " ".join(
        f"{'+' if v >= 0 else '-'} {abs(v):.4f}·{simbol[k]}"
        for k, v in fit.params.items()
        if k != "const"
    ))
    st.caption("Estimasi OLS dua tahap: regresi AR(4) + X untuk residual, lalu regresi kandidat mulai observasi ke-7.")

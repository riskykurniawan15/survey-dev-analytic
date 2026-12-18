from __future__ import annotations

import html
import string

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import kpi as K

st.set_page_config(page_title="Kebijakan Mode Kerja Pengembang", page_icon="📊", layout="wide")

# Palet mengikuti tema aktif aplikasi (bawaan repositori: gelap, lihat dashboard/.streamlit/config.toml).
PALET = {
    "light": dict(aksen="#1f5fa8", abu="#8b95a3", teks="#111827", teks2="#1f2937", teks_kecil="#374151",
                  redup="#4b5563", kartu="#ffffff", garis="#d1d5db", batas="#e5e7eb", grid="#f1f5f9",
                  kepala="#f9fafb", pilih="#eff6ff", pita="#dbeafe", sorot="#cbd5e1", acuan="#6b7280",
                  label="white", terbaik=("#111827", "#ffffff"), dilihat=("#dbeafe", "#1e3a8a")),
    "dark": dict(aksen="#38bdf8", abu="#94a3b8", teks="#e2e8f0", teks2="#e2e8f0", teks_kecil="#cbd5e1",
                 redup="#94a3b8", kartu="rgba(15, 23, 42, 0.72)", garis="#334155", batas="#1f2937",
                 grid="#1e293b", kepala="#111827", pilih="rgba(56, 189, 248, 0.10)",
                 pita="rgba(56, 189, 248, 0.16)", sorot="#1e293b", acuan="#94a3b8", label="#0b1220",
                 terbaik=("#e2e8f0", "#0b1220"), dilihat=("#0c4a6e", "#e0f2fe")),
}
_TEMA = st.get_option("theme.base") or getattr(getattr(st.context, "theme", None), "type", None) or "dark"
P = PALET["light" if _TEMA == "light" else "dark"]
AKSEN, ABU, TEKS, TEKS_KECIL = P["aksen"], P["abu"], P["teks"], P["teks_kecil"]
# Status dibedakan oleh teks, ikon, DAN kecerahan latar (aman untuk buta warna merah-hijau).
WARNA_STATUS = {
    "hijau": (("#14532d", "#ffffff", "2px solid #15803d") if _TEMA == "light"
              else ("#bbf7d0", "transparent", "2px solid #22c55e")),
    "kuning": ("#78350f", "#fde68a", "1px solid #fde68a"),
    "merah": ("#ffffff", "#b91c1c", "1px solid #b91c1c"),
    "abu": (("#374151", "#f3f4f6", "1px dashed #9ca3af") if _TEMA == "light"
            else ("#cbd5e1", "#1f2937", "1px dashed #64748b")),
}
GARIS = {"Kantor": "dot", "Hybrid": "solid", "Remote": "dash"}  # gaya garis seri konteks
TANGGAL_DATA = ("Stack Overflow Developer Survey 2022–2026 (mode kerja tersedia sejak 2022) · "
                "diunduh 17 Desember 2026 · diperbarui tahunan")
PLOTLY_CONFIG = {"displayModeBar": False}
N_LABEL = {"K1": "menjawab kepuasan", "K2": "menjawab kepuasan", "K3": "dengan gaji, negara n ≥ 30",
           "K4": "menjawab mode kerja"}

st.markdown(
    string.Template("""
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    [data-testid="stHeaderActionElements"] {display: none;}
    [data-testid="stCaptionContainer"] {color: $teks_kecil;}
    .kartu {border: 1px solid $garis; border-radius: 10px; padding: 14px 16px; height: 100%; background: $kartu;}
    .kartu .nama {font-size: 0.95rem; color: $teks2; font-weight: 600;}
    .kartu .nilai {font-size: 2.1rem; font-weight: 700; color: $teks; line-height: 1.2; margin: 4px 0;}
    .kartu .arti {font-size: 0.85rem; color: $teks2; margin-bottom: 2px;}
    .kartu .sub {font-size: 0.85rem; color: $teks_kecil; line-height: 1.45;}
    .chip {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.85rem; font-weight: 700; margin-top: 6px;}
    table.sc, table.rinci {width: 100%; border-collapse: collapse; font-size: 0.9rem; color: $teks;}
    table.sc th, table.sc td, table.rinci th, table.rinci td {padding: 7px 8px; border-bottom: 1px solid $batas; text-align: left;}
    table.rinci th {color: $teks_kecil; font-weight: 600; background: $kepala;}
    table.rinci td.angka, table.rinci th.angka {text-align: right;}
    table.sc th.pilih, table.sc td.pilih {background: $pilih;}
    table.sc th.pilih {border-top: 3px solid $aksen;}
    .lencana {display: inline-block; font-size: 0.75rem; font-weight: 700; padding: 1px 7px; border-radius: 6px; margin-top: 3px;}
    .terbaik {background: $terbaik_bg; color: $terbaik_fg;}
    .dilihat {background: $dilihat_bg; color: $dilihat_fg;}
    .kecil {color: $redup; font-size: 0.8rem; font-weight: 400;}
    </style>
    """).substitute({k: v for k, v in P.items() if isinstance(v, str)}, terbaik_bg=P["terbaik"][0],
                    terbaik_fg=P["terbaik"][1], dilihat_bg=P["dilihat"][0], dilihat_fg=P["dilihat"][1]),
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Memuat data survei…")
def data() -> pd.DataFrame:
    return K.muat()


@st.cache_data(show_spinner=False)
def hitung(negara: str | None, ukuran: str | None) -> pd.DataFrame:
    return K.kpi_semua_tahun(K.saring(data(), negara, ukuran))


def angka(x: float, d: int = 1) -> str:
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def tanda(x: float, d: int = 1) -> str:
    return ("+" if x > 0 else "−" if x < 0 else "") + angka(abs(x), d)


def chip(s: str, n: int, kode: str = "", th: int = 2026) -> str:
    """Status sebagai teks + ikon. Abu dibedakan: data belum dikumpulkan vs sampel kecil."""
    ikon, label = K.STATUS_LABEL[s]
    if s == "abu":
        if kode in ("K1", "K2") and th < 2024:
            label = "Tidak tersedia (sejak 2024)"
        elif kode == "K3" and n == 0:
            label = "Sampel kecil (n < 30 per negara)"
        else:
            label = f"Sampel kecil (n = {angka(n, 0)})"
    fg, bg, garis = WARNA_STATUS[s]
    return f'<span class="chip" style="color:{fg};background:{bg};border:{garis}">{ikon} {label}</span>'


def gaya(fig: go.Figure, tinggi: int = 330) -> go.Figure:
    sub = fig.layout.annotations and any(a.yref == "paper" for a in fig.layout.annotations)
    fig.update_layout(height=tinggi, margin=dict(l=10, r=10, t=80 if sub else 50, b=10), plot_bgcolor="rgba(0,0,0,0)",
                      paper_bgcolor="rgba(0,0,0,0)", font=dict(color=TEKS, size=13), showlegend=False,
                      title_font=dict(size=15, color=TEKS), separators=",.")
    fig.update_xaxes(showgrid=False, linecolor=P["garis"], tickfont=dict(color=TEKS_KECIL))
    fig.update_yaxes(gridcolor=P["grid"], zeroline=False, tickfont=dict(color=TEKS_KECIL))
    return fig


def label_akhir(nilai: dict[str, float], jarak: float) -> dict[str, float]:
    """Posisi y label ujung garis yang tidak saling bertumpuk (jarak minimum dalam satuan sumbu)."""
    urut = sorted(nilai.items(), key=lambda kv: kv[1])
    pos: dict[str, float] = {}
    for m, y in urut:
        bawah = max(pos.values()) + jarak if pos else y
        pos[m] = max(y, bawah)
    return pos


def gaya_garis(m: str, pilih: bool) -> dict:
    return dict(color=AKSEN if pilih else ABU, width=4 if pilih else 2, dash="solid" if pilih else GARIS[m])


# ------------------------------------------------------------------ 2 Filter
semua = data()
BAWAAN = {"tahun": 2026, "mode": "Kantor", "negara": "Semua negara", "ukuran": "Semua ukuran"}
for k_, v_ in BAWAAN.items():
    st.session_state.setdefault(k_, v_)


def reset():
    for k_, v_ in BAWAAN.items():
        st.session_state[k_] = v_


negara_urut = semua[semua["Tahun"] == 2026]["Negara"].value_counts().index.tolist()
negara_lain = sorted(set(semua["Negara"].dropna()) - set(negara_urut))

judul_slot = st.empty()  # 1 judul ditulis setelah KPI dihitung, tetapi tampil paling atas

f1, f2, f3, f4, f5 = st.columns([1, 1.6, 1.6, 1.6, 0.8])
tahun = f1.selectbox("Tahun survei", [2026, 2025, 2024, 2023, 2022], key="tahun")
mode = f2.selectbox("Mode yang dipertimbangkan", K.MODES, format_func=lambda m: K.OPSI[m], key="mode")
negara_pil = f3.selectbox(
    "Negara", ["Semua negara"] + negara_urut + negara_lain, key="negara",
    help=f"{len(negara_urut) + len(negara_lain)} negara, diurutkan menurut jumlah responden 2026. "
         "Nama negara mengikuti survei (bahasa Inggris): ketik untuk mencari, mis. Germany, Indonesia.")
ukuran_pil = f4.selectbox("Ukuran organisasi", ["Semua ukuran"] + sorted(semua["UkuranOrg"].dropna().unique()),
                          key="ukuran")
f5.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
f5.button("↺ Reset", on_click=reset, use_container_width=True)

negara = None if negara_pil == "Semua negara" else negara_pil
ukuran = None if ukuran_pil == "Semua ukuran" else ukuran_pil
tabel = hitung(negara, ukuran)
if tabel.empty or tahun not in set(tabel["Tahun"]):
    judul_slot.title("Data tidak tersedia untuk filter ini")
    st.stop()
tampil = pd.concat([K.layak(t.set_index("Mode")).reset_index().assign(Tahun=th)
                    for th, t in tabel.groupby("Tahun")], ignore_index=True)  # nilai n < 30 dikosongkan
kini_s = tabel[tabel["Tahun"] == tahun].set_index("Mode")       # untuk status dan n
kini = tampil[tampil["Tahun"] == tahun].set_index("Mode")       # untuk nilai yang ditampilkan
lalu = tampil[tampil["Tahun"] == tahun - 1].set_index("Mode")

# ------------------------------------------------------------------ 1 Judul insight
n_resp = int(kini_s["n_mode"].sum())
cakupan = " · ".join(x for x in [negara_pil if negara else "semua negara", ukuran_pil if ukuran else None] if x)
with judul_slot.container():
    st.markdown(f"## {html.escape(K.judul_insight(tahun, kini_s))}")
    st.caption(f"Pengembang profesional berstatus karyawan · {cakupan} · {angka(n_resp, 0)} responden "
               f"menjawab mode kerja · {TANGGAL_DATA}")

# ------------------------------------------------------------------ 3 Kartu KPI
st.markdown(f"#### KPI untuk opsi {K.OPSI[mode]} · {tahun}")
kolom = st.columns(4)
for col, kode in zip(kolom, K.KPI):
    d = K.KPI[kode]
    v = kini.loc[mode, kode]
    s = kini_s.loc[mode, f"S_{kode}"]
    n = int(kini_s.loc[mode, f"n_{kode}"])
    sel = K.selisih_target(kode, v)
    if sel is None:
        teks_sel = "—"
    elif kode == "K3" and sel == 0:
        teks_sel = "di dalam pita target"
    else:
        teks_sel = f"{tanda(sel)} {'poin' if d.satuan == '%' else ''}".strip()
    arti = ""
    if kode == "K3":
        arti = "100 = setara median gaji negara yang sama"
        if pd.notna(v) and abs(v - 100) >= 1:
            arti += (f"; {angka(abs(v - 100), 0)}% {'di bawah pasar' if v < 100 else 'di atas pasar (biaya lebih)'}")
    elif kode == "K1":
        arti = "% pengembang dengan kepuasan 7–10 (skala 0–10)"
    elif kode == "K2":
        arti = "% pengembang dengan kepuasan 0–4; lebih rendah lebih baik"
    elif kode == "K4":
        arti = "% pengembang yang bekerja dengan mode ini"
    if mode in lalu.index and pd.notna(lalu.loc[mode, kode]) and pd.notna(v):
        dl = v - lalu.loc[mode, kode]
        if kode == "K3":
            baik = abs(v - 100) < abs(lalu.loc[mode, kode] - 100)
        else:
            baik = dl < 0 if kode == "K2" else dl > 0
        arah = "stabil" if abs(dl) < 0.05 else ("membaik" if baik else "memburuk")
        teks_lalu = f"{tanda(dl)} {'poin ' if d.satuan == '%' else ''}dari {tahun - 1} ({arah})"
    else:
        teks_lalu = "pembanding tahun lalu tidak tersedia"
    col.markdown(
        f"""<div class="kartu">
        <div class="nama">{d.kode} {d.nama}</div>
        <div class="nilai">{K.fmt(kode, v)}</div>
        <div class="arti">{arti}</div>
        <div class="sub">Target {d.target_teks} · selisih {teks_sel}<br>{teks_lalu}<br>
        n = {angka(n, 0)} {N_LABEL[kode]}</div>
        {chip(s, n, kode, tahun)}</div>""",
        unsafe_allow_html=True,
    )

st.write("")

# ------------------------------------------------------------------ 4 Scorecard  |  5 Tren pangsa
c4, c5 = st.columns(2)
with c4:
    st.markdown(f"#### Perbandingan tiga opsi keputusan · {tahun}")
    skor, maks = K.skor_opsi(kini_s), K.skor_maks(kini_s)
    tertinggi = skor.max()
    kepala = ""
    for m in K.MODES:
        lencana = []
        if skor[m] == tertinggi and maks[m] > 0:
            lencana.append('<span class="lencana terbaik">★ Skor tertinggi</span>')
        if m == mode:
            lencana.append('<span class="lencana dilihat">◉ Sedang dilihat</span>')
        kepala += (f'<th class="{"pilih" if m == mode else ""}">{K.OPSI[m]}<br>'
                   f'<span style="font-size:1.05rem">Skor {int(skor[m])} / {int(maks[m])}</span><br>'
                   f'{" ".join(lencana)}</th>')
    baris = ""
    for kode, d in K.KPI.items():
        sel = "".join(
            f'<td class="{"pilih" if m == mode else ""}"><b>{K.fmt(kode, kini.loc[m, kode])}</b><br>'
            f'{chip(kini_s.loc[m, f"S_{kode}"], int(kini_s.loc[m, f"n_{kode}"]), kode, tahun)}</td>' for m in K.MODES)
        baris += (f"<tr><td><b>{kode}</b> {d.nama}<br><span class='kecil'>target {d.target_teks}</span></td>"
                  f"{sel}</tr>")
    st.markdown(f'<table class="sc"><tr><th>KPI</th>{kepala}</tr>{baris}</table>', unsafe_allow_html=True)
    st.caption("Skor: ✔ Memenuhi = 2 · ▲ Perlu perhatian = 1 · ✖ Kritis = 0 · ○ tidak dinilai "
               "(skor maksimum ikut berkurang). Kolom berlatar biru = opsi yang sedang dilihat, bukan rekomendasi.")

with c5:
    t4 = tampil[tampil["n_K4"] >= K.N_MIN]
    tr = t4.pivot(index="Tahun", columns="Mode", values="K4")
    fig = go.Figure()
    akhir_y, awal_y = {}, {}
    for m in K.MODES:
        if m not in tr or tr[m].dropna().empty:
            continue
        pilih = m == mode
        fig.add_trace(go.Scatter(x=tr.index, y=tr[m], mode="lines+markers", name=m, line=gaya_garis(m, pilih),
                                 marker=dict(size=8 if pilih else 6, color=AKSEN if pilih else ABU),
                                 hovertemplate=f"{m} %{{x}}: %{{y:.1f}}%<extra></extra>"))
        akhir_y[m], awal_y[m] = tr[m].dropna().iloc[-1], tr[m].dropna().iloc[0]
    jarak = 7.0
    for m, y in label_akhir(akhir_y, jarak).items():
        pilih = m == mode
        nyata = akhir_y[m]
        beda = nyata - awal_y[m]
        fig.add_annotation(x=tr[m].dropna().index[-1], y=y, yref="y", showarrow=False, xanchor="left", xshift=8,
                           text=f"<b>{m}</b> {angka(nyata)}%<br>({tanda(beda)} poin)", bgcolor=P["label"], align="left",
                           font=dict(color=AKSEN if pilih else TEKS_KECIL, size=12))
    for m, y in label_akhir(awal_y, jarak).items():
        fig.add_annotation(x=tr[m].dropna().index[0], y=y, showarrow=False, xanchor="right", xshift=-8,
                           text=f"{angka(awal_y[m])}%", font=dict(color=AKSEN if m == mode else TEKS_KECIL, size=11))
    fig.add_hline(y=30, line_dash="dash", line_color=P["acuan"], annotation_text="batas 30%",
                  annotation_position="bottom left", annotation_font_color=TEKS_KECIL)
    if 2025 in tr.index and tr.index.min() < 2025:
        fig.add_annotation(x=2025, y=float(tr.loc[2025].max()), text="2025: pilihan Hybrid<br>bertambah (definisi berubah)",
                           ay=-46, ax=-60, arrowcolor=P["acuan"], font=dict(size=11, color=TEKS_KECIL))
    if tahun in tr.index:
        fig.add_vline(x=tahun, line_color=P["sorot"], line_width=8, layer="below")
    fig.update_layout(title=K.judul_pangsa(tabel).replace(": ", ":<br>", 1))
    if len(tr):
        fig.update_xaxes(dtick=1, range=[tr.index.min() - 0.55, tr.index.max() + 1.25],
                         tickvals=list(tr.index))
    fig.update_yaxes(title="% responden", rangemode="tozero")
    st.plotly_chart(gaya(fig, 400).update_layout(margin_t=80), use_container_width=True, config=PLOTLY_CONFIG)

# ------------------------------------------------------------------ 6 Kepuasan  |  7 Indeks gaji
c6, c7 = st.columns(2)
with c6:
    kp = tampil.dropna(subset=["K1"])
    if kp.empty:
        st.markdown("**Kepuasan (K1, K2)**")
        st.info("Kepuasan baru tersedia sejak 2024, atau sampel pada filter ini kurang dari 30 per mode.")
    else:
        fig = make_subplots(rows=1, cols=2, subplot_titles=("K1 Tingkat puas (%)", "K2 Tingkat kurang puas (%)"),
                            horizontal_spacing=0.16)
        for i, (kode, target) in enumerate([("K1", 70), ("K2", 10)], start=1):
            pv = kp.pivot(index="Tahun", columns="Mode", values=kode)
            ujung = {}
            for m in K.MODES:
                if m not in pv or pv[m].dropna().empty:
                    continue
                pilih = m == mode
                fig.add_trace(go.Scatter(x=pv.index, y=pv[m], mode="lines+markers", name=m,
                                         line=gaya_garis(m, pilih), marker=dict(color=AKSEN if pilih else ABU),
                                         hovertemplate=f"{m} %{{x}}: %{{y:.1f}}%<extra></extra>"), row=1, col=i)
                ujung[m] = pv[m].dropna().iloc[-1]
            rentang = max(pv.max().max(), target) - min(pv.min().min(), target)
            for m, y in label_akhir(ujung, max(rentang, 4) * 0.09).items():
                fig.add_annotation(x=pv[m].dropna().index[-1], y=y, text=m, xanchor="left", xshift=6,
                                   showarrow=False, font=dict(size=11, color=AKSEN if m == mode else TEKS_KECIL),
                                   row=1, col=i)
            fig.add_hline(y=target, line_dash="dash", line_color=P["acuan"], row=1, col=i,
                          annotation_text=f"target {target}%", annotation_position="top left",
                          annotation_font=dict(size=11, color=TEKS_KECIL))
            fig.update_xaxes(dtick=1, range=[pv.index.min() - 0.2, pv.index.max() + 0.7], row=1, col=i)
        judul = "Kepuasan 2024–2026"
        if {2025, 2026} <= set(kp["Tahun"]):
            a = kp[kp["Tahun"] == 2025].set_index("Mode")["K1"].reindex(K.MODES)
            b = kp[kp["Tahun"] == 2026].set_index("Mode")["K1"].reindex(K.MODES)
            if a.notna().all() and b.notna().all() and (b < a).all():
                judul += ": 2026 turun di semua mode"
        fig.update_layout(title=judul)
        st.plotly_chart(gaya(fig, 360), use_container_width=True, config=PLOTLY_CONFIG)

with c7:
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.12,
                        subplot_titles=(f"{tahun} · 100 = median negara", "Tren 2022–2026"))
    fig.add_vrect(x0=95, x1=110, fillcolor=P["pita"], line_width=0, layer="below", row=1, col=1)
    fig.add_vline(x=100, line_dash="dot", line_color=P["acuan"], layer="below", row=1, col=1)
    for m in K.MODES:
        v = kini.loc[m, "K3"]
        if pd.isna(v):
            continue
        pilih = m == mode
        fig.add_trace(go.Scatter(x=[v], y=[K.OPSI[m]], mode="markers+text", text=[angka(v)],
                                 textposition="middle right" if v < 100 else "middle left",
                                 marker=dict(size=16 if pilih else 12, color=AKSEN if pilih else ABU,
                                             symbol="circle" if pilih else "diamond"),
                                 hovertemplate=f"{m}: %{{x:.1f}}<extra></extra>"), row=1, col=1)
    fig.update_xaxes(range=[60, 130], title="indeks (pita biru = target 95–110)", row=1, col=1)
    tg = tampil.pivot(index="Tahun", columns="Mode", values="K3")
    ujung = {}
    for m in K.MODES:
        if m in tg and tg[m].dropna().size:
            pilih = m == mode
            fig.add_trace(go.Scatter(x=tg.index, y=tg[m], mode="lines", line=gaya_garis(m, pilih),
                                     hovertemplate=f"{m} %{{x}}: %{{y:.1f}}<extra></extra>"), row=1, col=2)
            ujung[m] = tg[m].dropna().iloc[-1]
    for m, y in label_akhir(ujung, 6).items():
        fig.add_annotation(x=tg[m].dropna().index[-1], y=y, text=m, xanchor="left", xshift=4, showarrow=False,
                           font=dict(size=11, color=AKSEN if m == mode else TEKS_KECIL), row=1, col=2)
    fig.add_hrect(y0=95, y1=110, fillcolor=P["pita"], line_width=0, layer="below", row=1, col=2)
    fig.update_xaxes(range=[2021.7, 2027.6], tickvals=list(tg.index), ticktext=[f"{t % 100:02d}" for t in tg.index], tickangle=0, row=1, col=2)
    fig.update_yaxes(range=[60, 130], row=1, col=2)
    bagian = []
    for m in K.MODES:
        v = kini.loc[m, "K3"]
        if pd.notna(v) and abs(v - 100) >= 3:
            bagian.append(f"{m} {angka(abs(v - 100), 0)}% {'di bawah' if v < 100 else 'di atas'}")
    fig.update_layout(title=("Gaji vs median negara: " + "; ".join(bagian)) if bagian
                      else "Indeks gaji pasar per mode (K3)")
    st.plotly_chart(gaya(fig, 360), use_container_width=True, config=PLOTLY_CONFIG)

# ------------------------------------------------------------------ 8 Rincian dan definisi
st.markdown(f"#### Rincian {tahun}: nilai persis per mode")


def sel(v: float, d: int = 1) -> str:
    return "—" if pd.isna(v) else angka(v, d)


def tabel_html(df: pd.DataFrame, kelas: str = "rinci") -> str:
    kepala = "".join(f'<th class="{"" if i == 0 else "angka"}">{html.escape(c)}</th>' for i, c in enumerate(df.columns))
    isi = "".join("<tr>" + "".join(f'<td class="{"" if i == 0 else "angka"}">{html.escape(str(x))}</td>'
                                   for i, x in enumerate(r)) + "</tr>" for r in df.itertuples(index=False))
    return f'<table class="{kelas}"><tr>{kepala}</tr>{isi}</table>'


rinci = pd.DataFrame({
    "Opsi": [K.OPSI[m] for m in K.MODES],
    "n (mode kerja)": [sel(kini_s.loc[m, "n_mode"], 0) for m in K.MODES],
    "K1 % puas": [sel(kini.loc[m, "K1"]) for m in K.MODES],
    "K2 % kurang puas": [sel(kini.loc[m, "K2"]) for m in K.MODES],
    "Rata-rata kepuasan (0–10)": [sel(kini.loc[m, "RataJobSat"] if pd.notna(kini.loc[m, "K1"]) else float("nan"), 2)
                                  for m in K.MODES],
    "Median gaji (USD)": [sel(kini.loc[m, "MedianGaji"], 0) for m in K.MODES],
    "K3 indeks gaji": [sel(kini.loc[m, "K3"]) for m in K.MODES],
    "K4 pangsa %": [sel(kini.loc[m, "K4"]) for m in K.MODES],
    "% pakai AI": [sel(kini.loc[m, "PakaiAI"]) for m in K.MODES],
})
st.markdown(tabel_html(rinci), unsafe_allow_html=True)
st.caption("— = tidak tersedia (kepuasan sejak 2024, pemakaian AI sejak 2023) atau n < 30. "
           "Median gaji gabungan antarnegara dipengaruhi komposisi negara; untuk membandingkan mode, gunakan K3.")

with st.expander("Data tren 2022–2026 dalam bentuk tabel (nilai di semua grafik)"):
    tren = tampil.assign(Opsi=tampil["Mode"].map(K.OPSI)).sort_values(["Mode", "Tahun"])
    tren = pd.DataFrame({
        "Opsi": tren["Opsi"], "Tahun": tren["Tahun"].astype(str),
        "K1 % puas": tren["K1"].map(sel), "K2 % kurang puas": tren["K2"].map(sel),
        "K3 indeks gaji": tren["K3"].map(sel), "K4 pangsa %": tren["K4"].map(sel),
        "n (mode kerja)": tren["n_mode"].map(lambda v: sel(v, 0)),
    })
    st.markdown(tabel_html(tren), unsafe_allow_html=True)

with st.expander("Definisi KPI, aturan status, populasi, dan keterbatasan"):
    st.markdown("**Definisi dan target**")
    st.markdown(tabel_html(pd.DataFrame([{"KPI": f"{d.kode} {d.nama}", "Rumus": d.rumus, "Target": d.target_teks}
                                         for d in K.KPI.values()])), unsafe_allow_html=True)
    st.markdown(
        """
**Istilah:** *kepuasan* = jawaban skala 0–10 atas kepuasan kerja; *median* = nilai tengah (separuh responden
di bawahnya); *n* = jumlah responden yang dihitung; *indeks gaji 100* = setara median gaji semua mode di negara
yang sama.

**Aturan status:** K1 ✔ ≥ 70%, ▲ 65–<70%, ✖ < 65% · K2 ✔ ≤ 10%, ▲ > 10–13%, ✖ > 13% ·
K3 ✔ 95–110, ▲ 85–<95 atau > 110–120, ✖ < 85 atau > 120 (di atas 110 berarti biaya gaji lebih tinggi dari pasar) ·
K4 ✔ ≥ 30%, ▲ 20–<30%, ✖ < 20% · ○ bila n < 30 (sampel kecil, nilai tidak ditampilkan) atau data belum tersedia.

**Populasi:** pengembang profesional berstatus karyawan (2026: `CodeMain` = membuat kode sebagai bagian utama pekerjaan).
Gaji < USD 1.000 dikeluarkan. Mode: Remote; Hybrid (termasuk dua jenis Hybrid dan “Your choice” sejak 2025); Kantor.

**Keterbatasan:** responden berbeda tiap tahun dan memilih ikut sendiri; tren menggambarkan perubahan populasi responden.
Selisih antar-mode adalah hubungan, bukan sebab-akibat. Gaji nominal USD tanpa penyesuaian inflasi.
Data pasar ini menjadi patokan kebijakan, bukan pengukuran tim internal.

**Sumber:** Stack Overflow Developer Survey 2022–2026 (gaji juga tersedia 2021), arsip StackExchange/Survey (lisensi ODbL).
        """
    )

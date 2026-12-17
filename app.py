from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

st.set_page_config(
    page_title="EAS SPS | PINN Dashboard",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    :root {
        --ink: #14243b;
        --muted: #718096;
        --teal: #168b91;
        --teal-dark: #116b75;
        --line: #e4eaf1;
        --paper: #f3f6fa;
        --white: #ffffff;
    }

    html, body, [class*="css"] { font-family: 'DM Sans', 'Segoe UI', sans-serif; }
    .stApp { background: var(--paper); color: var(--ink); }
    [data-testid="stHeader"] { background: rgba(243,246,250,.86); }
    [data-testid="stToolbar"] { right: 1.5rem; }
    .block-container { max-width: 1500px; padding-top: 1.35rem; padding-bottom: 3.2rem; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101d34 0%, #142b46 58%, #123b4a 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
    [data-testid="stSidebar"] * { color: #edf5fb; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #aebfd0; }
    .side-brand { display:flex; align-items:center; gap:11px; margin: .25rem 0 .3rem 0; }
    .side-mark { width:38px; height:38px; display:flex; align-items:center; justify-content:center; border-radius:12px; background:linear-gradient(135deg,#2bb6ad,#24748d); color:white; font-weight:800; font-family:'Manrope',sans-serif; box-shadow:0 7px 18px rgba(25,177,169,.22); }
    .side-title { color:#fff; font-family:'Manrope',sans-serif; font-size:1.08rem; font-weight:800; letter-spacing:-.02em; }
    .side-subtitle { color:#9db1c5; font-size:.75rem; margin-top:2px; }
    [data-testid="stSidebar"] [data-testid="stRadio"] > div { gap: .35rem; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        padding: .62rem .72rem; border-radius: 10px; border: 1px solid transparent;
        transition: background .18s ease, border .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:rgba(255,255,255,.08); }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background:linear-gradient(90deg,rgba(36,177,169,.22),rgba(36,177,169,.08));
        border-color:rgba(89,211,199,.25);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label p { color:#eaf3fa !important; font-weight:600; font-size:.88rem; }
    .side-foot { border-top:1px solid rgba(255,255,255,.14); margin-top:1.25rem; padding-top:1rem; color:#91a8bd; font-size:.73rem; line-height:1.65; }

    /* Hero and section hierarchy */
    .hero {
        position:relative; overflow:hidden; padding:1.65rem 1.9rem; border-radius:22px;
        background:linear-gradient(112deg,#12243e 0%,#1d4665 58%,#167b80 100%);
        color:white; margin:.15rem 0 1.6rem 0; box-shadow:0 14px 34px rgba(20,48,76,.14);
    }
    .hero:after { content:''; position:absolute; width:300px; height:300px; border:1px solid rgba(255,255,255,.12); border-radius:50%; right:-80px; top:-175px; box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.025); }
    .hero-kicker { color:#9fe5df; text-transform:uppercase; letter-spacing:.16em; font-size:.68rem; font-weight:800; margin-bottom:.55rem; }
    .hero h1 { font-family:'Manrope',sans-serif; font-size:clamp(1.55rem,2.4vw,2.15rem); letter-spacing:-.045em; line-height:1.15; margin:0 0 .5rem 0; color:white; }
    .hero p { color:#d6e6ef; margin:0; font-size:.93rem; max-width:850px; }
    .hero-tag { display:inline-block; margin-top:1rem; padding:.34rem .68rem; border:1px solid rgba(255,255,255,.22); border-radius:999px; color:#e4f6f3; font-size:.7rem; background:rgba(255,255,255,.08); }
    .section-kicker { color:var(--teal-dark); font-weight:800; letter-spacing:.13em; text-transform:uppercase; font-size:.68rem; margin: .15rem 0 .25rem 0; }
    h1,h2,h3,h4 { font-family:'Manrope','Segoe UI',sans-serif !important; color:var(--ink); letter-spacing:-.025em; }
    h2, h3 { margin-top:.35rem; }
    [data-testid="stCaptionContainer"] { color:var(--muted); }

    /* Metric cards */
    .metric-card {
        position:relative; overflow:hidden; background:linear-gradient(145deg,#fff 0%,#fbfdff 100%);
        border:1px solid var(--line); border-radius:16px; padding:16px 18px; min-height:112px;
        box-shadow:0 4px 15px rgba(19,42,69,.045); transition:transform .18s ease, box-shadow .18s ease;
    }
    .metric-card:before { content:''; position:absolute; left:0; top:0; bottom:0; width:3px; background:linear-gradient(180deg,#27b7aa,#247a91); }
    .metric-card:hover { transform:translateY(-2px); box-shadow:0 10px 24px rgba(19,42,69,.085); }
    .metric-label { color:#748398; font-size:.69rem; font-weight:800; letter-spacing:.08em; }
    .metric-value { color:#142b46; font-family:'Manrope',sans-serif; font-size:1.72rem; font-weight:800; letter-spacing:-.04em; margin-top:7px; line-height:1.1; }
    .metric-help { color:#7d8b9c; font-size:.72rem; margin-top:6px; }
    div[data-testid="stMetric"] { background:white; border:1px solid var(--line); border-radius:14px; padding:13px 15px; box-shadow:0 3px 12px rgba(19,42,69,.035); }
    div[data-testid="stMetric"] label { color:#738398; }

    /* Interactive controls */
    div[data-testid="stTabs"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:7px 9px 0 9px; box-shadow:0 3px 12px rgba(19,42,69,.025); }
    div[data-testid="stTabs"] button { font-weight:700; color:#68798d; }
    div[data-testid="stTabs"] button[aria-selected="true"] { color:#117b80; }
    div[data-testid="stSelectbox"] > div > div, div[data-testid="stMultiSelect"] > div > div,
    div[data-testid="stNumberInput"] input, div[data-testid="stTextInput"] input {
        border-radius:10px; border-color:#dce5ee; background:#fff;
    }
    .stSlider [data-baseweb="slider"] { padding-top:.3rem; }
    .stButton button, .stDownloadButton button { border-radius:10px; font-weight:700; border:1px solid #dce5ee; }
    .stButton button[kind="primary"] { background:linear-gradient(100deg,#167d83,#229d9b); border:0; }

    /* Tables, charts, notices */
    [data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; background:#fff; }
    [data-testid="stPlotlyChart"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:5px; box-shadow:0 3px 12px rgba(19,42,69,.025); }
    [data-testid="stAlert"] { border-radius:12px; }
    hr { border-color:#e2e9f0; margin:1.35rem 0; }
    .small-note { color:#718096; font-size:.82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Data helpers ----------
@st.cache_data(show_spinner=False)
def load_json(rel: str) -> dict[str, Any]:
    path = ROOT / rel
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv(rel: str) -> pd.DataFrame:
    path = ROOT / rel
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_npz(rel: str) -> dict[str, np.ndarray]:
    path = ROOT / rel
    if not path.exists():
        return {}
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files if k != "metadata_json"}


def metric(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-help">{help_text}</div></div>',
        unsafe_allow_html=True,
    )


def section_header(kicker: str, title: str, description: str = "") -> None:
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.subheader(title)
    if description:
        st.caption(description)


def show_figure(rel: str, caption: str, use_container_width: bool = True) -> None:
    path = ROOT / rel
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=use_container_width)
    else:
        st.info(f"Visual belum tersedia pada paket: {rel}")


def fmt(value: Any, digits: int = 3) -> str:
    try:
        if pd.isna(value):
            return "N/A"
        return f"{float(value):,.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def safe_mean(values) -> float:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float("nan")


def download_csv(df: pd.DataFrame, filename: str, label: str = "Unduh CSV") -> None:
    if not df.empty:
        st.download_button(label, df.to_csv(index=False).encode("utf-8-sig"), filename, "text/csv")


# ---------- Load core outputs ----------
p1 = load_json("results/part1_metrics.json")
p1_sub = p1.get("subparts", {})
p2 = load_json("results/part2_metrics.json")
p3 = load_csv("results/part3/tables/part3_grid_summary_mean_sd.csv")
p4_sensors = load_csv("results/part4/tables/part4_all_sensor_results.csv")
p4_tau = load_csv("results/part4/tables/part4_tau_across_samples.csv")
p4_freq = load_csv("results/part4/tables/part4_frequency_validation_summary.csv")
p2_params = load_csv("results/part2/part2_parameters.csv")
p2_ablation = load_csv("results/part2/part2_ablation_complete.csv")
bonus = load_json("results/bonus_uci270_v42_causal/bonus_v42_results.json")
bonus_metrics = load_csv("results/bonus_uci270_v42_causal/bonus_v42_metrics.csv")
bonus_predictions = load_csv("results/bonus_uci270_v42_causal/bonus_v42_predictions.csv")

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown(
        '<div class="side-brand"><div class="side-mark">SPS</div>'
        '<div><div class="side-title">EAS SPS PINN</div>'
        '<div class="side-subtitle">Research dashboard · 2026/2027</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    page = st.radio(
        "NAVIGASI PROYEK",
        [
            "Project Overview",
            "Part 1 · Signal Processing",
            "Part 2 · System Identification",
            "Part 3 · Inverse Problem PINN",
            "Part 4 · Continuous-Time PINN",
            "Bonus · UCI 270 Drift",
        ],
        label_visibility="collapsed",
    )
    st.markdown(
        '<div class="side-foot">Dashboard membaca hasil eksperimen tersimpan dari folder <b>results/</b> dan <b>figures/</b>.<br><br>'
        '<b>Version 2.0</b><br>Gas Sensor Array · PINN · Drift Analysis</div>',
        unsafe_allow_html=True,
    )


# ---------- Header ----------
page_meta = {
    "Project Overview": ("RESEARCH CONSOLE", "Physics-Informed Neural Network", "Ringkasan proyek, dataset, dan alur eksperimen analisis sensor gas.", "PROJECT OVERVIEW"),
    "Part 1 · Signal Processing": ("PART 01 · PREPROCESSING", "Signal Processing", "Dari sinyal mentah menuju sinyal yang seragam, bersih, dan siap dianalisis.", "UCI 322 · UCI 308"),
    "Part 2 · System Identification": ("PART 02 · SYSTEM IDENTIFICATION", "System Identification", "Identifikasi dinamika chamber dan karakteristik respons setiap sensor MOX.", "UCI 322"),
    "Part 3 · Inverse Problem PINN": ("PART 03 · INVERSE PROBLEM", "Inverse Problem PINN", "Rekonstruksi konsentrasi gas menggunakan informasi sensor dan kendala fisika.", "UCI 322"),
    "Part 4 · Continuous-Time PINN": ("PART 04 · CONTINUOUS-TIME MODEL", "Continuous-Time PINN", "Estimasi input laten dan konstanta waktu sensor melalui model kontinu.", "UCI 308"),
    "Bonus · UCI 270 Drift": ("BONUS · GENERALIZATION & DRIFT", "UCI 270 Sensor Drift Analysis", "Evaluasi kemampuan model menghadapi perubahan karakteristik sensor antar-batch.", "UCI 270 · BATCH 1–10"),
}
kicker, hero_title, hero_desc, hero_tag = page_meta[page]
st.markdown(
    f'<div class="hero"><div class="hero-kicker">{kicker}</div>'
    f'<h1>{hero_title}</h1><p>{hero_desc}</p><span class="hero-tag">{hero_tag}</span></div>',
    unsafe_allow_html=True,
)


# ---------- Overview ----------
if page == "Project Overview":
    section_header("PROJECT SUMMARY", "Gambaran Umum Proyek", "Satu alur analisis dari sinyal mentah hingga estimasi konsentrasi dan evaluasi drift.")
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric("DATASET", "3", "UCI 322 · UCI 308 · UCI 270")
    with c2: metric("SENSOR MOX", "16", "Kanal sensor pada array")
    with c3: metric("BAGIAN ANALISIS", "5", "Part 1–4 dan bonus drift")
    with c4: metric("BATCH UCI 270", "10", "Rentang observasi 36 bulan")

    st.markdown("### Peta alur eksperimen")
    flow = st.columns(5)
    steps = [
        ("01", "Signal Processing", "UCI 322 + 308"),
        ("02", "System ID", "P1 · UCI 322"),
        ("03", "Inverse Problem", "P2 · UCI 322"),
        ("04", "Continuous PINN", "P3 · UCI 308"),
        ("05", "Sensor Drift", "Bonus · UCI 270"),
    ]
    for col, (n, title, sub) in zip(flow, steps):
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>STAGE {n}</div><b>{title}</b><div class='metric-help'>{sub}</div></div>", unsafe_allow_html=True)

    st.markdown("### Ringkasan hasil utama")
    main_rows = []
    if not p2_ablation.empty:
        main = p2_ablation[p2_ablation["variant"].eq("main_asymmetric_chamber_W300")]
        for _, r in main.iterrows():
            main_rows.append({"Bagian": "Part 2 · " + r["dataset"], "Metrik": "Mean test R²", "Hasil": fmt(r["mean_r2_test"], 3)})
    if not p4_tau.empty:
        main_rows.append({"Bagian": "Part 4 · UCI 308", "Metrik": "Mean τ antar-sensor (s)", "Hasil": fmt(p4_tau["tau_mean_s"].mean(), 3)})
        main_rows.append({"Bagian": "Part 4 · UCI 308", "Metrik": "Mean CV τ (%)", "Hasil": fmt(p4_tau["tau_cv_percent"].mean(), 3)})
    if not p4_freq.empty:
        main_rows.append({"Bagian": "Part 4 · UCI 308", "Metrik": "Rasio RMSE model rata-rata", "Hasil": fmt(p4_freq["model_ratio_rmse"].mean(), 3)})
    if main_rows:
        st.dataframe(pd.DataFrame(main_rows), use_container_width=True, hide_index=True)

    st.markdown("### Dataset yang digunakan")
    ds = pd.DataFrame([
        ["UCI 322", "Dynamic gas mixtures", "100 Hz", "Part 1, P1, P2"],
        ["UCI 308", "Flow modulation", "25 Hz", "Part 1.6, P3"],
        ["UCI 270", "Sensor drift", "Feature dataset", "Bonus"],
    ], columns=["Dataset", "Karakteristik", "Sampling", "Pemakaian"])
    st.dataframe(ds, use_container_width=True, hide_index=True)
    st.info("Interpretasi utama: performa model berbeda antar-dataset dan antar-gas. Dashboard menampilkan hasil yang tercatat, termasuk kanal atau gas yang performanya kurang baik.")


# ---------- Part 1 ----------
elif page == "Part 1 · Signal Processing":
    section_header("PART 1 · PREPROCESSING", "Signal Processing", "Prapemrosesan, analisis spektrum, filter anti-aliasing, turunan, respons tangga, dan flow modulation.")
    grid = p1_sub.get("1.1_uniform_grid", {})
    co = grid.get("ethylene_CO", {})
    em = grid.get("ethylene_methane", {})
    fir = p1_sub.get("1.3_fir_decimation", {})
    stage1, stage2 = fir.get("stage1", {}), fir.get("stage2", {})
    a, b, c, d = st.columns(4)
    with a: metric("SAMPLING AWAL", "100 Hz", "UCI 322")
    with b: metric("GRID CO", f"{co.get('rows_uniform', 0):,}", "Sampel setelah grid seragam")
    with c: metric("FIR STOPBAND 1", f"{stage1.get('minimum_stopband_attenuation_db', 0):.1f} dB", "100 → 10 Hz")
    with d: metric("FIR STOPBAND 2", f"{stage2.get('minimum_stopband_attenuation_db', 0):.1f} dB", "10 → 1 Hz")

    tab1, tab2, tab3 = st.tabs(["Signal Explorer", "PSD & FIR", "Derivative, Step & Flow"])
    with tab1:
        st.markdown("#### Eksplorasi sinyal UCI 322 (cache 1 Hz)")
        dataset_choice = st.selectbox("Pilih campuran gas", ["ethylene_CO", "ethylene_methane"], key="p1_dataset")
        npz_path = f"processed/uci322/{dataset_choice}_1Hz.npz"
        arrays = load_npz(npz_path)
        if arrays:
            t = arrays["time_s"]
            gx = arrays["gas_x_ppm"]
            ge = arrays["gas_e_ppm"]
            sens = arrays["sensors"]
            sensor_no = st.selectbox("Pilih kanal sensor", list(range(1, sens.shape[1] + 1)), index=3, key="p1_sensor")
            max_t = int(t[-1])
            default_end = min(15200, max_t)
            default_start = min(14000, max(0, default_end - 1200))
            tr = st.slider("Rentang waktu (detik)", 0, max_t, (default_start, default_end), step=10, key="p1_timerange")
            mask = (t >= tr[0]) & (t <= tr[1])
            idx = np.where(mask)[0]
            if len(idx) > 1600:
                idx = idx[::max(1, len(idx)//1600)]
            df = pd.DataFrame({"Waktu (s)": t[idx], "Gas X (ppm)": gx[idx], "Ethylene (ppm)": ge[idx], f"Sensor {sensor_no:02d}": sens[idx, sensor_no-1]})
            left, right = st.columns([1.6, 1])
            with left:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df["Waktu (s)"], y=df[f"Sensor {sensor_no:02d}"], name=f"Sensor {sensor_no:02d}", line=dict(color="#176b87", width=1.6)))
                fig.update_layout(height=390, template="plotly_white", xaxis_title="Waktu (s)", yaxis_title="Output sensor", margin=dict(l=15,r=15,t=30,b=15), legend=dict(orientation="h"))
                st.plotly_chart(fig, use_container_width=True)
            with right:
                gfig = go.Figure()
                gfig.add_trace(go.Scatter(x=df["Waktu (s)"], y=df["Gas X (ppm)"], name="Gas X", line=dict(color="#d97706")))
                gfig.add_trace(go.Scatter(x=df["Waktu (s)"], y=df["Ethylene (ppm)"], name="Ethylene", line=dict(color="#0f766e")))
                gfig.update_layout(height=390, template="plotly_white", xaxis_title="Waktu (s)", yaxis_title="Set point (ppm)", margin=dict(l=15,r=15,t=30,b=15), legend=dict(orientation="h"))
                st.plotly_chart(gfig, use_container_width=True)
            st.caption("Sinyal sensor ditampilkan dari cache hasil preprocessing 1 Hz, bukan dari file mentah 100 Hz.")
        else:
            st.warning("Cache 1 Hz tidak ditemukan. Pastikan folder processed/uci322 ikut disertakan.")

    with tab2:
        l, r = st.columns(2)
        with l:
            show_figure("figures/part1/part1_2_welch_psd_100Hz.png", "Welch PSD pada sampling 100 Hz")
        with r:
            show_figure("figures/part1/part1_3_fir_responses.png", "Respons filter FIR Kaiser dan proses desimasi")
        st.markdown("#### Parameter filter")
        fir_rows = []
        for name, s in [("Stage 1 · 100 → 10 Hz", stage1), ("Stage 2 · 10 → 1 Hz", stage2)]:
            fir_rows.append({"Tahap": name, "Passband (Hz)": s.get("passband_edge_hz"), "Stopband (Hz)": s.get("stopband_edge_hz"), "Taps": s.get("num_taps"), "Attenuation (dB)": s.get("minimum_stopband_attenuation_db")})
        st.dataframe(pd.DataFrame(fir_rows), use_container_width=True, hide_index=True)
        st.caption("Implementasi filter dibandingkan dengan SciPy pada sampel validasi; ringkasan error numerik tersedia di JSON Part 1.")

    with tab3:
        l, r = st.columns(2)
        with l:
            show_figure("figures/part1/part1_4_derivative_comparison.png", "Perbandingan turunan Savitzky–Golay dan finite difference")
            show_figure("figures/part1/part1_5_step_response_examples.png", "Contoh respons tangga dan fitting dinamik sensor")
        with r:
            show_figure("figures/part1/part1_6_uci308_analysis.png", "Analisis flow modulation UCI 308")
            show_figure("figures/part1/part1_4_derivative_noise.png", "Evaluasi roughness turunan")


# ---------- Part 2 ----------
elif page == "Part 2 · System Identification":
    section_header("PART 2 · P1", "System Identification", "Identifikasi parameter chamber dan respons sensor MOX menggunakan simulasi ODE terdiferensiasi.")
    ds_map = {"Ethylene–CO": "ethylene_CO", "Ethylene–Methane": "ethylene_methane"}
    chosen = st.selectbox("Pilih dataset", list(ds_map.keys()))
    ds_key = ds_map[chosen]
    sub = p2_params[p2_params["dataset"].eq(ds_key)].copy() if not p2_params.empty else pd.DataFrame()
    ab = p2_ablation[p2_ablation["dataset"].eq(ds_key)].copy() if not p2_ablation.empty else pd.DataFrame()
    if not sub.empty:
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric("MEAN TEST R²", fmt(sub["r2_test"].mean()), "Rata-rata seluruh kanal yang digunakan")
        with c2: metric("MEDIAN τ UP", f"{sub['tau_up_s'].median():.2f} s", "Respons naik")
        with c3: metric("MEDIAN τ DOWN", f"{sub['tau_down_s'].median():.2f} s", "Respons turun")
        with c4: metric("KANAL FIT", str(len(sub)), "Sensor 2 dikecualikan")
        left, right = st.columns(2)
        with left:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=sub.sensor, y=sub.r2_train, name="Train", marker_color="#7aa6c2"))
            fig.add_trace(go.Bar(x=sub.sensor, y=sub.r2_test, name="Test", marker_color="#176b87"))
            fig.update_layout(barmode="group", template="plotly_white", height=370, xaxis_title="Sensor", yaxis_title="R²", title="R² per sensor", margin=dict(l=10,r=10,t=45,b=10))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=sub.sensor, y=sub.tau_up_s, name="τ naik", marker_color="#0f766e"))
            fig.add_trace(go.Bar(x=sub.sensor, y=sub.tau_down_s, name="τ turun", marker_color="#d97706"))
            fig.update_layout(barmode="group", template="plotly_white", height=370, xaxis_title="Sensor", yaxis_title="Konstanta waktu (s)", title="Konstanta waktu per sensor", margin=dict(l=10,r=10,t=45,b=10))
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("#### Parameter sensor")
        st.dataframe(sub[["sensor","beta","tau_up_s","tau_down_s","r2_train","r2_validation","r2_test"]].round(4), use_container_width=True, hide_index=True)
        download_csv(sub, f"part2_parameters_{ds_key}.csv")
    else:
        st.warning("Tabel parameter Part 2 tidak ditemukan untuk dataset ini.")

    st.markdown("#### Ablation study")
    if not ab.empty:
        st.dataframe(ab[[c for c in ["variant","W_s","tau_mode","chamber","mean_r2_train","mean_r2_validation","mean_r2_test"] if c in ab.columns]].round(4), use_container_width=True, hide_index=True)
        fig = px.bar(ab, x="variant", y="mean_r2_test", color="variant", title="Perbandingan test R² antar konfigurasi", template="plotly_white")
        fig.update_layout(showlegend=False, height=330, xaxis_title="Konfigurasi", yaxis_title="Mean test R²")
        st.plotly_chart(fig, use_container_width=True)
    show_figure("figures/part2/part2_training_curves.png", "Kurva pelatihan model Part 2")
    st.warning("Kinerja tidak seragam antar-kanal. Sensor dengan R² test negatif tetap ditampilkan dan tidak disembunyikan dari evaluasi.")


# ---------- Part 3 ----------
elif page == "Part 3 · Inverse Problem PINN":
    section_header("PART 3 · P2", "Inverse Problem PINN", "Estimasi konsentrasi gas dari respons sensor dengan variasi fraksi label dan bobot residual fisika λ.")
    if not p3.empty:
        ds = st.selectbox("Pilih dataset", sorted(p3["dataset"].unique()), key="p3_dataset")
        d = p3[p3["dataset"].eq(ds)].copy()
        c1, c2, c3 = st.columns(3)
        with c1: metric("GRID CONFIG", str(len(d)), "Kombinasi fraksi label × λ")
        with c2: metric("LABEL FRACTIONS", str(d["fraction"].nunique()), "Tingkat ketersediaan label")
        with c3: metric("λ VALUES", str(d["lambda"].nunique()), "Bobot residual fisika")
        gas_metric = st.radio("Metrik konsentrasi", ["Gas X", "Ethylene"], horizontal=True)
        rmse_col = "rmse_x_mean" if gas_metric == "Gas X" else "rmse_e_mean"
        r2_col = "r2_x_mean" if gas_metric == "Gas X" else "r2_e_mean"
        lag_col = "lag_x_mean" if gas_metric == "Gas X" else "lag_e_mean"
        pivot = d.pivot(index="fraction", columns="lambda", values=rmse_col)
        fig = px.imshow(pivot, text_auto=".2f", aspect="auto", color_continuous_scale="YlGnBu_r", labels=dict(x="λ", y="Fraksi label", color="RMSE (ppm)"), title=f"Grid RMSE · {gas_metric}")
        fig.update_layout(template="plotly_white", height=390)
        st.plotly_chart(fig, use_container_width=True)
        l, r = st.columns(2)
        with l:
            show_figure(f"figures/part3/part3_heatmap_{ds}.png", f"Heatmap hasil grid {ds}")
        with r:
            show_figure(f"figures/part3/part3_actual_vs_estimated_1200s_{ds}.png", f"Konsentrasi aktual vs estimasi {ds}")
        st.markdown("#### Detail hasil grid")
        show_cols = ["fraction","lambda",rmse_col,r2_col,lag_col,"physics_resid_mean","val_objective_mean","n_label_samples"]
        st.dataframe(d[show_cols].sort_values(["fraction","lambda"]).round(4), use_container_width=True, hide_index=True)
        download_csv(d, f"part3_grid_{ds}.csv")
        st.caption("RMSE, R², dan lag ditampilkan sebagai rerata antar-seed sesuai ringkasan eksperimen. Performa bergantung pada dataset, jumlah label, dan λ.")
    else:
        st.warning("Ringkasan grid Part 3 tidak ditemukan.")


# ---------- Part 4 ----------
elif page == "Part 4 · Continuous-Time PINN":
    section_header("PART 4 · P3", "Continuous-Time PINN", "Estimasi input laten bersama u(t), konstanta waktu 16 sensor, dan validasi respons pada domain frekuensi.")
    if not p4_sensors.empty:
        samples = p4_sensors[["sample","label","batch"]].drop_duplicates().sort_values("sample")
        sample_labels = {int(r.sample): f"Sample {int(r.sample)} · {r.label} · {r.batch}" for r in samples.itertuples()}
        sample_no = st.selectbox("Pilih sampel", list(sample_labels.keys()), format_func=lambda x: sample_labels[x])
        d = p4_sensors[p4_sensors["sample"].eq(sample_no)].copy()
        freq = p4_freq[p4_freq["sample"].eq(sample_no)] if not p4_freq.empty else pd.DataFrame()
        c1, c2, c3 = st.columns(3)
        with c1: metric("MEAN τ", f"{d['tau_s'].mean():.3f} s", "Rata-rata 16 sensor")
        with c2: metric("BREATHING PEAK", f"{float(freq.iloc[0]['fb_peak_hz']):.5f} Hz" if not freq.empty else "N/A", "Puncak spektrum teramati")
        with c3: metric("MODEL RATIO RMSE", fmt(freq.iloc[0]["model_ratio_rmse"]) if not freq.empty else "N/A", "Validasi rasio frekuensi")
        left, right = st.columns(2)
        with left:
            fig = px.bar(d, x="sensor", y="tau_s", color="tau_s", color_continuous_scale="Teal", title="Estimasi τ setiap sensor", template="plotly_white")
            fig.update_layout(height=360, xaxis_title="Sensor", yaxis_title="τ (s)", coloraxis_showscale=False)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=d.sensor, y=d.ratio_measured, mode="lines+markers", name="Measured"))
            fig.add_trace(go.Scatter(x=d.sensor, y=d.ratio_model, mode="lines+markers", name="PINN model"))
            fig.add_trace(go.Scatter(x=d.sensor, y=d.ratio_theory, mode="lines+markers", name="Theory"))
            fig.update_layout(template="plotly_white", height=360, title="Rasio respons frekuensi", xaxis_title="Sensor", yaxis_title="Rasio amplitudo")
            st.plotly_chart(fig, use_container_width=True)
        fit_col, freq_col = st.columns(2)
        sample_fig = {3: "part4_fit_u_3.png", 35: "part4_fit_u_35.png", 57: "part4_fit_u_57.png"}.get(int(sample_no))
        freq_fig = {3: "part4_frequency_validation_3.png", 35: "part4_frequency_validation_35.png", 57: "part4_frequency_validation_57.png"}.get(int(sample_no))
        with fit_col:
            if sample_fig: show_figure(f"figures/part4/{sample_fig}", "Kecocokan 16 sensor dan input laten u(t)")
        with freq_col:
            if freq_fig: show_figure(f"figures/part4/{freq_fig}", "Validasi domain frekuensi")
        st.markdown("#### Parameter seluruh sensor")
        st.dataframe(d[["sensor","tau_s","K_normalized","ratio_measured","ratio_model","ratio_theory"]].round(4), use_container_width=True, hide_index=True)
        download_csv(d, f"part4_sensor_parameters_sample_{sample_no}.csv")
    else:
        st.warning("Hasil sensor Part 4 tidak ditemukan.")
    if not p4_tau.empty:
        with st.expander("Stabilitas konstanta waktu antar-sampel"):
            st.dataframe(p4_tau.round(4), use_container_width=True, hide_index=True)
            show_figure("figures/part4/part4_tau_across_samples.png", "Perbandingan τ antar-sampel")
            show_figure("figures/part4/part4_tau_cv.png", "Koefisien variasi τ antar-sampel")


# ---------- Bonus ----------
elif page == "Bonus · UCI 270 Drift":
    section_header("BONUS · SENSOR DRIFT", "UCI 270 Sensor Drift Analysis", "Evaluasi estimasi konsentrasi lintas batch dengan kalibrasi awal dan adaptasi drift batch saat ini.")
    st.markdown("**Desain evaluasi:** kalibrasi berlabel pada batch 1–2; batch 3–10 sebagai evaluasi held-out. Adaptasi drift memakai data batch saat ini tanpa label.")
    gate_map = {"Semua 16 sensor": "all16", "Sensor dengan R² ≥ 0,50": "r2_ge_0_50", "Sensor dengan R² ≥ 0,70": "r2_ge_0_70"}
    gate_label = st.selectbox("Kriteria sensor", list(gate_map.keys()))
    gate = gate_map[gate_label]
    gas_list = sorted(bonus.get("held_out_summary", {}).keys())
    gas = st.selectbox("Pilih gas", gas_list)
    summary = bonus.get("held_out_summary", {}).get(gas, {}).get(gate, {})
    models = ["physics_weighted", "physics_weighted_median", "data_only_ridge"]
    labels = {"physics_weighted": "Physics weighted", "physics_weighted_median": "Physics weighted median", "data_only_ridge": "Data-only Ridge"}
    comp = pd.DataFrame([{"Model": labels[m], "Weighted log-RMSE": summary.get(m, {}).get("weighted_log_rmse", np.nan), "Batch evaluasi": summary.get(m, {}).get("n_batches", 0)} for m in models])
    c1, c2, c3 = st.columns(3)
    with c1: metric("BATCH KALIBRASI", "1–2", "Label tersedia")
    with c2: metric("BATCH EVALUASI", "3–10", "Held-out")
    with c3: metric("MINIMUM SENSOR", str(bonus.get("minimum_sensors_required", 3)), "Untuk gate kualitas")
    left, right = st.columns([1, 1.25])
    with left:
        fig = px.bar(comp, x="Model", y="Weighted log-RMSE", color="Model", title=f"Perbandingan model · {gas}", template="plotly_white")
        fig.update_layout(height=380, showlegend=False, xaxis_title="Model", yaxis_title="Weighted log-RMSE")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.dataframe(comp.round(4), use_container_width=True, hide_index=True)
        st.caption("Weighted log-RMSE lebih rendah menunjukkan error relatif pada skala log yang lebih kecil.")

    if not bonus_predictions.empty:
        pred = bonus_predictions[(bonus_predictions["gas"].eq(gas)) & (bonus_predictions["gate"].eq(gate)) & (bonus_predictions["batch"].between(3,10))].copy()
        batch = st.selectbox("Batch evaluasi", sorted(pred["batch"].unique().tolist()) if not pred.empty else list(range(3,11)))
        pred = pred[pred["batch"].eq(batch)]
        if not pred.empty:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=pred.true_ppmv, y=pred.c_physics_weighted_ppmv, mode="markers", name="Physics weighted", marker=dict(size=6, opacity=.65)))
            fig.add_trace(go.Scatter(x=pred.true_ppmv, y=pred.c_data_only_ridge_ppmv, mode="markers", name="Data-only Ridge", marker=dict(size=6, opacity=.65)))
            upper = float(np.nanmax(np.r_[pred.true_ppmv.values, pred.c_physics_weighted_ppmv.values, pred.c_data_only_ridge_ppmv.values]))
            fig.add_trace(go.Scatter(x=[0,upper], y=[0,upper], mode="lines", name="Ideal y=x", line=dict(dash="dash", color="#64748b")))
            fig.update_layout(template="plotly_white", height=420, title=f"Prediksi vs konsentrasi aktual · {gas}, batch {batch}", xaxis_title="Aktual (ppmv)", yaxis_title="Prediksi (ppmv)")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Titik menunjukkan prediksi pada sampel held-out. Garis diagonal merupakan prediksi ideal.")
    st.warning("Hasil bonus bersifat spesifik gas dan batch. Decoder fisika tidak unggul pada semua gas; kasus ethanol harus tetap dibahas sebagai keterbatasan.")


# ---------- Footer ----------
st.markdown("---")
st.caption("EAS Sistem Pengolahan Sinyal · PINN untuk sinyal larik sensor gas · Dashboard membaca hasil eksperimen tersimpan dan tidak melatih ulang model saat dibuka. · EAS SPS PINN Dashboard v2.0")

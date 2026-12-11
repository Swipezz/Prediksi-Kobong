from datetime import date, timedelta
from pathlib import Path
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import seaborn as sns
import streamlit as st
import torch
import torch.nn as nn

from src.spatial_utils import (
    aggregate_peak_admin_by_date,
    aggregate_regional_risk,
    assign_regions_to_predictions,
    build_grid_choropleth_geojson,
    load_administrative_boundaries,
    render_choropleth_map,
)


# ============================================================
# KONFIGURASI HALAMAN
# ============================================================

st.set_page_config(
    page_title="Prediksi & Peta Risiko Kebakaran Lahan",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
SPATIAL_DIR = BASE_DIR / "data" / "spatial"
MODELS_DIR = BASE_DIR / "models"

DATA_PATH = DATA_DIR / "dataset_gabungan.csv"
SCALER_PATH = DATA_DIR / "scaler.pkl"
MEDIANS_PATH = DATA_DIR / "imputer_medians.pkl"
FEATURES_PATH = DATA_DIR / "feature_columns.pkl"
MLP_MODEL_PATH = MODELS_DIR / "dl_mlp_5fold.pt"

# Aset yang diunduh otomatis dari Google Drive menggunakan .streamlit/secrets.toml [gdrive]
GDRIVE_ASSETS = {
    # data/processed/
    "dataset_id": (DATA_PATH, True),
    "feature_columns_id": (FEATURES_PATH, True),
    "imputer_medians_id": (MEDIANS_PATH, True),
    "scaler_id": (SCALER_PATH, True),
    "x_train_ready_id": (DATA_DIR / "X_train_ready.csv", False),
    "y_train_ready_id": (DATA_DIR / "y_train_ready.csv", False),
    "x_val_ready_id": (DATA_DIR / "X_val_ready.csv", False),
    "y_val_ready_id": (DATA_DIR / "y_val_ready.csv", False),
    "x_test_ready_id": (DATA_DIR / "X_test_ready.csv", False),
    "y_test_ready_id": (DATA_DIR / "y_test_ready.csv", False),
    "split_metadata_id": (DATA_DIR / "split_metadata.pkl", False),

    # models/
    "dl_mlp_id": (MLP_MODEL_PATH, True),
    "advanced_mlp_id": (MODELS_DIR / "advanced_mlp_5fold.pt", False),
    "advanced_svm_id": (MODELS_DIR / "advanced_svm_rbf_5fold_rapids.pkl", False),
    "tuned_decision_tree_id": (MODELS_DIR / "tuned_decision_tree_rapids.pkl", False),
    "baseline_decision_tree_id": (MODELS_DIR / "baseline_decision_tree_rapids.pkl", False),
    "tuned_svm_id": (MODELS_DIR / "tuned_svm_rbf_5fold_rapids.pkl", False),
}

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

NAMA_BULAN = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember",
}

NAMA_BULAN_SINGKAT = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr",
    5: "Mei", 6: "Jun", 7: "Jul", 8: "Agu",
    9: "Sep", 10: "Okt", 11: "Nov", 12: "Des",
}

HEATMAP_COLOR_RANGE = [
    [34, 197, 94, 40],
    [163, 230, 53, 120],
    [250, 204, 21, 170],
    [249, 115, 22, 210],
    [239, 68, 68, 240],
    [185, 28, 28, 255],
]


def get_gdrive_file_id(secret_key: str) -> str:
    """Ambil File ID dari env var atau .streamlit/secrets.toml ([gdrive] atau root)."""
    env_key = secret_key.upper()
    if os.environ.get(env_key):
        return str(os.environ[env_key]).strip()
    try:
        if "gdrive" in st.secrets and secret_key in st.secrets["gdrive"]:
            return str(st.secrets["gdrive"][secret_key]).strip()
        if secret_key in st.secrets:
            return str(st.secrets[secret_key]).strip()
    except Exception:
        pass
    return ""


def ensure_gdrive_file(file_id: str, output_path: Path, label: str) -> bool:
    """Unduh satu file Google Drive jika file lokal belum tersedia."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.is_file() and output_path.stat().st_size > 0:
        return True

    if not file_id:
        return False

    try:
        import gdown

        with st.spinner(f"Mengunduh {label} dari Google Drive..."):
            result = gdown.download(
                id=file_id,
                output=str(output_path),
                quiet=False,
            )

        if result and output_path.is_file() and output_path.stat().st_size > 0:
            return True

        if output_path.exists() and output_path.stat().st_size == 0:
            output_path.unlink(missing_ok=True)
        st.error(
            f"Gagal mengunduh **{label}**. Periksa File ID di `.streamlit/secrets.toml` "
            "dan pastikan akses Google Drive diatur ke *Anyone with the link – Viewer*."
        )
        return False
    except Exception as exc:
        if output_path.exists() and output_path.stat().st_size == 0:
            output_path.unlink(missing_ok=True)
        st.error(f"Gagal mengunduh **{label}**: {exc}")
        return False


def download_drive_assets() -> bool:
    """Unduh aset model & data dari Google Drive ke folder lokal bila belum ada."""
    required_ok = True
    for secret_key, (output_path, required) in GDRIVE_ASSETS.items():
        file_id = get_gdrive_file_id(secret_key)
        if not file_id and not required:
            continue
        downloaded = ensure_gdrive_file(file_id, output_path, output_path.name)
        if required and not downloaded:
            required_ok = False
    return required_ok


# ============================================================
# MODEL DEEP LEARNING (5-FOLD TABULAR MLP)
# ============================================================


class TabularMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Memuat model AI (5-Fold Deep Learning)...")
def load_ai_artifacts():
    if not (MLP_MODEL_PATH.exists() and SCALER_PATH.exists() and FEATURES_PATH.exists()):
        return None

    feature_cols = joblib.load(FEATURES_PATH)
    scaler = joblib.load(SCALER_PATH)
    medians = joblib.load(MEDIANS_PATH) if MEDIANS_PATH.exists() else None
    ckpt = torch.load(MLP_MODEL_PATH, map_location="cpu", weights_only=False)

    fold_models = []
    for state_dict in ckpt["fold_states"]:
        model = TabularMLP(ckpt["input_dim"])
        model.load_state_dict(state_dict)
        model.eval()
        fold_models.append(model)

    return {
        "feature_cols": feature_cols,
        "scaler": scaler,
        "medians": medians,
        "models": fold_models,
        "threshold": float(ckpt.get("threshold", 0.76)),
        "fold_logs": ckpt.get("fold_logs", []),
    }


def predict_hotspot_proba(df_input: pd.DataFrame, artifacts: dict) -> np.ndarray:
    """Menghitung probabilitas hotspot (0..1) menggunakan ensemble 5-Fold MLP."""
    cols = artifacts["feature_cols"]
    X_df = df_input[cols].copy()

    if artifacts["medians"] is not None:
        X_df = X_df.fillna(artifacts["medians"])
    X_df = X_df.fillna(0.0)

    X_scaled = artifacts["scaler"].transform(X_df).astype(np.float32)
    xt = torch.from_numpy(X_scaled)

    fold_preds = []
    with torch.no_grad():
        for model in artifacts["models"]:
            logits = model(xt).squeeze(1)
            fold_preds.append(torch.sigmoid(logits).numpy())

    return np.mean(fold_preds, axis=0)


# ============================================================
# HELPER STATUS RISIKO & PETA RIWAYAT
# ============================================================


def label_risiko_proba(prob: float, threshold: float = 0.76) -> tuple[str, list[int]]:
    if prob >= threshold:
        return "🔴 Bahaya (Potensi Hotspot)", [239, 68, 68, 235]
    elif prob >= 0.50:
        return "🟠 Siaga", [249, 115, 22, 220]
    elif prob >= 0.25:
        return "🟡 Waspada", [250, 204, 21, 200]
    return "🟢 Aman", [34, 197, 94, 170]


def label_risiko_historis(jumlah_hotspot: int) -> tuple[str, list[int]]:
    if jumlah_hotspot == 0:
        return "🟢 Aman (0 Hotspot)", [34, 197, 94, 175]
    elif jumlah_hotspot <= 5:
        return "🟡 Waspada (1–5 Hotspot)", [250, 204, 21, 200]
    elif jumlah_hotspot <= 15:
        return "🟠 Siaga (6–15 Hotspot)", [249, 115, 22, 220]
    return "🔴 Bahaya (>15 Hotspot)", [239, 68, 68, 240]


def render_peta_risiko(
    df_map: pd.DataFrame,
    weight_col: str,
    mode_tampilan: str,
    tooltip_html: str,
    radius_col: str = "radius",
    color_col: str = "warna",
):
    center_lat = float(df_map["latitude"].mean())
    center_lon = float(df_map["longitude"].mean())
    layers = []

    if mode_tampilan in ("Heatmap + Titik Penanda", "Heatmap Saja (Zona Rawan)"):
        layers.append(
            pdk.Layer(
                "HeatmapLayer",
                data=df_map,
                get_position=["longitude", "latitude"],
                get_weight=weight_col,
                aggregation="SUM",
                radius_pixels=68,
                intensity=1.4,
                threshold=0.05,
                color_range=HEATMAP_COLOR_RANGE,
            )
        )

    if mode_tampilan in ("Heatmap + Titik Penanda", "Titik Penanda Saja"):
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=df_map,
                get_position=["longitude", "latitude"],
                get_color=color_col,
                get_radius=radius_col,
                pickable=True,
                auto_highlight=True,
                stroked=True,
                get_line_color=[255, 255, 255, 200],
                line_width_min_pixels=1,
            )
        )

    deck = pdk.Deck(
        layers=layers,
        initial_view_state=pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=5.1,
            pitch=0,
        ),
        tooltip={
            "html": tooltip_html,
            "style": {
                "backgroundColor": "#0f172a",
                "color": "white",
                "fontSize": "13px",
                "padding": "10px",
                "borderRadius": "8px",
            },
        },
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    )
    st.pydeck_chart(deck, width="stretch")


# ============================================================
# LOAD DATA HISTORIS & PRAKIRAAN OPEN-METEO
# ============================================================


@st.cache_data(show_spinner="Memuat data historis cuaca & hotspot...")
def load_historical_data():
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df["tahun"] = df["date"].dt.year
    df["bulan"] = df["date"].dt.month
    return df


@st.cache_data(ttl=3600, show_spinner="Mengambil prakiraan cuaca dari Open-Meteo...")
def fetch_openmeteo_forecast(coords_tuple: tuple[tuple[float, float], ...], forecast_days: int) -> pd.DataFrame:
    url = "https://api.open-meteo.com/v1/forecast"
    all_rows = []
    chunk_size = 18

    for i in range(0, len(coords_tuple), chunk_size):
        chunk = coords_tuple[i : i + chunk_size]
        lats = ",".join(str(c[0]) for c in chunk)
        lons = ",".join(str(c[1]) for c in chunk)

        params = {
            "latitude": lats,
            "longitude": lons,
            "forecast_days": forecast_days,
            "timezone": "Asia/Jakarta",
            "daily": ",".join([
                "precipitation_sum",
                "temperature_2m_max",
                "et0_fao_evapotranspiration",
                "relative_humidity_2m_min",
                "wind_speed_10m_max",
                "vapour_pressure_deficit_max",
            ]),
            "hourly": ",".join([
                "soil_moisture_0_to_1cm",
                "soil_moisture_1_to_3cm",
                "soil_moisture_3_to_9cm",
                "soil_moisture_9_to_27cm",
            ]),
        }

        resp = requests.get(url, params=params, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        if isinstance(payload, dict):
            payload = [payload]

        for (req_lat, req_lon), item in zip(chunk, payload):
            daily = item.get("daily", {})
            dates = daily.get("time", [])
            hourly = item.get("hourly", {})

            sm_0_7_daily = [np.nan] * len(dates)
            sm_7_28_daily = [np.nan] * len(dates)
            if hourly.get("time"):
                hdf = pd.DataFrame({
                    "date": pd.to_datetime(hourly["time"]).strftime("%Y-%m-%d"),
                    "sm0": hourly.get("soil_moisture_0_to_1cm"),
                    "sm1": hourly.get("soil_moisture_1_to_3cm"),
                    "sm3": hourly.get("soil_moisture_3_to_9cm"),
                    "sm9": hourly.get("soil_moisture_9_to_27cm"),
                })
                hdf["sm_0_7"] = hdf[["sm0", "sm1", "sm3"]].mean(axis=1)
                h_agg = hdf.groupby("date", as_index=False).agg(
                    sm_0_7=("sm_0_7", "mean"),
                    sm_9_27=("sm9", "mean"),
                ).set_index("date")
                sm_0_7_daily = [
                    float(h_agg.loc[d, "sm_0_7"]) if d in h_agg.index else np.nan
                    for d in dates
                ]
                sm_7_28_daily = [
                    float(h_agg.loc[d, "sm_9_27"]) if d in h_agg.index else np.nan
                    for d in dates
                ]

            for d_idx, d_str in enumerate(dates):
                all_rows.append({
                    "latitude": req_lat,
                    "longitude": req_lon,
                    "date": d_str,
                    "precipitation_sum": daily["precipitation_sum"][d_idx],
                    "temperature_2m_max": daily["temperature_2m_max"][d_idx],
                    "et0_fao_evapotranspiration": daily["et0_fao_evapotranspiration"][d_idx],
                    "relative_humidity_2m_min": daily["relative_humidity_2m_min"][d_idx],
                    "wind_speed_10m_max": daily["wind_speed_10m_max"][d_idx],
                    "vapour_pressure_deficit_max": daily["vapour_pressure_deficit_max"][d_idx],
                    "soil_moisture_0_to_7cm_mean": sm_0_7_daily[d_idx],
                    "soil_moisture_7_to_28cm_mean": sm_7_28_daily[d_idx],
                })

    return pd.DataFrame(all_rows)


def build_seasonal_projection(
    df_hist: pd.DataFrame,
    target_month: int,
    delta_temp: float = 0.0,
    rain_factor: float = 1.0,
    delta_rh: float = 0.0,
    delta_wind: float = 0.0,
    soil_factor: float = 1.0,
) -> pd.DataFrame:
    """Fallback proyeksi cuaca per koordinat berdasarkan rata-rata historis bulan berjalan."""
    sub = df_hist[df_hist["bulan"] == target_month]
    agg = sub.groupby(["latitude", "longitude"], as_index=False)[[
        "precipitation_sum",
        "temperature_2m_max",
        "et0_fao_evapotranspiration",
        "relative_humidity_2m_min",
        "wind_speed_10m_max",
        "vapour_pressure_deficit_max",
        "soil_moisture_0_to_7cm_mean",
        "soil_moisture_7_to_28cm_mean",
    ]].mean()
    agg["temperature_2m_max"] = (agg["temperature_2m_max"] + delta_temp).clip(18.0, 45.0)
    agg["precipitation_sum"] = (agg["precipitation_sum"] * rain_factor).clip(lower=0.0)
    agg["relative_humidity_2m_min"] = (agg["relative_humidity_2m_min"] + delta_rh).clip(15.0, 100.0)
    agg["wind_speed_10m_max"] = (agg["wind_speed_10m_max"] + delta_wind).clip(lower=0.5)
    agg["soil_moisture_0_to_7cm_mean"] = (agg["soil_moisture_0_to_7cm_mean"] * soil_factor).clip(0.0, 0.8)
    agg["soil_moisture_7_to_28cm_mean"] = (agg["soil_moisture_7_to_28cm_mean"] * soil_factor).clip(0.0, 0.8)
    return agg


# ============================================================
# HEADER & INISIALISASI (GOOGLE DRIVE + LOCAL)
# ============================================================

st.title("🔥 Peta & Prediksi Risiko Kebakaran Lahan (Prediksi-Kobong)")
st.markdown(
    "Pantau **prediksi titik panas masa depan** menggunakan model **AI 5-Fold Deep Learning**, "
    "dilengkapi **peta Choropleth wilayah**, peta riwayat hotspot, pola musim, dan simulasi cuaca."
)

if not download_drive_assets():
    st.error(
        "Aset utama belum lengkap. Pastikan `.streamlit/secrets.toml` bagian `[gdrive]` "
        "berisi `dataset_id`, `feature_columns_id`, `imputer_medians_id`, `scaler_id`, dan `dl_mlp_id`."
    )
    st.stop()

if not DATA_PATH.exists():
    st.error(f"Dataset tidak ditemukan di `{DATA_PATH}`.")
    st.stop()

df_hist = load_historical_data()
artifacts = load_ai_artifacts()
if artifacts is None:
    st.error("Gagal memuat model `models/dl_mlp_5fold.pt` atau artefak preprocessing.")
    st.stop()

coords_list = tuple(
    sorted(
        {(float(r.latitude), float(r.longitude)) for r in df_hist[["latitude", "longitude"]].drop_duplicates().itertuples()}
    )
)

soil_hist_map = df_hist.groupby(["latitude", "longitude"], as_index=False)[[
    "soil_moisture_0_to_7cm_mean",
    "soil_moisture_7_to_28cm_mean",
]].mean()
land_coords = {
    (round(float(r.latitude), 4), round(float(r.longitude), 4))
    for r in soil_hist_map[soil_hist_map["soil_moisture_0_to_7cm_mean"] > 0].itertuples()
}
land_coords_tuple = tuple(sorted(land_coords))

admin_gdf, admin_msg = load_administrative_boundaries(SPATIAL_DIR)


# ============================================================
# SIDEBAR INFORMASI & PENGATURAN
# ============================================================

st.sidebar.title("🔥 Prediksi-Kobong")
st.sidebar.caption("Sistem Pemantauan & Prediksi Risiko Titik Panas Sumatra & Kalimantan")

st.sidebar.success(
    f"✅ **Model AI Aktif:** 5-Fold Tabular MLP\n\n"
    f"**Ambang Bahaya:** {artifacts['threshold']*100:.0f}%\n\n"
    f"**Cakupan:** {len(land_coords)} Titik Daratan (Sub-Grid 0.33°×0.33°)"
)

st.sidebar.divider()
st.sidebar.subheader("🚦 Legenda Risiko Wilayah")
st.sidebar.markdown(
    "- 🟢 **Rendah:** 0 – 24.9%\n"
    "- 🟡 **Waspada:** 25 – 49.9%\n"
    "- 🟠 **Siaga:** 50 – 75.9%\n"
    f"- 🔴 **Bahaya:** ≥ {artifacts['threshold']*100:.0f}%\n"
    "- ⚪ **Tidak Ada Data / Laut**"
)

st.sidebar.divider()
st.sidebar.subheader("🗺️ Pengaturan Peta Riwayat (Tab 2)")
mode_peta = st.sidebar.radio(
    "Mode Tampilan Peta Riwayat",
    options=[
        "Heatmap + Titik Penanda",
        "Heatmap Saja (Zona Rawan)",
        "Titik Penanda Saja",
    ],
    index=0,
    help="Berlaku untuk Tab 2 (Peta Riwayat 2019–2026). Tab 1 menggunakan Peta Choropleth wilayah.",
)

st.sidebar.divider()
st.sidebar.info(
    "**Panduan Singkat:**\n"
    "1. **Tab 1:** Prediksi risiko 1–7 hari ke depan dari Open-Meteo + AI.\n"
    "2. **Tab 2:** Riwayat hotspot 2019–2026.\n"
    "3. **Tab 3 & 4:** Pola musim & simulasi cuaca."
)


# ============================================================
# TAB UTAMA
# ============================================================

tab_prediksi, tab_historis, tab_pola, tab_simulasi = st.tabs([
    "🔮 Prediksi Masa Depan (AI)",
    "🗺️ Peta Riwayat (2019–2026)",
    "📊 Pola Musim & Cuaca",
    "🧪 Cek Cuaca Sendiri",
])


# ============================================================
# TAB 1: PREDIKSI MASA DEPAN (AI 5-FOLD DEEP LEARNING)
# ============================================================
with tab_prediksi:
    st.subheader("Prakiraan Risiko Titik Panas di Masa Depan")
    st.caption(
        "Model AI membaca prakiraan cuaca (suhu, kelembapan, curah hujan, angin, penguapan, dan kelembapan tanah) "
        "pada **36 titik daratan Sumatra & Kalimantan** dan memetakan hasilnya ke dalam **Sub-Grid Choropleth 6×6 (0.33°×0.33°)**."
    )

    horizon_hari = st.selectbox(
        "Pilih Rentang Prakiraan",
        options=[1, 2, 3, 4, 5, 6, 7],
        index=6,
        format_func=lambda x: f"{x} Hari Ke Depan",
    )

    try:
        df_fc = fetch_openmeteo_forecast(land_coords_tuple, forecast_days=horizon_hari)
        df_fc = df_fc.merge(soil_hist_map, on=["latitude", "longitude"], how="left", suffixes=("", "_hist"))
        df_fc["soil_moisture_0_to_7cm_mean"] = df_fc["soil_moisture_0_to_7cm_mean"].fillna(
            df_fc["soil_moisture_0_to_7cm_mean_hist"]
        )
        df_fc["soil_moisture_7_to_28cm_mean"] = df_fc["soil_moisture_7_to_28cm_mean"].fillna(
            df_fc["soil_moisture_7_to_28cm_mean_hist"]
        )
        df_fc["peluang_hotspot"] = predict_hotspot_proba(df_fc, artifacts)
        df_fc["peluang_persen"] = (df_fc["peluang_hotspot"] * 100).round(1)

        daftar_tgl = sorted(df_fc["date"].unique().tolist())
        df_view = (
            df_fc.sort_values("peluang_hotspot", ascending=False)
            .groupby(["latitude", "longitude"], as_index=False)
            .first()
        )
        if horizon_hari == 1 or len(daftar_tgl) == 1:
            judul_periode = f"Prakiraan 1 Hari Ke Depan ({daftar_tgl[0]})"
        else:
            judul_periode = f"Prakiraan {horizon_hari} Hari Ke Depan ({daftar_tgl[0]} s.d. {daftar_tgl[-1]})"
        sumber_cuaca = "Open-Meteo Real-Time"
    except Exception as err:
        st.warning(
            f"⚠️ Tidak dapat mengambil data live Open-Meteo ({err}). "
            "Menampilkan **proyeksi berbasis pola cuaca historis bulan berjalan** agar peta tetap tampil."
        )
        target_bulan = date.today().month
        base_proj = build_seasonal_projection(df_hist, target_bulan, 0.0, 1.0, 0.0, 0.0, 1.0)
        base_proj["peluang_hotspot"] = predict_hotspot_proba(base_proj, artifacts)
        base_proj["peluang_persen"] = (base_proj["peluang_hotspot"] * 100).round(1)

        daftar_tgl = [(date.today() + timedelta(days=d)).strftime("%Y-%m-%d") for d in range(horizon_hari)]
        df_fc = pd.concat([base_proj.assign(date=t) for t in daftar_tgl], ignore_index=True)
        df_view = base_proj.copy()
        df_view["date"] = daftar_tgl[0] if len(daftar_tgl) == 1 else f"{daftar_tgl[0]} s.d. {daftar_tgl[-1]}"
        judul_periode = f"Proyeksi Fallback {horizon_hari} Hari ({NAMA_BULAN[target_bulan]})"
        sumber_cuaca = "Fallback Historis Bulan Berjalan"

    th = artifacts["threshold"]
    tooltip_choropleth = (
        "<b>Wilayah:</b> {nama_wilayah}<br/>"
        "<b>Pulau / Provinsi:</b> {nama_provinsi}<br/>"
        "<b>Kategori Risiko:</b> {kategori_risiko}<br/>"
        "<b>Risiko Rata-rata:</b> {risiko_rata_persen}%<br/>"
        "<b>Risiko Tertinggi:</b> {risiko_maks_persen}%<br/>"
        "<b>Jumlah Titik Pantau:</b> {jumlah_titik} | <b>Titik Bahaya:</b> {jumlah_bahaya}<br/>"
        "<b>Tanggal Prediksi:</b> {tanggal_prediksi}<br/>"
        "<b>Catatan:</b> {catatan_representasi}"
    )

    if admin_gdf is not None:
        jenis_choropleth = st.radio(
            "Jenis Choropleth Wilayah:",
            options=["Choropleth Administratif (Kabupaten/Kota)", "Sub-Grid Choropleth 6×6 (0.33°×0.33°)"],
            horizontal=True,
        )
    else:
        jenis_choropleth = "Sub-Grid Choropleth 6×6 (0.33°×0.33°)"
        st.info(
            f"ℹ️ **Menggunakan Sub-Grid Choropleth 6×6 (0.33°×0.33°, ~37×37 km)** karena {admin_msg} "
            f"Sumber cuaca aktif: **{sumber_cuaca}**."
        )

    if jenis_choropleth.startswith("Choropleth Administratif") and admin_gdf is not None:
        merged_gdf, table_wilayah = aggregate_peak_admin_by_date(df_fc, admin_gdf, th)
        geojson_data = merged_gdf.__geo_interface__
    else:
        geojson_data, table_wilayah = build_grid_choropleth_geojson(
            df_view,
            threshold=th,
            land_coords=land_coords,
            step_deg=2.0,
            subdivide=6,
            predict_fn=lambda sub_df: predict_hotspot_proba(sub_df, artifacts),
            include_ocean=False,
        )

    if table_wilayah.empty:
        st.warning("Tidak ada wilayah dengan data prediksi yang valid.")
    else:
        n_bahaya = int((table_wilayah["kategori_risiko"] == "Bahaya").sum())
        n_siaga = int((table_wilayah["kategori_risiko"] == "Siaga").sum())
        rata_wilayah = float(table_wilayah["risiko_rata_persen"].mean())
        top_row = table_wilayah.iloc[0]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("🔴 Wilayah Status Bahaya", f"{n_bahaya} Wilayah")
        k2.metric("🟠 Wilayah Status Siaga", f"{n_siaga} Wilayah")
        k3.metric("📊 Risiko Rata-rata Wilayah", f"{rata_wilayah:.1f}%")
        k4.metric(
            "🔥 Wilayah Risiko Tertinggi",
            f"{top_row['nama_wilayah']}",
            delta=f"{top_row['risiko_rata_persen']:.1f}% ({top_row['kategori_risiko']})",
            delta_color="inverse",
        )

        st.markdown(f"#### Peta Choropleth Risiko Kebakaran — *{judul_periode}*")
        leg1, leg2, leg3, leg4, leg5 = st.columns(5)
        leg1.markdown("🟢 **Rendah:** 0–24.9%")
        leg2.markdown("🟡 **Waspada:** 25–49.9%")
        leg3.markdown("🟠 **Siaga:** 50–75.9%")
        leg4.markdown(f"🔴 **Bahaya:** ≥ {th*100:.0f}%")
        leg5.markdown("⚪ **Tidak Ada Data / Laut**")

        render_choropleth_map(
            geojson_data=geojson_data,
            tooltip_html=tooltip_choropleth,
            center_lat=0.0,
            center_lon=107.5,
            zoom=4.9,
        )

    st.markdown("#### 📈 Perkembangan Risiko Harian (36 Titik Daratan)")
    df_land_fc = df_fc[
        df_fc.apply(lambda r: (round(float(r["latitude"]), 4), round(float(r["longitude"]), 4)) in land_coords, axis=1)
    ]
    tren_harian = df_land_fc.groupby("date", as_index=False).agg(
        peluang_maks=("peluang_persen", "max"),
        titik_berisiko=("peluang_hotspot", lambda s: int((s >= 0.25).sum())),
    )
    c_tr1, c_tr2 = st.columns(2)
    with c_tr1:
        st.caption("Peluang Hotspot Tertinggi Harian (%)")
        st.line_chart(tren_harian.set_index("date")["peluang_maks"], color="#ef4444")
    with c_tr2:
        st.caption("Jumlah Titik Waspada/Siaga/Bahaya per Hari")
        st.bar_chart(tren_harian.set_index("date")["titik_berisiko"], color="#f97316")

    if not table_wilayah.empty:
        st.markdown("#### 📋 Detail Risiko per Wilayah (Hasil Prediksi Aktual)")
        tampil_wilayah = table_wilayah.rename(columns={
            "nama_wilayah": "Kabupaten/Kota / Grid",
            "nama_provinsi": "Provinsi / Pulau",
            "risiko_rata_persen": "Risiko Rata-rata (%)",
            "risiko_maks_persen": "Risiko Tertinggi (%)",
            "jumlah_titik": "Titik Pantau",
            "jumlah_bahaya": "Titik Bahaya",
            "kategori_risiko": "Kategori",
            "tanggal_prediksi": "Tanggal Prediksi",
            "catatan_representasi": "Keterangan Representasi",
        })
        st.dataframe(tampil_wilayah, width="stretch", hide_index=True)


# ============================================================
# TAB 2: PETA RIWAYAT HISTORIS (HEATMAP + PENANDA)
# ============================================================
with tab_historis:
    st.subheader("Peta Riwayat Persebaran Titik Panas (Data Historis)")

    f1, f2, f3 = st.columns(3)
    daftar_tahun = sorted(df_hist["tahun"].unique().tolist())
    with f1:
        tahun_pilih = st.multiselect("Pilih Tahun", options=daftar_tahun, default=daftar_tahun)
    with f2:
        bulan_opsi = ["Semua Bulan"] + [NAMA_BULAN[m] for m in range(1, 13)]
        bulan_pilih = st.selectbox("Pilih Bulan", options=bulan_opsi)
    with f3:
        status_filter = st.selectbox(
            "Filter Lokasi",
            ["Semua Lokasi", "Hanya Lokasi Pernah Hotspot", "Hanya Lokasi Aman"],
        )

    if not tahun_pilih:
        st.warning("Pilih minimal satu tahun.")
    else:
        df_filt = df_hist[df_hist["tahun"].isin(tahun_pilih)].copy()
        if bulan_pilih != "Semua Bulan":
            b_num = [k for k, v in NAMA_BULAN.items() if v == bulan_pilih][0]
            df_filt = df_filt[df_filt["bulan"] == b_num]

        lokasi_hist = df_filt.groupby(["latitude", "longitude"], as_index=False).agg(
            total_hotspot=("is_hotspot", "sum"),
            total_hari=("is_hotspot", "count"),
            suhu_rata=("temperature_2m_max", "mean"),
            kelembapan_rata=("relative_humidity_2m_min", "mean"),
            hujan_rata=("precipitation_sum", "mean"),
        )

        st_l, w_l, r_l = [], [], []
        for cnt in lokasi_hist["total_hotspot"]:
            lbl, rgba = label_risiko_historis(int(cnt))
            st_l.append(lbl)
            w_l.append(rgba)
            r_l.append(7500 + min(int(cnt), 40) * 650)

        lokasi_hist["status_risiko"] = st_l
        lokasi_hist["warna"] = w_l
        lokasi_hist["radius"] = r_l
        lokasi_hist["bobot_heatmap"] = lokasi_hist["total_hotspot"].astype(float).clip(lower=0.01)
        for c in ["suhu_rata", "kelembapan_rata", "hujan_rata"]:
            lokasi_hist[c] = lokasi_hist[c].round(2)

        if status_filter == "Hanya Lokasi Pernah Hotspot":
            lokasi_hist = lokasi_hist[lokasi_hist["total_hotspot"] > 0]
        elif status_filter == "Hanya Lokasi Aman":
            lokasi_hist = lokasi_hist[lokasi_hist["total_hotspot"] == 0]

        h1, h2, h3, h4 = st.columns(4)
        h1.metric("📍 Titik Pantau", f"{len(lokasi_hist)} Lokasi")
        h2.metric("🔥 Total Hotspot", f"{int(lokasi_hist['total_hotspot'].sum()):,} Kejadian")
        h3.metric("🌡️ Suhu Maks Rata-rata", f"{df_filt['temperature_2m_max'].mean():.1f} °C")
        h4.metric("💧 Kelembapan Min Rata-rata", f"{df_filt['relative_humidity_2m_min'].mean():.1f} %")

        if not lokasi_hist.empty:
            tooltip_hist = (
                "<b>Status Historis:</b> {status_risiko}<br/>"
                "<b>Koordinat:</b> {latitude}, {longitude}<br/>"
                "<b>Total Kejadian Hotspot:</b> {total_hotspot} kali<br/>"
                "<b>Suhu Maks Rata-rata:</b> {suhu_rata} °C<br/>"
                "<b>Kelembapan Min Rata-rata:</b> {kelembapan_rata} %<br/>"
                "<b>Curah Hujan Rata-rata:</b> {hujan_rata} mm/hari"
            )
            render_peta_risiko(
                lokasi_hist,
                weight_col="bobot_heatmap",
                mode_tampilan=mode_peta,
                tooltip_html=tooltip_hist,
            )


# ============================================================
# TAB 3: POLA MUSIM & KONDISI CUACA (HEATMAP KALENDER)
# ============================================================
with tab_pola:
    st.subheader("Kapan Kebakaran Lahan Paling Sering Terjadi?")
    st.caption(
        "Heatmap kalender di bawah memudahkan Anda melihat **bulan dan tahun** yang paling sering "
        "memunculkan titik panas. Kotak berwarna **semakin merah = semakin banyak kejadian hotspot**."
    )

    pivot_hm = df_hist.pivot_table(
        index="tahun",
        columns="bulan",
        values="is_hotspot",
        aggfunc="sum",
        fill_value=0,
    )
    pivot_hm.columns = [NAMA_BULAN_SINGKAT[m] for m in pivot_hm.columns]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    sns.heatmap(
        pivot_hm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        linewidths=0.6,
        linecolor="#f1f5f9",
        cbar_kws={"label": "Jumlah Titik Panas"},
        ax=ax,
    )
    ax.set_title("Heatmap Kejadian Titik Panas per Bulan & Tahun", fontsize=13, pad=12)
    ax.set_xlabel("Bulan")
    ax.set_ylabel("Tahun")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.divider()
    st.subheader("Perbedaan Cuaca Saat Hari Aman vs Hari Terjadi Hotspot")
    normal_df = df_hist[df_hist["is_hotspot"] == 0]
    hot_df = df_hist[df_hist["is_hotspot"] == 1]

    comp_rows = [
        {
            "Faktor Cuaca": "🌡️ Suhu Maksimum (°C)",
            "Hari Normal": round(float(normal_df["temperature_2m_max"].mean()), 2),
            "Hari Hotspot": round(float(hot_df["temperature_2m_max"].mean()), 2),
            "Artinya untuk User Umum": "Udara lebih panas membuat semak dan gambut mudah tersulut.",
        },
        {
            "Faktor Cuaca": "💧 Kelembapan Min (%)",
            "Hari Normal": round(float(normal_df["relative_humidity_2m_min"].mean()), 2),
            "Hari Hotspot": round(float(hot_df["relative_humidity_2m_min"].mean()), 2),
            "Artinya untuk User Umum": "Udara lebih kering mempercepat penyalaan api.",
        },
        {
            "Faktor Cuaca": "🌧️ Curah Hujan (mm/hari)",
            "Hari Normal": round(float(normal_df["precipitation_sum"].mean()), 2),
            "Hari Hotspot": round(float(hot_df["precipitation_sum"].mean()), 2),
            "Artinya untuk User Umum": "Hujan sangat minim sebelum/saat titik panas muncul.",
        },
        {
            "Faktor Cuaca": "🌬️ Kecepatan Angin (km/j)",
            "Hari Normal": round(float(normal_df["wind_speed_10m_max"].mean()), 2),
            "Hari Hotspot": round(float(hot_df["wind_speed_10m_max"].mean()), 2),
            "Artinya untuk User Umum": "Angin membawa panas dan memperluas area terbakar.",
        },
        {
            "Faktor Cuaca": "🌱 Kelembapan Tanah (0–7 cm)",
            "Hari Normal": round(float(normal_df["soil_moisture_0_to_7cm_mean"].mean()), 3),
            "Hari Hotspot": round(float(hot_df["soil_moisture_0_to_7cm_mean"].mean()), 3),
            "Artinya untuk User Umum": "Nilai mendekati kering menandakan lahan rawan terbakar.",
        },
    ]
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)


# ============================================================
# TAB 4: SIMULASI PREDIKSI AI 1 TITIK LOKASI
# ============================================================
with tab_simulasi:
    st.subheader("Uji Prediksi AI untuk Kondisi Cuaca Tertentu")
    st.markdown(
        "Pilih lokasi pantau dan atur parameter cuaca untuk melihat langsung hasil prediksi "
        "**Model 5-Fold Deep Learning (`dl_mlp_5fold.pt`)**."
    )

    col_loc1, col_loc2 = st.columns(2)
    with col_loc1:
        pilih_coord = st.selectbox(
            "Pilih Koordinat Lokasi Pantau",
            options=coords_list,
            index=coords_list.index((-4.5, 105.0)) if (-4.5, 105.0) in coords_list else 0,
            format_func=lambda c: f"Lat {c[0]}, Lon {c[1]}",
        )
    with col_loc2:
        st.info(f"Koordinat terpilih: **Latitude {pilih_coord[0]}°**, **Longitude {pilih_coord[1]}°**")

    s1, s2, s3 = st.columns(3)
    with s1:
        in_suhu = st.slider("🌡️ Suhu Maksimum (°C)", 22.0, 42.0, 34.0, 0.5)
        in_hujan = st.slider("🌧️ Curah Hujan (mm)", 0.0, 50.0, 0.0, 0.5)
        in_et0 = st.slider("☀️ Penguapan / ET0 (mm)", 1.0, 9.0, 5.5, 0.1)
    with s2:
        in_rh = st.slider("💧 Kelembapan Minimum (%)", 15.0, 100.0, 48.0, 1.0)
        in_angin = st.slider("🌬️ Kecepatan Angin (km/j)", 2.0, 40.0, 18.0, 0.5)
    with s3:
        in_vpd = st.slider("🔥 VPD / Kekeringan Udara (kPa)", 0.1, 4.5, 2.1, 0.1)
        in_sm1 = st.slider("🌱 Kelembapan Tanah 0–7 cm", 0.0, 0.6, 0.18, 0.01)
        in_sm2 = st.slider("🌱 Kelembapan Tanah 7–28 cm", 0.0, 0.6, 0.20, 0.01)

    sample_df = pd.DataFrame([{
        "latitude": pilih_coord[0],
        "longitude": pilih_coord[1],
        "precipitation_sum": in_hujan,
        "temperature_2m_max": in_suhu,
        "et0_fao_evapotranspiration": in_et0,
        "relative_humidity_2m_min": in_rh,
        "wind_speed_10m_max": in_angin,
        "vapour_pressure_deficit_max": in_vpd,
        "soil_moisture_0_to_7cm_mean": in_sm1,
        "soil_moisture_7_to_28cm_mean": in_sm2,
    }])

    prob = float(predict_hotspot_proba(sample_df, artifacts)[0])
    lbl_status, _ = label_risiko_proba(prob, artifacts["threshold"])

    st.markdown(f"### Hasil Prediksi AI: **{lbl_status}** — Peluang Hotspot **{prob * 100:.1f}%**")
    st.progress(min(max(prob, 0.0), 1.0))
    st.caption(f"Ambang batas klasifikasi 'Bahaya' dari tuning 5-Fold CV model: {artifacts['threshold']*100:.0f}%")

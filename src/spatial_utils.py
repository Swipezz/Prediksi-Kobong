from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st


DEFAULT_REGIONAL_THRESHOLDS = {
    "waspada": 0.25,
    "siaga": 0.50,
    "bahaya": 0.76,
}


def load_administrative_boundaries(spatial_dir: Path):
    """Memuat batas wilayah administratif (GeoJSON/Shapefile) jika tersedia dan valid."""
    candidates = [
        spatial_dir / "kabupaten.geojson",
        spatial_dir / "provinsi.geojson",
        spatial_dir / "kecamatan.geojson",
        spatial_dir / "kabupaten.shp",
    ]
    found_path = next((p for p in candidates if p.exists()), None)
    if found_path is None:
        return None, (
            "File batas administratif resmi belum tersedia di `data/spatial/` "
            "(mis. `data/spatial/kabupaten.geojson`)."
        )

    try:
        import geopandas as gpd
    except ImportError:
        return None, (
            "Library `geopandas` belum terpasang di environment Python. "
            "Jalankan `pip install geopandas shapely` untuk mengaktifkan Choropleth Administratif."
        )

    try:
        gdf = gpd.read_file(found_path)
        if gdf.empty:
            return None, f"File spasial `{found_path.name}` kosong."

        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        else:
            gdf = gdf.to_crs("EPSG:4326")

        invalid_mask = ~gdf.geometry.is_valid
        if invalid_mask.any():
            gdf.loc[invalid_mask, "geometry"] = gdf.loc[invalid_mask, "geometry"].buffer(0)
        gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()

        # Normalisasi nama kolom umum dari BIG / GADM / BPS
        col_map = {c.lower(): c for c in gdf.columns}
        code_col = next(
            (col_map[k] for k in ["kode_kab", "kode_kk", "wadmkd", "kdppum", "cc_2", "gid_2", "id"] if k in col_map),
            None,
        )
        name_col = next(
            (col_map[k] for k in ["wadmkk", "nama_kab", "kab_kota", "name_2", "namobj", "name_1", "wadmpr"] if k in col_map),
            None,
        )
        prov_col = next(
            (col_map[k] for k in ["wadmpr", "provinsi", "nama_prov", "name_1", "propinsi"] if k in col_map),
            None,
        )

        gdf["kode_wilayah"] = (
            gdf[code_col].astype(str) if code_col else gdf.index.astype(str)
        )
        gdf["nama_wilayah"] = (
            gdf[name_col].astype(str) if name_col else gdf["kode_wilayah"]
        )
        gdf["nama_provinsi"] = (
            gdf[prov_col].astype(str) if prov_col else "-"
        )
        return gdf, f"Memuat {len(gdf)} poligon dari `{found_path.name}`."
    except Exception as exc:
        return None, f"Gagal membaca `{found_path.name}`: {exc}"


def assign_risk_color(
    prob: float | None,
    jumlah_titik: int,
    danger_threshold: float = 0.76,
    regional_thresholds: dict[str, float] | None = None,
) -> tuple[str, list[int]]:
    """Menentukan kategori dan warna RGBA (Hijau/Kuning/Oranye/Merah/Abu-abu)."""
    if prob is None or np.isnan(prob) or jumlah_titik <= 0:
        return "Tidak Ada Data", [148, 163, 184, 130]

    th = regional_thresholds or DEFAULT_REGIONAL_THRESHOLDS
    waspada_th = float(th.get("waspada", 0.25))
    siaga_th = float(th.get("siaga", 0.50))
    bahaya_th = float(danger_threshold)

    if prob >= bahaya_th:
        return "Bahaya", [239, 68, 68, 215]
    if prob >= siaga_th:
        return "Siaga", [249, 115, 22, 200]
    if prob >= waspada_th:
        return "Waspada", [250, 204, 21, 185]
    return "Rendah", [34, 197, 94, 165]


def assign_regions_to_predictions(df_pred: pd.DataFrame, admin_gdf):
    """Menghubungkan titik prediksi (lat, lon) ke poligon administratif via spatial join."""
    import geopandas as gpd

    if df_pred.empty:
        return None, df_pred

    points = gpd.GeoDataFrame(
        df_pred.copy(),
        geometry=gpd.points_from_xy(df_pred["longitude"], df_pred["latitude"]),
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(points, admin_gdf[["kode_wilayah", "nama_wilayah", "nama_provinsi", "geometry"]], how="left", predicate="within")
    unmapped = joined[joined["kode_wilayah"].isna()].copy()
    return joined, unmapped


def aggregate_regional_risk(
    joined_gdf,
    admin_gdf,
    threshold: float,
    date_label: str = "-",
    regional_thresholds: dict[str, float] | None = None,
) -> tuple[Any, pd.DataFrame]:
    """Mengagregasi probabilitas prediksi per kabupaten/kota dan mempertahankan wilayah tanpa data."""
    valid_pts = joined_gdf[joined_gdf["kode_wilayah"].notna()].copy()

    if valid_pts.empty:
        agg_df = pd.DataFrame(columns=["kode_wilayah", "risiko_rata", "risiko_maks", "jumlah_titik", "jumlah_bahaya", "proporsi_bahaya"])
    else:
        agg_df = (
            valid_pts.groupby("kode_wilayah", as_index=False)
            .agg(
                risiko_rata=("peluang_hotspot", "mean"),
                risiko_maks=("peluang_hotspot", "max"),
                jumlah_titik=("peluang_hotspot", "count"),
                jumlah_bahaya=("peluang_hotspot", lambda x: int((x >= threshold).sum())),
                tanggal_prediksi=("date", "first") if "date" in valid_pts.columns else ("peluang_hotspot", lambda _: date_label),
            )
        )
        agg_df["proporsi_bahaya"] = (agg_df["jumlah_bahaya"] / agg_df["jumlah_titik"].clip(lower=1)).round(3)

    merged = admin_gdf.merge(agg_df, on="kode_wilayah", how="left")
    merged["jumlah_titik"] = merged["jumlah_titik"].fillna(0).astype(int)
    merged["jumlah_bahaya"] = merged["jumlah_bahaya"].fillna(0).astype(int)
    merged["proporsi_bahaya"] = merged["proporsi_bahaya"].fillna(0.0)
    if "tanggal_prediksi" not in merged.columns:
        merged["tanggal_prediksi"] = date_label
    else:
        merged["tanggal_prediksi"] = merged["tanggal_prediksi"].fillna(date_label)

    kats, colors, notes = [], [], []
    for _, row in merged.iterrows():
        cnt = int(row["jumlah_titik"])
        prob = None if cnt == 0 or pd.isna(row["risiko_rata"]) else float(row["risiko_rata"])
        kat, rgba = assign_risk_color(prob, cnt, danger_threshold=threshold, regional_thresholds=regional_thresholds)
        kats.append(kat)
        colors.append(rgba)
        if cnt == 0:
            notes.append("Tidak ada titik pantau di wilayah ini")
        elif cnt == 1:
            notes.append("Keterbatasan: hanya diwakili 1 titik pantau")
        else:
            notes.append(f"Agregasi {cnt} titik pantau")

    merged["kategori_risiko"] = kats
    merged["fill_color"] = colors
    merged["line_color"] = [[71, 85, 105, 180] for _ in range(len(merged))]
    merged["risiko_rata_persen"] = (merged["risiko_rata"].fillna(0.0) * 100).round(1)
    merged["risiko_maks_persen"] = (merged["risiko_maks"].fillna(0.0) * 100).round(1)
    merged["catatan_representasi"] = notes

    table_df = merged[merged["jumlah_titik"] > 0][[
        "nama_wilayah",
        "nama_provinsi",
        "risiko_rata_persen",
        "risiko_maks_persen",
        "jumlah_titik",
        "jumlah_bahaya",
        "kategori_risiko",
        "tanggal_prediksi",
        "catatan_representasi",
    ]].sort_values("risiko_rata_persen", ascending=False).reset_index(drop=True)

    return merged, table_df


def build_grid_choropleth_geojson(
    df_pred: pd.DataFrame,
    threshold: float,
    land_coords: set[tuple[float, float]] | None = None,
    step_deg: float = 2.0,
    subdivide: int = 6,
    predict_fn=None,
    include_ocean: bool = False,
    regional_thresholds: dict[str, float] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Memecah setiap sel grid (2°×2°) menjadi sub-grid (6×6) tanpa celah kosong
    dan mengisi tiap kotak baru dengan prediksi dari titik-titik sekitarnya (IDW)."""
    if df_pred.empty:
        return {"type": "FeatureCollection", "features": []}, pd.DataFrame()

    sub_step = step_deg / float(subdivide)
    half_sub = sub_step / 2.0
    km_approx = round(sub_step * 111)

    df_work = df_pred.copy()
    if land_coords is not None:
        is_land_mask = df_work.apply(
            lambda r: (round(float(r["latitude"]), 4), round(float(r["longitude"]), 4)) in land_coords,
            axis=1,
        )
        df_land = df_work[is_land_mask].reset_index(drop=True)
        df_ocean = df_work[~is_land_mask].reset_index(drop=True)
    else:
        df_land = df_work.reset_index(drop=True)
        df_ocean = df_work.iloc[0:0].copy()

    features = []
    table_rows = []

    if not df_land.empty:
        # Bangun seluruh sub-kotak (subdivide x subdivide) untuk setiap sel daratan tanpa celah
        offsets = [(-step_deg / 2.0) + (i + 0.5) * sub_step for i in range(subdivide)]
        sub_records = []
        for _, row in df_land.iterrows():
            c_lat = float(row["latitude"])
            c_lon = float(row["longitude"])
            tgl = str(row.get("date", "-"))
            for d_lat in offsets:
                for d_lon in offsets:
                    sub_records.append({
                        "latitude": round(c_lat + d_lat, 5),
                        "longitude": round(c_lon + d_lon, 5),
                        "parent_lat": c_lat,
                        "parent_lon": c_lon,
                        "date": tgl,
                    })

        sub_df = pd.DataFrame(sub_records)

        # Hitung bobot IDW (Inverse Distance Weighting) dari k=4 titik daratan terdekat di sekitarnya
        src_coords = df_land[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        dst_coords = sub_df[["latitude", "longitude"]].to_numpy(dtype=np.float64)
        dists = np.sqrt(
            (dst_coords[:, 0:1] - src_coords[:, 0:1].T) ** 2
            + (dst_coords[:, 1:2] - src_coords[:, 1:2].T) ** 2
        )

        k_neighbors = min(4, len(df_land))
        nn_idx = np.argpartition(dists, kth=k_neighbors - 1, axis=1)[:, :k_neighbors]
        nn_dists = np.take_along_axis(dists, nn_idx, axis=1)
        weights = 1.0 / (nn_dists ** 2 + 1e-6)
        weights /= weights.sum(axis=1, keepdims=True)

        weather_cols = [
            "precipitation_sum",
            "temperature_2m_max",
            "et0_fao_evapotranspiration",
            "relative_humidity_2m_min",
            "wind_speed_10m_max",
            "vapour_pressure_deficit_max",
            "soil_moisture_0_to_7cm_mean",
            "soil_moisture_7_to_28cm_mean",
        ]
        for col in weather_cols:
            if col in df_land.columns:
                src_vals = df_land[col].to_numpy(dtype=np.float64)
                sub_df[col] = np.sum(src_vals[nn_idx] * weights, axis=1)

        if predict_fn is not None and all(c in sub_df.columns for c in weather_cols):
            sub_df["peluang_hotspot"] = predict_fn(sub_df)
        else:
            src_probs = df_land["peluang_hotspot"].to_numpy(dtype=np.float64)
            sub_df["peluang_hotspot"] = np.sum(src_probs[nn_idx] * weights, axis=1)

        for idx, row in sub_df.iterrows():
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            prob = float(row["peluang_hotspot"])
            tgl = str(row["date"])

            kat, fill_rgba = assign_risk_color(
                prob,
                jumlah_titik=1,
                danger_threshold=threshold,
                regional_thresholds=regional_thresholds,
            )
            bahaya_cnt = int(prob >= threshold)
            wilayah_label = f"Sub-Grid ({lat:.2f}°, {lon:.2f}°)"
            prov_label = "Sumatra" if lon <= 106.5 else "Kalimantan"
            catatan = (
                f"Sub-grid {sub_step:.2f}°×{sub_step:.2f}° (~{km_approx}×{km_approx} km), "
                f"prediksi IDW dari {k_neighbors} titik sekitar"
            )

            props = {
                "id": int(idx),
                "nama_wilayah": wilayah_label,
                "nama_provinsi": prov_label,
                "risiko_rata_persen": round(prob * 100, 1),
                "risiko_maks_persen": round(prob * 100, 1),
                "jumlah_titik": 1,
                "jumlah_bahaya": bahaya_cnt,
                "kategori_risiko": kat,
                "tanggal_prediksi": tgl,
                "suhu_maks": round(float(row.get("temperature_2m_max", 0.0)), 1),
                "kelembapan_min": round(float(row.get("relative_humidity_2m_min", 0.0)), 1),
                "hujan_mm": round(float(row.get("precipitation_sum", 0.0)), 1),
                "catatan_representasi": catatan,
                "fill_color": fill_rgba,
                "line_color": [255, 255, 255, 90],
            }

            coords = [[
                [lon - half_sub, lat - half_sub],
                [lon + half_sub, lat - half_sub],
                [lon + half_sub, lat + half_sub],
                [lon - half_sub, lat + half_sub],
                [lon - half_sub, lat - half_sub],
            ]]

            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": coords},
                "properties": props,
            })

            table_rows.append({
                "nama_wilayah": wilayah_label,
                "nama_provinsi": prov_label,
                "risiko_rata_persen": props["risiko_rata_persen"],
                "risiko_maks_persen": props["risiko_maks_persen"],
                "jumlah_titik": 1,
                "jumlah_bahaya": bahaya_cnt,
                "kategori_risiko": kat,
                "tanggal_prediksi": tgl,
                "catatan_representasi": catatan,
            })

    if include_ocean and not df_ocean.empty:
        half_ocean = step_deg / 2.0
        for idx, row in df_ocean.iterrows():
            lat = float(row["latitude"])
            lon = float(row["longitude"])
            coords = [[
                [lon - half_ocean, lat - half_ocean],
                [lon + half_ocean, lat - half_ocean],
                [lon + half_ocean, lat + half_ocean],
                [lon - half_ocean, lat + half_ocean],
                [lon - half_ocean, lat - half_ocean],
            ]]
            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": coords},
                "properties": {
                    "id": 100000 + int(idx),
                    "nama_wilayah": f"Grid Laut ({lat:.1f}°, {lon:.1f}°)",
                    "nama_provinsi": "Sumatra" if lon <= 106.5 else "Kalimantan",
                    "risiko_rata_persen": 0.0,
                    "risiko_maks_persen": 0.0,
                    "jumlah_titik": 0,
                    "jumlah_bahaya": 0,
                    "kategori_risiko": "Laut / Non-Daratan",
                    "tanggal_prediksi": str(row.get("date", "-")),
                    "catatan_representasi": "Grid perairan (soil moisture = 0), bukan lahan daratan",
                    "fill_color": [148, 163, 184, 65],
                    "line_color": [148, 163, 184, 80],
                },
            })

    table_df = (
        pd.DataFrame(table_rows)
        .sort_values("risiko_rata_persen", ascending=False)
        .reset_index(drop=True)
        if table_rows
        else pd.DataFrame()
    )
    return {"type": "FeatureCollection", "features": features}, table_df


def aggregate_peak_admin_by_date(
    df_fc: pd.DataFrame,
    admin_gdf,
    threshold: float,
    regional_thresholds: dict[str, float] | None = None,
) -> tuple[Any, pd.DataFrame]:
    """Untuk mode puncak real-time: agregasi per (wilayah, tanggal) dulu, lalu pilih tanggal puncak."""
    joined_all, _ = assign_regions_to_predictions(df_fc, admin_gdf)
    valid = joined_all[joined_all["kode_wilayah"].notna()].copy()

    if valid.empty:
        return aggregate_regional_risk(joined_all, admin_gdf, threshold, date_label="-", regional_thresholds=regional_thresholds)

    per_date = (
        valid.groupby(["kode_wilayah", "date"], as_index=False)
        .agg(
            risiko_rata=("peluang_hotspot", "mean"),
            risiko_maks=("peluang_hotspot", "max"),
            jumlah_titik=("peluang_hotspot", "count"),
            jumlah_bahaya=("peluang_hotspot", lambda x: int((x >= threshold).sum())),
        )
    )
    per_date["proporsi_bahaya"] = (per_date["jumlah_bahaya"] / per_date["jumlah_titik"].clip(lower=1)).round(3)

    # Pilih satu tanggal dengan risiko rata-rata tertinggi untuk tiap wilayah (tidak mencampur tanggal berbeda)
    peak_df = (
        per_date.sort_values(["risiko_rata", "risiko_maks"], ascending=[False, False])
        .groupby("kode_wilayah", as_index=False)
        .first()
        .rename(columns={"date": "tanggal_prediksi"})
    )

    merged = admin_gdf.merge(peak_df, on="kode_wilayah", how="left")
    merged["jumlah_titik"] = merged["jumlah_titik"].fillna(0).astype(int)
    merged["jumlah_bahaya"] = merged["jumlah_bahaya"].fillna(0).astype(int)
    merged["proporsi_bahaya"] = merged["proporsi_bahaya"].fillna(0.0)
    merged["tanggal_prediksi"] = merged["tanggal_prediksi"].fillna("-")

    kats, colors, notes = [], [], []
    for _, row in merged.iterrows():
        cnt = int(row["jumlah_titik"])
        prob = None if cnt == 0 or pd.isna(row["risiko_rata"]) else float(row["risiko_rata"])
        kat, rgba = assign_risk_color(prob, cnt, danger_threshold=threshold, regional_thresholds=regional_thresholds)
        kats.append(kat)
        colors.append(rgba)
        if cnt == 0:
            notes.append("Tidak ada titik pantau di wilayah ini")
        elif cnt == 1:
            notes.append("Keterbatasan: hanya diwakili 1 titik pantau")
        else:
            notes.append(f"Agregasi {cnt} titik pantau pada tanggal puncak")

    merged["kategori_risiko"] = kats
    merged["fill_color"] = colors
    merged["line_color"] = [[71, 85, 105, 180] for _ in range(len(merged))]
    merged["risiko_rata_persen"] = (merged["risiko_rata"].fillna(0.0) * 100).round(1)
    merged["risiko_maks_persen"] = (merged["risiko_maks"].fillna(0.0) * 100).round(1)
    merged["catatan_representasi"] = notes

    table_df = merged[merged["jumlah_titik"] > 0][[
        "nama_wilayah",
        "nama_provinsi",
        "risiko_rata_persen",
        "risiko_maks_persen",
        "jumlah_titik",
        "jumlah_bahaya",
        "kategori_risiko",
        "tanggal_prediksi",
        "catatan_representasi",
    ]].sort_values("risiko_rata_persen", ascending=False).reset_index(drop=True)

    return merged, table_df


def render_choropleth_map(
    geojson_data: dict,
    tooltip_html: str,
    center_lat: float = 0.0,
    center_lon: float = 107.5,
    zoom: float = 4.9,
):
    """Merender Choropleth Map menggunakan PyDeck GeoJsonLayer."""
    layer = pdk.Layer(
        "GeoJsonLayer",
        data=geojson_data,
        pickable=True,
        stroked=True,
        filled=True,
        extruded=False,
        get_fill_color="properties.fill_color",
        get_line_color="properties.line_color",
        get_line_width=1500,
        line_width_min_pixels=1,
        auto_highlight=True,
    )

    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=zoom,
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
    st.pydeck_chart(deck, use_container_width=True)

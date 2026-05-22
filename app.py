import re
import random
import streamlit as st
import pandas as pd
import numpy as np
from ortools.linear_solver import pywraplp


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda col: str(col).strip())


def safe_parse_nilai_perolehan(value) -> float:
    if pd.isna(value):
        return 0.0

    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return float(value)
        except Exception:
            return 0.0

    text = str(value).strip()
    if text == "":
        return 0.0

    cleaned = re.sub(r"[^0-9.,-]", "", text)
    if cleaned.count(",") >= 1 and cleaned.count(".") >= 1:
        cleaned = cleaned.replace(".", "").replace(",", ".")
    elif cleaned.count(",") == 1 and cleaned.count(".") == 0:
        cleaned = cleaned.replace(",", ".")
    elif cleaned.count(".") > 1:
        cleaned = cleaned.replace(".", "")

    try:
        return float(cleaned)
    except Exception:
        return 0.0


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    df = df.dropna(how="all").reset_index(drop=True)

    expected_categorical = ["Kondisi", "Usul Hapus", "Henti Guna"]
    expected_text = ["Kode Barang", "NUP", "Nama Barang", "Kecamatan", "Kab/Kota"]
    expected_numeric = ["Nilai Perolehan"]
    expected_location = ["lat", "long"]

    for col in expected_categorical + expected_text + expected_numeric + expected_location:
        if col not in df.columns:
            if col in expected_numeric:
                df[col] = 0.0
            elif col in expected_location:
                df[col] = np.nan
            else:
                df[col] = ""

    for col in expected_categorical + ["Kode Barang", "NUP"]:
        df[col] = df[col].fillna("Tidak").astype(str).str.strip().str.title()

    for col in expected_text:
        if col not in ["Kode Barang", "NUP"]:
            df[col] = df[col].fillna("").astype(str).str.strip()

    if "NUP" in df.columns:
        df["NUP"] = (
            df["NUP"].astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
        )

    df["Nilai Perolehan"] = df["Nilai Perolehan"].apply(safe_parse_nilai_perolehan)

    if "lat" in df.columns:
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    if "long" in df.columns:
        df["long"] = pd.to_numeric(df["long"], errors="coerce")

    return df


def count_filter_failures(df: pd.DataFrame, batas_minimal_nilai: float) -> dict:
    condition_fail = df["Kondisi"] == "Rusak Berat"
    status_fail = df["Usul Hapus"].isin(["Ya", "True"]) | df["Henti Guna"].isin(["Ya", "True"])
    code_fail = ~df["Kode Barang"].astype(str).str.startswith(("4.01", "401"))
    value_fail = df["Nilai Perolehan"] < float(batas_minimal_nilai)

    return {
        "initial_rows": len(df),
        "condition_failures": int(condition_fail.sum()),
        "status_failures": int(status_fail.sum()),
        "code_failures": int(code_fail.sum()),
        "value_failures": int(value_fail.sum()),
    }


def filter_dataframe(df: pd.DataFrame, batas_minimal_nilai: float) -> pd.DataFrame:
    condition_ok = df["Kondisi"] != "Rusak Berat"
    status_ok = ~(df["Usul Hapus"].isin(["Ya", "True"]) | df["Henti Guna"].isin(["Ya", "True"]))
    code_ok = df["Kode Barang"].astype(str).str.startswith(("4.01", "401"))
    value_ok = df["Nilai Perolehan"] >= float(batas_minimal_nilai)

    combined = condition_ok & status_ok & code_ok & value_ok
    return df[combined].copy().reset_index(drop=True)


def calculate_premi(df: pd.DataFrame, rate_premi: float, bulan_pengajuan: int) -> pd.DataFrame:
    df = df.copy()
    pembagi = max(min(int(bulan_pengajuan), 12), 1)
    df["Premi Aktual"] = (
        df["Nilai Perolehan"] * (float(rate_premi) / 100.0) * ((13 - pembagi) / 12.0)
    )
    df["Premi Aktual"] = df["Premi Aktual"].astype(float)
    return df


def get_bnpb_risk_score(row: pd.Series) -> int:
    lat = row.get("lat", np.nan)
    long = row.get("long", np.nan)
    if pd.notna(lat) and pd.notna(long):
        try:
            if float(lat) != 0.0 or float(long) != 0.0:
                return random.randint(70, 100)
        except Exception:
            pass

    kecamatan = str(row.get("Kecamatan", "")).strip()
    kabkota = str(row.get("Kab/Kota", "")).strip()
    if kecamatan or kabkota:
        return random.randint(40, 80)

    return 50


def assign_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Risk Score"] = df.apply(get_bnpb_risk_score, axis=1).astype(int)
    return df


def optimize_assets(df: pd.DataFrame, budget: float) -> tuple[pd.DataFrame, str | None]:
    if df.empty:
        return df.copy(), None

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if solver is None:
        return df.copy(), "Solver OR-Tools tidak tersedia. Mengembalikan seluruh aset yang lolos filter."

    n = len(df)
    x_vars = [solver.IntVar(0, 1, f"x_{i}") for i in range(n)]
    total_premi = solver.Sum([x_vars[i] * float(df.at[i, "Premi Aktual"]) for i in range(n)])

    solver.Add(total_premi <= float(budget))
    solver.Add(total_premi >= float(budget) * 0.75)

    objective = solver.Objective()
    for i in range(n):
        objective.SetCoefficient(x_vars[i], int(df.at[i, "Risk Score"]))
    objective.SetMaximization()

    status = solver.Solve()
    if status in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        selected = [i for i in range(n) if x_vars[i].solution_value() > 0.5]
        return df.iloc[selected].reset_index(drop=True), None

    return df.copy().reset_index(drop=True), (
        "Tidak ada kombinasi aset yang memenuhi batas 75%-100% pagu. "
        "Mengembalikan semua aset yang lolos filter sebagai fallback."
    )


def format_currency(value: float) -> str:
    try:
        return f"Rp {value:,.0f}"
    except Exception:
        return "Rp 0"


def load_excel(file) -> pd.DataFrame:
    try:
        return pd.read_excel(file)
    except Exception as exc:
        raise ValueError(f"Gagal membaca file Excel: {exc}")


st.set_page_config(page_title="Sistem Prioritas Asuransi BMN - BRIN", layout="wide")
st.title("🏢 Sistem Prioritas Asuransi BMN - BRIN")

with st.sidebar:
    st.header("Parameter Simulasi")
    pagu_anggaran = st.number_input(
        "Pagu Anggaran (Rp)",
        min_value=0,
        step=100000000,
        value=1000000000,
        format="%i",
    )
    bulan_pengajuan = st.number_input(
        "Bulan Pengajuan (1-12)",
        min_value=1,
        max_value=12,
        value=1,
        format="%i",
    )
    rate_premi = st.number_input(
        "Rate Premi (%)",
        min_value=0.0,
        value=0.1961,
        format="%.4f",
    )
    batas_minimal_nilai = st.number_input(
        "Batas Minimal Nilai (Rp)",
        min_value=0,
        value=50000000,
        step=10000000,
        format="%i",
    )
    st.markdown("---")
    upload_file = st.file_uploader("Unggah file SIMAN (.xls/.xlsx)", type=["xls", "xlsx"])

if upload_file is not None:
    try:
        with st.spinner("Memproses data..."):
            raw_df = load_excel(upload_file)
            cleaned_df = clean_dataframe(raw_df)
            diagnostics = count_filter_failures(cleaned_df, batas_minimal_nilai)
            filtered_df = filter_dataframe(cleaned_df, batas_minimal_nilai)
            scored_df = assign_risk_scores(filtered_df)
            premium_df = calculate_premi(scored_df, rate_premi, bulan_pengajuan)
            selected_df, fallback_message = optimize_assets(premium_df, pagu_anggaran)

            total_assets_selected = len(selected_df)
            total_premi = selected_df["Premi Aktual"].sum() if total_assets_selected else 0.0
            percent_serapan = (total_premi / pagu_anggaran * 100) if pagu_anggaran > 0 else 0.0

        with st.expander("Diagnostic Report"):
            st.write(f"Total baris awal: {diagnostics['initial_rows']}")
            st.write(f"Total baris tersisa setelah filter: {len(filtered_df)}")
            st.write(f"Total baris dijatuhkan: {diagnostics['initial_rows'] - len(filtered_df)}")
            st.markdown("- **Kondisi Rusak Berat:** {0} aset".format(diagnostics["condition_failures"]))
            st.markdown("- **Usul Hapus/Henti Guna:** {0} aset".format(diagnostics["status_failures"]))
            st.markdown("- **Kode Barang bukan 4.01/401:** {0} aset".format(diagnostics["code_failures"]))
            st.markdown("- **Nilai Perolehan di bawah batas minimal:** {0} aset".format(diagnostics["value_failures"]))

        if fallback_message:
            st.warning(fallback_message)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Aset Terpilih", f"{total_assets_selected}")
        col2.metric("Total Estimasi Premi", format_currency(total_premi))
        col3.metric("Persentase Serapan Pagu", f"{percent_serapan:.2f}%")

        if percent_serapan >= 75:
            st.success("Persentase serapan pagu telah memenuhi minimal 75%.")
        else:
            st.error("Persentase serapan pagu berada di bawah 75%.")

        if total_assets_selected:
            result_df = selected_df.loc[
                :, ["Kode Barang", "NUP", "Nama Barang", "Nilai Perolehan", "Premi Aktual", "Risk Score"]
            ].copy()
            result_df["Nilai Perolehan"] = result_df["Nilai Perolehan"].apply(format_currency)
            result_df["Premi Aktual"] = result_df["Premi Aktual"].apply(format_currency)
            result_df.index = np.arange(1, len(result_df) + 1)
            st.dataframe(result_df, use_container_width=True)
        else:
            st.info("Tidak ada aset terpilih dalam simulasi. Periksa parameter dan data input.")

    except Exception as exc:
        st.error(f"Terjadi kesalahan saat memproses file: {exc}")
else:
    st.info("Silakan unggah file SIMAN untuk memulai simulasi.")

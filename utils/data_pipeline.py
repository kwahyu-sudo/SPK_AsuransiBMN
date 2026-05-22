import pandas as pd
import re


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=lambda col: str(col).strip())
    return df


def _drop_empty_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(how="all").reset_index(drop=True)


def _fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["Kondisi", "Usul Hapus", "Henti Guna"]:
        if col in df.columns:
            df[col] = df[col].fillna("Tidak")
    if "Nilai Perolehan" in df.columns:
        df["Nilai Perolehan"] = df["Nilai Perolehan"].fillna(0)
    return df


def _normalize_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in ["Kondisi", "Usul Hapus", "Henti Guna", "Kode Barang"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.title()
    return df


def _clean_numeric_column(df: pd.DataFrame) -> pd.DataFrame:
    if "Nilai Perolehan" in df.columns:
        df["Nilai Perolehan"] = (
            df["Nilai Perolehan"]
            .astype(str)
            .replace(r"[^0-9.-]", "", regex=True)
            .replace("", "0")
            .astype(float)
        )
    return df


def load_and_clean_data(file) -> pd.DataFrame:
    try:
        df = pd.read_excel(file)
    except Exception as exc:
        raise ValueError(f"Gagal membaca file Excel: {exc}")

    df = _normalize_columns(df)
    df = _drop_empty_rows(df)
    df = _fill_missing_values(df)
    df = _normalize_text_columns(df)
    df = _clean_numeric_column(df)
    return df


def filter_assets(df: pd.DataFrame, batas_minimal_nilai: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    required_columns = ["Kondisi", "Usul Hapus", "Henti Guna", "Kode Barang", "Nilai Perolehan"]
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Data tidak memiliki kolom wajib: {', '.join(missing_cols)}")

    condition = (
        (df["Kondisi"] != "Rusak Berat")
        & (~df["Usul Hapus"].isin(["Ya", "True"]))
        & (~df["Henti Guna"].isin(["Ya", "True"]))
        & df["Kode Barang"].astype(str).str.startswith("4.01")
        & (df["Nilai Perolehan"] >= float(batas_minimal_nilai))
    )
    filtered_df = df[condition].copy().reset_index(drop=True)
    excluded_df = df[~condition].copy().reset_index(drop=True)
    return filtered_df, excluded_df


def calculate_premi(df: pd.DataFrame, rate_premi: float, bulan_pengajuan: int) -> pd.DataFrame:
    if "Nilai Perolehan" not in df.columns:
        raise ValueError("Kolom 'Nilai Perolehan' tidak ditemukan dalam data.")

    df = df.copy()
    df["Premi Aktual"] = (
        df["Nilai Perolehan"] * (float(rate_premi) / 100.0) * ((13 - int(bulan_pengajuan)) / 12.0)
    )
    df["Premi Aktual"] = df["Premi Aktual"].astype(float)
    return df

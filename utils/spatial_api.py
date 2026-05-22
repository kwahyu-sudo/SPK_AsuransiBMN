import random
import pandas as pd


def get_bnpb_risk_score(tier: int, data: dict) -> int:
    return random.randint(1, 100)


def _normal_float(value) -> float:
    try:
        return float(value)
    except Exception:
        return float("nan")


def enrich_risk_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    lat_exists = "lat" in df.columns
    long_exists = "long" in df.columns
    kec_exists = "Kecamatan" in df.columns
    kab_exists = "Kab/Kota" in df.columns

    def compute_risk(row):
        latitude = _normal_float(row["lat"]) if lat_exists else float("nan")
        longitude = _normal_float(row["long"]) if long_exists else float("nan")
        if pd.notna(latitude) and pd.notna(longitude):
            return get_bnpb_risk_score(1, {"lat": latitude, "long": longitude})

        if kec_exists and isinstance(row["Kecamatan"], str) and row["Kecamatan"].strip():
            return get_bnpb_risk_score(2, {"Kecamatan": row["Kecamatan"].strip()})

        if kab_exists and isinstance(row["Kab/Kota"], str) and row["Kab/Kota"].strip():
            return get_bnpb_risk_score(2, {"Kab/Kota": row["Kab/Kota"].strip()})

        return 50

    df["Risk Score"] = df.apply(compute_risk, axis=1).astype(int)
    return df

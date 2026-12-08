"""Download, verify and load the experiment data.

    python -m abtest.data --out data/hillstrom.csv
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]

COLUMNS = {
    "recency": "int",          # months since last purchase (1-12)
    "history_segment": "str",  # bucket of last year's spend, e.g. "2) $100 - $200"
    "history": "float",        # dollars spent in the past year
    "mens": "int",             # 1 = bought men's merchandise in the past year
    "womens": "int",           # 1 = bought women's merchandise in the past year
    "zip_code": "str",         # Urban / Surburban (sic) / Rural
    "newbie": "int",           # 1 = new customer in the past twelve months
    "channel": "str",          # Phone / Web / Multichannel
    "segment": "str",          # the arm: Mens E-Mail / Womens E-Mail / No E-Mail
    "visit": "int",            # visited the website in the 2 weeks after the e-mail
    "conversion": "int",       # bought something in those 2 weeks
    "spend": "float",          # dollars spent in those 2 weeks
}


def load_config(path: str | Path | None = None) -> dict:
    with open(Path(path) if path else ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, out: Path, expected_sha256: str) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, out)
    got = sha256(out)
    if got != expected_sha256:
        raise ValueError(f"checksum mismatch for {out}: got {got}, expected {expected_sha256}")
    return out


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df[list(COLUMNS)].isna().any().any():
        raise ValueError("unexpected missing values")
    for col, kind in COLUMNS.items():
        if kind == "int":
            df[col] = df[col].astype(int)
        elif kind == "float":
            df[col] = df[col].astype(float)
        else:
            df[col] = df[col].astype(str)
    df.insert(0, "customer_id", range(1, len(df) + 1))
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/hillstrom.csv")
    args = ap.parse_args()
    cfg = load_config()
    out = download(cfg["data"]["url"], Path(args.out), cfg["data"]["sha256"])
    print(f"downloaded {out} ({out.stat().st_size:,} bytes), checksum ok")


if __name__ == "__main__":
    main()

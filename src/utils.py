from pathlib import Path
import time
import tracemalloc
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "outputs" / "figures"
TAB_DIR = ROOT / "outputs" / "tables"

for _d in (PROC_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def profile_run(name: str, fn, *args, **kwargs):
    """Run fn(*args, **kwargs) and return (result, benchmark_dict)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
    finally:
        elapsed_s = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    metrics = {
        "method": name,
        "time_sec": round(elapsed_s, 4),
        "peak_ram_mb": round(peak_bytes / (1024 ** 2), 3),
    }
    print(f"[PROFILE] {name}: {metrics['time_sec']:.4f}s | Peak RAM: {metrics['peak_ram_mb']:.3f} MB")
    return result, metrics


def short_label(text: str, max_len: int = 38) -> str:
    """Shorten long HS product descriptions for clean plot axes & rule tables."""
    text = str(text).strip()
    return text if len(text) <= max_len else text[: max_len - 1].rstrip() + "…"


def build_hs_label_maps(df_pak: pd.DataFrame):
    """Return (hs2_map, hs4_map) using the highest-value HS-6 description per group."""
    hs6_val = df_pak.groupby(["hs2", "hs4", "k", "product_desc"], as_index=False)["v"].sum()

    top_hs4 = hs6_val.sort_values("v", ascending=False).drop_duplicates("hs4")
    hs4_map = {
        r["hs4"]: f"{r['hs4']} | {short_label(r['product_desc'])}"
        for _, r in top_hs4.iterrows()
    }

    top_hs2 = hs6_val.sort_values("v", ascending=False).drop_duplicates("hs2")
    hs2_map = {
        r["hs2"]: f"Ch.{r['hs2']} | {short_label(r['product_desc'], 26)}"
        for _, r in top_hs2.iterrows()
    }
    return hs2_map, hs4_map


def save_benchmark_row(row: dict, filename: str = "benchmarks_all.csv"):
    """Append or replace a method row inside outputs/tables/benchmarks_all.csv."""
    path = TAB_DIR / filename
    new_df = pd.DataFrame([row])
    if path.exists():
        old_df = pd.read_csv(path)
        old_df = old_df[old_df["method"] != row["method"]]
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df.to_csv(path, index=False)
    return out_df
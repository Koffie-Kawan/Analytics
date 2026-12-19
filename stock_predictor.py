"""Koffie Kawan Data Science Stock Prediction & Usage Analytics Engine.

Diadaptasi langsung dari CAPSTONE_Koffie_Kawan_DS.ipynb (Bagian 10: Model Prediksi Kebutuhan Stok Bahan Baku):
- Menghitung pemakaian harian tiap bahan (transaksi x resep), hari tanpa transaksi diisi 0.
- Evaluasi 4 model pada 28 hari terakhir (Baseline rata-rata latih, Rata-rata 7 hari terakhir,
  Regresi Linear, Random Forest) menggunakan metrik utama WAPE mingguan (%).
- Memilih model dengan WAPE mingguan rata-rata terendah, melatih ulang pada seluruh data,
  dan memprediksi kebutuhan 30 hari ke depan + faktor aman 10% (FAKTOR_AMAN = 1.10).
"""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

DEFAULT_XLSX = Path(__file__).resolve().parent / "DATA_DUMMY_CAPSTONE_FIX.xlsx"
HORIZON_DAYS = 30
TEST_DAYS = 28
SAFETY_FACTOR = 1.10

MODELS = [
    "Baseline (rata-rata latih)",
    "Rata-rata 7 hari terakhir",
    "Regresi Linear",
    "Random Forest",
]


def _build_features(idx: pd.DatetimeIndex, t0: pd.Timestamp) -> pd.DataFrame:
    x = pd.DataFrame(index=idx)
    x["t"] = (idx - t0).days
    x["tgl"] = idx.day
    for d in range(7):
        x[f"dow_{d}"] = (idx.dayofweek == d).astype(int)
    return x


def _predict_series(model_name: str, y_tr: pd.Series, x_tr: pd.DataFrame, x_pr: pd.DataFrame) -> np.ndarray:
    if model_name == "Baseline (rata-rata latih)":
        p = np.full(len(x_pr), float(y_tr.mean()) if len(y_tr) else 0.0)
    elif model_name == "Rata-rata 7 hari terakhir":
        tail = y_tr.iloc[-7:] if len(y_tr) >= 7 else y_tr
        p = np.full(len(x_pr), float(tail.mean()) if len(tail) else 0.0)
    elif model_name == "Regresi Linear":
        cols = ["t"] + [f"dow_{d}" for d in range(7)]
        p = LinearRegression().fit(x_tr[cols], y_tr).predict(x_pr[cols])
    else:  # Random Forest
        p = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42, n_jobs=1).fit(x_tr, y_tr).predict(x_pr)
    return np.clip(p, 0.0, None)


def _weekly_sum(series: pd.Series) -> pd.Series:
    return series.groupby(np.arange(len(series)) // 7).sum()


def load_from_xlsx(xlsx_path: Path = DEFAULT_XLSX) -> tuple[list[dict], list[dict], list[dict]]:
    """Muat ingredients, recipes, dan transactions dari DATA_DUMMY_CAPSTONE_FIX.xlsx."""
    bahan_df = pd.read_excel(xlsx_path, sheet_name="Data Bahan Baku")
    resep_df = pd.read_excel(xlsx_path, sheet_name="Data Resep")
    tx_df = pd.read_excel(xlsx_path, sheet_name="Data Transaksi")

    ingredients = [
        {
            "id": str(r["ID Bahan Baku"]).strip(),
            "name": str(r["Nama Bahan Baku"]).strip(),
            "category": str(r["Kategori"]).strip(),
            "unit": str(r["Satuan"]).strip(),
            "recipeUnit": str(r["Satuan Resep"]).strip(),
            "contents": float(r["Isi per Satuan"]),
            "buyPrice": int(r["Harga Beli(Rp)"]),
            "stock": None,
            "minimum": None,
        }
        for _, r in bahan_df.iterrows()
    ]

    recipes = [
        {
            "menuId": str(r["ID Menu"]).strip(),
            "ingredientId": str(r["ID Bahan Baku"]).strip(),
            "quantity": float(r["Takaran per Porsi"]),
        }
        for _, r in resep_df.iterrows()
    ]

    transactions = []
    for _, r in tx_df.iterrows():
        dt = pd.to_datetime(r["Tanggal"]).strftime("%Y-%m-%d")
        transactions.append(
            {
                "id": str(r["ID Transaksi"]).strip(),
                "date": dt,
                "items": [{"menuId": str(r["ID Menu"]).strip(), "quantity": int(r["Jumlah"])}],
            }
        )
    return ingredients, recipes, transactions


def compute_stock_prediction(
    transactions: list[dict[str, Any]] | None = None,
    recipes: list[dict[str, Any]] | None = None,
    ingredients: list[dict[str, Any]] | None = None,
    horizon_days: int = HORIZON_DAYS,
    safety_factor: float = SAFETY_FACTOR,
) -> dict[str, Any]:
    """Hitung evaluasi 4 model dan prediksi kebutuhan stok 30 hari ke depan."""
    if not transactions or not recipes or not ingredients:
        ingredients, recipes, transactions = load_from_xlsx()

    ing_map = {str(i["id"]): i for i in ingredients}
    recipe_by_menu: dict[str, list[dict[str, Any]]] = {}
    for rec in recipes:
        recipe_by_menu.setdefault(str(rec["menuId"]), []).append(rec)

    usage_rows: list[tuple[str, str, float]] = []
    for tx in transactions:
        dt_str = str(tx.get("date") or "")[:10]
        if not dt_str:
            continue
        for it in tx.get("items") or []:
            menu_id = str(it.get("menuId") or "")
            qty = float(it.get("quantity") or it.get("qty") or 0)
            if qty <= 0:
                continue
            for rec in recipe_by_menu.get(menu_id, []):
                ing_id = str(rec["ingredientId"])
                if ing_id in ing_map:
                    usage_rows.append((dt_str, ing_id, qty * float(rec["quantity"])))

    if not usage_rows:
        return {
            "model_terbaik": "Baseline (rata-rata latih)",
            "wape_mingguan": None,
            "horizon_days": horizon_days,
            "safety_factor": safety_factor,
            "rekomendasi": [],
        }

    df = pd.DataFrame(usage_rows, columns=["tanggal", "id_bahan_baku", "total_pemakaian"])
    df["tanggal"] = pd.to_datetime(df["tanggal"])

    harian = df.groupby(["tanggal", "id_bahan_baku"])["total_pemakaian"].sum().unstack(fill_value=0.0)
    full_range = pd.date_range(harian.index.min(), harian.index.max(), freq="D")
    harian = harian.reindex(full_range, fill_value=0.0)

    # Pastikan semua bahan ada sebagai kolom
    for ing_id in ing_map:
        if ing_id not in harian.columns:
            harian[ing_id] = 0.0

    t0 = harian.index.min()
    use_eval = len(harian) > TEST_DAYS + 14

    if use_eval:
        train, test = harian.iloc[:-TEST_DAYS], harian.iloc[-TEST_DAYS:]
        x_tr, x_te = _build_features(train.index, t0), _build_features(test.index, t0)
        wape_scores: dict[str, list[float]] = {m: [] for m in MODELS}
        for ing_id in harian.columns:
            y_te = test[ing_id].values
            y_w = _weekly_sum(pd.Series(y_te))
            if float(y_w.sum()) <= 0:
                continue
            for m in MODELS:
                p = _predict_series(m, train[ing_id], x_tr, x_te)
                p_w = _weekly_sum(pd.Series(p))
                wape = float(np.abs(y_w - p_w).sum() / y_w.sum() * 100.0)
                wape_scores[m].append(wape)

        model_means = {
            m: (float(np.mean(vals)) if vals else float("inf")) for m, vals in wape_scores.items()
        }
        best_model = min(model_means, key=model_means.get)
        best_wape = round(model_means[best_model], 1) if math.isfinite(model_means[best_model]) else None
        baseline_wape = round(model_means["Baseline (rata-rata latih)"], 1) if math.isfinite(model_means["Baseline (rata-rata latih)"]) else None
    else:
        best_model = "Baseline (rata-rata latih)"
        best_wape = None
        baseline_wape = None

    future_dates = pd.date_range(harian.index.max() + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    x_all = _build_features(harian.index, t0)
    x_fut = _build_features(future_dates, t0)

    last_30 = harian.iloc[-min(30, len(harian)):]
    rekomendasi = []
    for ing_id, ing in ing_map.items():
        pred_daily = _predict_series(best_model, harian[ing_id], x_all, x_fut)
        pred_30 = float(pred_daily.sum())
        pred_safe = pred_30 * safety_factor
        actual_30 = float(last_30[ing_id].sum())
        historical_total = float(harian[ing_id].sum())
        contents = float(ing.get("contents") or 1)
        buy_price = int(ing.get("buyPrice") or 0)
        current_stock = ing.get("stock")
        kebutuhan_unit = int(math.ceil(pred_safe / contents)) if contents > 0 and pred_safe > 0 else 0

        saran_beli_unit = None
        if current_stock is not None and contents > 0:
            gap = max(0.0, pred_safe - float(current_stock))
            saran_beli_unit = int(math.ceil(gap / contents)) if gap > 0 else 0

        rekomendasi.append(
            {
                "ingredientId": ing_id,
                "ingredientName": ing["name"],
                "category": ing.get("category", ""),
                "recipeUnit": ing.get("recipeUnit", ""),
                "purchaseUnit": ing.get("unit", ""),
                "contentsPerUnit": contents,
                "buyPrice": buy_price,
                "currentStock": current_stock,
                "historicalUsage": round(historical_total, 2),
                "actual30Days": round(actual_30, 1),
                "predicted30Days": round(pred_30, 1),
                "predictedWithSafety": round(pred_safe, 1),
                "neededPurchaseUnits": kebutuhan_unit,
                "recommendedBuyUnits": saran_beli_unit,
                "estimatedCost30Days": round(pred_safe / contents * buy_price) if contents > 0 else 0,
            }
        )

    rekomendasi.sort(key=lambda r: r["predicted30Days"], reverse=True)
    return {
        "model_terbaik": best_model,
        "wape_mingguan": best_wape,
        "baseline_wape": baseline_wape,
        "horizon_days": horizon_days,
        "safety_factor": safety_factor,
        "date_range": {
            "from": str(harian.index.min().date()),
            "to": str(harian.index.max().date()),
            "total_days": len(harian),
            "forecast_from": str(future_dates.min().date()),
            "forecast_to": str(future_dates.max().date()),
        },
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "rekomendasi": rekomendasi,
    }


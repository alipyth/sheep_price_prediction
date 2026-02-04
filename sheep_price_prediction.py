#🐑
import os
import json
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

warnings.filterwarnings("ignore")

DATA_DIR = "artifacts"
os.makedirs(DATA_DIR, exist_ok=True)

DATA_FILE = os.path.join(DATA_DIR, "sheep_prices.csv")
FEATURES_FILE = os.path.join(DATA_DIR, "features.csv")
RAW_FILE = os.path.join(DATA_DIR, "raw_last.json")
MODEL_FILE = os.path.join(DATA_DIR, "model.joblib")

URL_PAGE = "https://price.itpnews.com/dashboard/market/505/chart"
URL_API = "https://price.itpnews.com/dashboard/market/priceLastYears"
PAYLOAD_ID = "301"

PRICE_MODE = "max"  # avg/min/max

ASSUME_TOMAN = True
FORCE_RIAL_TO_TOMAN = False

#  اگر True باشد، حتی وقتی دیتای جدید نیست، مدل دوباره Train می‌شود
FORCE_RETRAIN = True

# محدودیت‌های منطقی بازار
MAX_DAILY_CLIP_PCT = 0.12  # سقف کلی (۱۲٪)
MIN_DAILY_CLIP_PCT = 0.03  # حداقل محدودیت (۳٪)


def price_col():
    if PRICE_MODE not in ("avg", "min", "max"):
        raise ValueError("PRICE_MODE باید یکی از avg/min/max باشد")
    return PRICE_MODE


def ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        if c == "date":
            continue
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def fetch_data():
    print(" دریافت داده از سرور...")
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})

    page = s.get(URL_PAGE, timeout=25)
    page.raise_for_status()

    soup = BeautifulSoup(page.text, "html.parser")
    csrf = soup.find("meta", {"name": "csrf-token"})
    if not csrf or not csrf.get("content"):
        raise RuntimeError("❌ توکن CSRF یافت نشد")

    headers = {
        "X-CSRF-TOKEN": csrf["content"],
        "X-Requested-With": "XMLHttpRequest",
        "Referer": URL_PAGE,
    }

    res = s.post(URL_API, data={"id": PAYLOAD_ID}, headers=headers, timeout=25)
    res.raise_for_status()
    raw = res.json()

    with open(RAW_FILE, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=2)

    n = len(raw.get("perLastDaysYear", [])) if isinstance(raw, dict) else 0
    print(f" داده دریافت شد ({n} رکورد)")
    return raw


def raw_to_df(raw: dict) -> pd.DataFrame:
    records = raw.get("perLastDaysYear", [])
    rows = []

    def to_num(x):
        try:
            return float(x)
        except Exception:
            return np.nan

    for r in records:
        if not isinstance(r, dict) or "date" not in r:
            continue
        rows.append({
            "date": r.get("date"),
            "avg": to_num(r.get("avg")),
            "min": to_num(r.get("min")),
            "max": to_num(r.get("max")),
            "cnt": to_num(r.get("cnt")),
        })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "avg"]).copy()

    df["min"] = df["min"].fillna(df["avg"])
    df["max"] = df["max"].fillna(df["avg"])
    df["cnt"] = df["cnt"].fillna(0)

    df = df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)

    if FORCE_RIAL_TO_TOMAN:
        for c in ["avg", "min", "max"]:
            df[c] = df[c] / 10.0
        print(" تبدیل اجباری: ریال به تومان (÷10)")
    else:
        if not ASSUME_TOMAN:
            pass

    df = ensure_numeric(df).dropna(subset=["avg", "min", "max"]).copy()

    # sanity
    mask = df["min"] > df["max"]
    if mask.any():
        tmp = df.loc[mask, "min"].copy()
        df.loc[mask, "min"] = df.loc[mask, "max"]
        df.loc[mask, "max"] = tmp

    for c in ["avg", "min", "max"]:
        df = df[df[c] > 0]

    return df.reset_index(drop=True)


def load_existing():
    if not os.path.exists(DATA_FILE):
        return None
    try:
        df = pd.read_csv(DATA_FILE)
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = ensure_numeric(df)
        df = df.dropna(subset=["date", "avg"]).sort_values("date").drop_duplicates("date", keep="last")
        return df.reset_index(drop=True)
    except Exception:
        return None


def merge_and_save(new_df: pd.DataFrame):
    old_df = load_existing()
    if old_df is None:
        merged = new_df.copy()
        added = len(merged)
    else:
        before = set(old_df["date"].dt.strftime("%Y-%m-%d"))
        merged = pd.concat([old_df, new_df], ignore_index=True)
        merged = merged.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        after = set(merged["date"].dt.strftime("%Y-%m-%d"))
        added = len(after - before)

    merged.to_csv(DATA_FILE, index=False)
    print(f" ذخیره شد: {DATA_FILE} | رکورد کل: {len(merged)} | تاریخ‌های جدید: {added}")
    return merged, added


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().sort_values("date").reset_index(drop=True)
    df = ensure_numeric(df)

    p = price_col()
    df["price"] = df[p].astype(float)

    # دامنه روز
    df["range"] = df["max"] - df["min"]
    df["range_pct"] = df["range"] / df["price"].replace(0, np.nan)
    df["mid"] = (df["max"] + df["min"]) / 2.0
    df["skew"] = (df["price"] - df["mid"]) / df["price"].replace(0, np.nan)

    # تقویمی
    df["dow"] = df["date"].dt.dayofweek.astype(float)
    df["month"] = df["date"].dt.month.astype(float)
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int).astype(float)
    df["day"] = df["date"].dt.day.astype(float)

    # log-return
    df["log_p"] = np.log(df["price"].replace(0, np.nan))
    df["ret1"] = df["log_p"].diff(1)

    for l in [1, 2, 3, 7, 14, 21, 30]:
        df[f"lag_{l}"] = df["price"].shift(l)
        df[f"ret_lag_{l}"] = df["ret1"].shift(l)

    for w in [3, 7, 14, 21, 30]:
        df[f"ma_{w}"] = df["price"].shift(1).rolling(w).mean()
        df[f"std_{w}"] = df["price"].shift(1).rolling(w).std()
        df[f"volret_{w}"] = df["ret1"].shift(1).rolling(w).std()
        df[f"mom_{w}"] = df["price"] / df["price"].shift(w) - 1.0

    # هدف: log(price_next)   پایدارتر از price_next
    df["y_next_log"] = df["log_p"].shift(-1)

    # حذف ردیف‌های ناقص
    df = ensure_numeric(df).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    return df


def compute_dynamic_clip_pct(price_series: pd.Series) -> float:
    """حداکثر تغییر منطقی بر اساس نوسان ۳۰ روز اخیر (روی log-return)"""
    s = pd.to_numeric(price_series, errors="coerce").dropna().astype(float)
    if len(s) < 10:
        return 0.06  # پیش‌فرض
    rets = np.diff(np.log(s.values))
    vol = float(np.std(rets[-30:])) if len(rets) >= 5 else float(np.std(rets))
    # حدوداً 2.2σ
    pct = 2.2 * vol
    pct = float(np.clip(pct, MIN_DAILY_CLIP_PCT, MAX_DAILY_CLIP_PCT))
    return pct


def train_model(feat_df: pd.DataFrame):
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.metrics import mean_absolute_error

    try:
        from xgboost import XGBRegressor
        model = XGBRegressor(
            n_estimators=1400,
            max_depth=6,
            learning_rate=0.03,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.0,
            reg_lambda=1.0,
            random_state=42,
            objective="reg:squarederror",
        )
        model_name = "XGBRegressor"
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(
            max_depth=8,
            learning_rate=0.06,
            max_iter=900,
            random_state=42
        )
        model_name = "HistGradientBoostingRegressor"

    # X/y
    X = feat_df.drop(columns=["date", "y_next_log"]).copy()
    y = feat_df["y_next_log"].astype(float)

    X = X.apply(pd.to_numeric, errors="coerce").astype(float)
    X = X.replace([np.inf, -np.inf], np.nan).ffill().bfill()

    tscv = TimeSeriesSplit(n_splits=5)
    maes_price = []
    mapes_price = []

    # ارزیابی روی قیمت (نه log) برای فهم واقعی
    for tr, te in tscv.split(X):
        X_tr, X_te = X.iloc[tr], X.iloc[te]
        y_tr, y_te = y.iloc[tr], y.iloc[te]

        model.fit(X_tr, y_tr)
        pred_log = model.predict(X_te)

        true_price = np.exp(y_te.values)
        pred_price = np.exp(pred_log)

        mae = mean_absolute_error(true_price, pred_price)
        mape = float(np.mean(np.abs((true_price - pred_price) / true_price)) * 100)

        maes_price.append(mae)
        mapes_price.append(mape)

    mae_mean = float(np.mean(maes_price))
    mape_mean = float(np.mean(mapes_price))

    # train نهایی
    model.fit(X, y)

    import joblib
    joblib.dump(
        {
            "model": model,
            "model_name": model_name,
            "price_mode": PRICE_MODE,
            "feature_columns": list(X.columns),
            "trained_at": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
            "metrics": {"MAE_price": mae_mean, "MAPE_percent": mape_mean},
        },
        MODEL_FILE
    )

    print(f" مدل ذخیره شد: {MODEL_FILE} ({model_name}) | PRICE_MODE={PRICE_MODE}")
    print(f" ارزیابی (TimeSeriesSplit روی price): MAE={mae_mean:,.0f} | MAPE={mape_mean:.2f}%")
    return mae_mean, mape_mean


def load_model():
    import joblib
    if not os.path.exists(MODEL_FILE):
        return None
    try:
        return joblib.load(MODEL_FILE)
    except Exception:
        return None


def predict_tomorrow(latest_df: pd.DataFrame):
    bundle = load_model()
    if bundle is None:
        return None

    model = bundle["model"]
    cols = bundle["feature_columns"]

    feat_df = make_features(latest_df)
    if len(feat_df) == 0:
        return None

    last_feat = feat_df.iloc[-1]
    X_last = last_feat.drop(index=["date", "y_next_log"]).to_frame().T
    X_last = X_last.apply(pd.to_numeric, errors="coerce").astype(float)
    X_last = X_last.replace([np.inf, -np.inf], np.nan).ffill().bfill()
    X_last = X_last.reindex(columns=cols)

    pred_log = float(model.predict(X_last)[0])
    pred = float(np.exp(pred_log))

    #  محدودسازی منطقی بر اساس نوسان واقعی اخیر
    p = price_col()
    last_price = float(latest_df[p].iloc[-1])
    clip_pct = compute_dynamic_clip_pct(latest_df[p])

    lower = last_price * (1 - clip_pct)
    upper = last_price * (1 + clip_pct)
    pred_clipped = float(np.clip(pred, lower, upper))

    last_date = pd.to_datetime(latest_df["date"].iloc[-1])
    tomorrow = last_date + timedelta(days=1)

    return {
        "tomorrow_date": tomorrow.strftime("%Y-%m-%d"),
        "last_date": last_date.strftime("%Y-%m-%d"),
        "last_price": last_price,
        "pred_raw": pred,
        "pred": pred_clipped,
        "clip_pct": clip_pct,
        "metrics": bundle.get("metrics", {}),
        "model_name": bundle.get("model_name", "unknown"),
        "price_mode": bundle.get("price_mode", PRICE_MODE),
    }


if __name__ == "__main__":
    raw = fetch_data()
    new_df = raw_to_df(raw)
    merged_df, added = merge_and_save(new_df)

    last = merged_df.iloc[-1]
    print(f" DEBUG آخرین رکورد: date={last['date'].date()} | avg={int(last['avg']):,} | min={int(last['min']):,} | max={int(last['max']):,}")

    feat_df = make_features(merged_df)
    feat_df.to_csv(FEATURES_FILE, index=False)
    print(f" فیچرها ذخیره شد: {FEATURES_FILE} | تعداد: {len(feat_df)}")

    model_exists = os.path.exists(MODEL_FILE)
    if FORCE_RETRAIN or (not model_exists) or (added > 0):
        print(" آموزش/بروزرسانی مدل...")
        train_model(feat_df)
    else:
        print(" دیتای جدید نبود؛ مدل فعلی حفظ شد.")

    out = predict_tomorrow(merged_df)
    if out:
        diff = out["pred"] - out["last_price"]
        pct = abs(diff) / out["last_price"] * 100 if out["last_price"] else 0
        trend = " صعودی" if diff > 0 else " نزولی" if diff < 0 else "⏺ خنثی"

        print("\n" + "=" * 60)
        print(" پیش‌بینی قیمت فردا (مدل ذخیره‌شده + محدودیت منطقی)")
        print("=" * 60)
        print(f" PRICE_MODE: {out['price_mode']}")
        print(f" آخرین داده: {out['last_date']}")
        print(f" قیمت امروز: {out['last_price']:,.0f} تومان")
        print(f" پیش‌بینی خام مدل: {out['pred_raw']:,.0f} تومان")
        print(f" محدودیت منطقی: ±{out['clip_pct']*100:.1f}%")
        print(f" پیش‌بینی نهایی: {out['pred']:,.0f} تومان")
        print(f" تغییرات: {trend} ({diff:+,.0f} تومان | {pct:.2f}%)")
        print(f" مدل: {out['model_name']}")
        if out["metrics"]:
            print(f" MAE: {out['metrics'].get('MAE_price', 0):,.0f} | MAPE: {out['metrics'].get('MAPE_percent', 0):.2f}%")
        print("=" * 60)

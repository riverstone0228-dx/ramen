#!/usr/bin/env python3
"""
ラーメン3店舗の売上シミュレーション
- 天気 (weather.csv) と Google トレンド (google_trends.csv) に緩やかに連動
- 出力: dim_store.csv / dim_product.csv / fact_sales.csv
期間: 2026-06-01 〜 2026-07-31
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20260601
BASE = Path(__file__).resolve().parent
OUT = BASE
WEATHER_PATH = BASE / "weather.csv"
TRENDS_PATH = BASE / "google_trends.csv"

rng = np.random.default_rng(SEED)

# ---------------------------------------------------------------------------
# マスタ
# ---------------------------------------------------------------------------

STORES = [
    {
        "店舗番号": "S001",
        "店舗名": "麺屋 蒼空 新宿本店",
        "簡易住所": "東京都新宿区歌舞伎町",
        "営業時間": "11:00-23:00",
        "店舗面積": 42,  # ㎡ / カウンタ10 + テーブル席20 前後
        "area": "新宿",
        "base_covers": 105,  # 1日ベース客数（組ではなく人数）
        "weekend_boost": 1.18,
        "price_tier": 1.05,  # やや都会価格
    },
    {
        "店舗番号": "S002",
        "店舗名": "麺屋 蒼空 渋谷センター街店",
        "簡易住所": "東京都渋谷区宇田川町",
        "営業時間": "11:00-23:30",
        "店舗面積": 38,
        "area": "渋谷",
        "base_covers": 95,
        "weekend_boost": 1.22,
        "price_tier": 1.03,
    },
    {
        "店舗番号": "S003",
        "店舗名": "麺屋 蒼空 吉祥寺駅前店",
        "簡易住所": "東京都武蔵野市吉祥寺南町",
        "営業時間": "11:00-22:30",
        "店舗面積": 48,
        "area": "吉祥寺",
        "base_covers": 78,
        "weekend_boost": 1.12,
        "price_tier": 1.00,
    },
]

# 税率なし・税込イメージの売価。原価率おおよそ28–35%
PRODUCTS = [
    # ラーメン x5
    {"品番": "R01", "商品名": "特製醤油ラーメン", "商品カテゴリー": "ラーメン", "原価": 280, "売価": 980, "weight": 0.28},
    {"品番": "R02", "商品名": "濃厚豚骨ラーメン", "商品カテゴリー": "ラーメン", "原価": 320, "売価": 1050, "weight": 0.22},
    {"品番": "R03", "商品名": "鶏清湯ラーメン", "商品カテゴリー": "ラーメン", "原価": 300, "売価": 1000, "weight": 0.18},
    {"品番": "R04", "商品名": "辛味噌ラーメン", "商品カテゴリー": "ラーメン", "原価": 310, "売価": 1080, "weight": 0.17},
    {"品番": "R05", "商品名": "つけ麺（特盛）", "商品カテゴリー": "ラーメン", "原価": 360, "売価": 1180, "weight": 0.15},
    # トッピング x4
    {"品番": "T01", "商品名": "味玉", "商品カテゴリー": "トッピング", "原価": 40, "売価": 150, "weight": 0.35},
    {"品番": "T02", "商品名": "チャーシュー", "商品カテゴリー": "トッピング", "原価": 90, "売価": 280, "weight": 0.28},
    {"品番": "T03", "商品名": "海苔増し", "商品カテゴリー": "トッピング", "原価": 25, "売価": 100, "weight": 0.20},
    {"品番": "T04", "商品名": "メンマ", "商品カテゴリー": "トッピング", "原価": 35, "売価": 150, "weight": 0.17},
    # サイド x4
    {"品番": "S01", "商品名": "半チャーハン", "商品カテゴリー": "サイド", "原価": 120, "売価": 450, "weight": 0.32},
    {"品番": "S02", "商品名": "餃子（5個）", "商品カテゴリー": "サイド", "原価": 140, "売価": 420, "weight": 0.30},
    {"品番": "S03", "商品名": "枝豆", "商品カテゴリー": "サイド", "原価": 60, "売価": 280, "weight": 0.20},
    {"品番": "S04", "商品名": "瓶ビール", "商品カテゴリー": "サイド", "原価": 180, "売価": 550, "weight": 0.18},
]

# 営業時間内の時間帯ウェイト（来店強度）
# ランチ 11-14 / アイドル / ディナー 18-22
HOURLY_WEIGHT = {
    11: 1.35,
    12: 1.80,
    13: 1.45,
    14: 0.85,
    15: 0.55,
    16: 0.50,
    17: 0.75,
    18: 1.40,
    19: 1.75,
    20: 1.55,
    21: 1.20,
    22: 0.70,
}


def wmo_ramen_effect(label: str, precip: float) -> float:
    """天気が来店に与える緩やかな効果。強い雨は減、小雨〜曇りは微増。"""
    if precip >= 40 or "雨（強）" in label or "雷" in label:
        return 0.82
    if precip >= 15 or "雨（中）" in label:
        return 0.90
    if precip >= 3 or "雨（弱）" in label or "霧雨" in label:
        return 1.06  # 小雨のラーメン欲
    if "快晴" in label or "晴れ" in label:
        return 0.97  # 夏の快晴は冷やし麺以外のラーメンは少し弱め
    return 1.00


def temp_ramen_effect(temp_mean: float) -> float:
    """涼しめがプラス、猛暑はマイナス（緩め）。"""
    if temp_mean <= 18:
        return 1.10
    if temp_mean <= 22:
        return 1.05
    if temp_mean <= 26:
        return 1.00
    if temp_mean <= 29:
        return 0.94
    return 0.88


def trend_effect(interest_resid: float, area_std: float = 8.0) -> float:
    """
    曜日を除いた関心度残差が来店に与える弱いプラス効果。
    synthetic トレンドは週末と強く共変動するため、生の interest を使うと
    曜日効果と二重計上され相関が過大になる。
    """
    z = interest_resid / max(area_std, 1.0)
    return float(np.clip(1.0 + 0.04 * z, 0.93, 1.08))


def dow_effect(dt: pd.Timestamp) -> float:
    # Mon=0 ... Sun=6
    return {
        0: 0.92,
        1: 0.95,
        2: 0.97,
        3: 1.00,
        4: 1.08,
        5: 1.18,
        6: 1.12,
    }[int(dt.dayofweek)]


def build_masters() -> tuple[pd.DataFrame, pd.DataFrame]:
    store_rows = []
    for s in STORES:
        store_rows.append(
            {
                "店舗番号": s["店舗番号"],
                "店舗名": s["店舗名"],
                "簡易住所": s["簡易住所"],
                "営業時間": s["営業時間"],
                "店舗面積": s["店舗面積"],
            }
        )
    dim_store = pd.DataFrame(store_rows)

    product_rows = []
    for p in PRODUCTS:
        product_rows.append(
            {
                "品番": p["品番"],
                "商品名": p["商品名"],
                "商品カテゴリー": p["商品カテゴリー"],
                "原価": p["原価"],
                "商品写真URL": f"https://picsum.photos/seed/{p['品番']}/400/300",
            }
        )
    dim_product = pd.DataFrame(product_rows)
    return dim_store, dim_product


def expected_daily_covers(
    store: dict,
    day: pd.Timestamp,
    wrow: pd.Series,
    interest_resid: float,
    area_std: float,
) -> float:
    base = store["base_covers"]
    if day.dayofweek >= 5:
        base *= store["weekend_boost"]
    base *= dow_effect(day)
    base *= wmo_ramen_effect(str(wrow["weather_label"]), float(wrow["precipitation_mm"]))
    base *= temp_ramen_effect(float(wrow["temp_mean_c"]))
    base *= trend_effect(interest_resid, area_std)
    # 個別要因（イベント・近所工事など）
    base *= float(rng.normal(1.0, 0.09))
    if rng.random() < 0.06:
        base *= float(rng.uniform(1.12, 1.28))
    if rng.random() < 0.05:
        base *= float(rng.uniform(0.78, 0.90))
    cap = 30 * 0.85 * 5.2
    if store["area"] == "新宿":
        cap = 30 * 0.90 * 5.5
    elif store["area"] == "吉祥寺":
        cap = 32 * 0.80 * 4.8
    return float(np.clip(base, 35, cap))


def sample_party_sizes(n_people: int) -> list[int]:
    """人数を組人数に分割（1–4人中心）。"""
    parties = []
    left = n_people
    while left > 0:
        if left == 1:
            size = 1
        else:
            size = int(rng.choice([1, 1, 1, 2, 2, 2, 2, 3, 3, 4], p=None))
            size = min(size, left)
        parties.append(size)
        left -= size
    return parties


def allocate_hours(n_people: int, is_weekend: bool) -> dict[int, int]:
    """時間帯へ人数を配布。"""
    hours = list(HOURLY_WEIGHT.keys())
    weights = np.array([HOURLY_WEIGHT[h] for h in hours], dtype=float)
    if is_weekend:
        # 週末はランチやや弱・夜強め、昼過ぎも少し
        adj = {11: 0.9, 12: 0.95, 13: 1.05, 14: 1.1, 15: 1.15, 18: 1.05, 19: 1.1, 20: 1.15}
        weights = np.array([HOURLY_WEIGHT[h] * adj.get(h, 1.0) for h in hours])
    weights = weights / weights.sum()
    # 多項分布で割当（人数）
    counts = rng.multinomial(n_people, weights)
    return {h: int(c) for h, c in zip(hours, counts) if c > 0}


def pick_products_for_guest(price_tier: float, hour: int) -> list[tuple[dict, int, int]]:
    """
    1人分の注文行: ラーメン1 + トッピング0-2 + サイド0-1
    戻り: (product, qty, unit_price)
    """
    ramens = [p for p in PRODUCTS if p["商品カテゴリー"] == "ラーメン"]
    tops = [p for p in PRODUCTS if p["商品カテゴリー"] == "トッピング"]
    sides = [p for p in PRODUCTS if p["商品カテゴリー"] == "サイド"]

    r_w = np.array([p["weight"] for p in ramens], dtype=float)
    r_w /= r_w.sum()
    ramen = ramens[int(rng.choice(len(ramens), p=r_w))]

    lines = []
    unit = int(round(ramen["売価"] * price_tier / 10) * 10)
    lines.append((ramen, 1, unit))

    # トッピング
    n_top = int(rng.choice([0, 1, 2], p=[0.28, 0.55, 0.17]))
    if n_top > 0:
        t_w = np.array([p["weight"] for p in tops], dtype=float)
        t_w /= t_w.sum()
        chosen = rng.choice(len(tops), size=n_top, replace=False, p=t_w)
        for idx in np.atleast_1d(chosen):
            t = tops[int(idx)]
            u = int(round(t["売価"] * price_tier / 10) * 10)
            lines.append((t, 1, u))

    # サイド（夜・週末寄り）
    side_p = 0.22 if hour < 17 else 0.38
    if hour >= 18:
        # ビールは夜だけ確率アップ
        pass
    if rng.random() < side_p:
        s_w = np.array([p["weight"] for p in sides], dtype=float)
        # 昼はビール弱める
        if hour < 16:
            s_w = np.array([p["weight"] * (0.15 if p["品番"] == "S04" else 1.0) for p in sides])
        s_w /= s_w.sum()
        s = sides[int(rng.choice(len(sides), p=s_w))]
        u = int(round(s["売価"] * price_tier / 10) * 10)
        lines.append((s, 1, u))

    return lines


def simulate_sales(weather: pd.DataFrame, trends: pd.DataFrame) -> pd.DataFrame:
    weather = weather.copy()
    trends = trends.copy()
    weather["date"] = pd.to_datetime(weather["date"]).dt.normalize()
    trends["date"] = pd.to_datetime(trends["date"]).dt.normalize()

    area_std = trends.groupby("area")["interest"].std().to_dict()

    # エリア×曜日平均を引いた残差 → 純粋な「話題度」シグナル
    tr = trends.copy()
    tr["dow"] = tr["date"].dt.dayofweek
    tr["interest_dow_mean"] = tr.groupby(["area", "dow"])["interest"].transform("mean")
    tr["interest_resid"] = tr["interest"] - tr["interest_dow_mean"]
    resid_map = tr.set_index(["date", "area"])["interest_resid"]

    sales_rows = []

    for store in STORES:
        area = store["area"]
        sid = store["店舗番号"]
        w_area = weather[weather["area"] == area].sort_values("date")
        t_area = trends[trends["area"] == area].set_index("date")["interest"]

        for _, wrow in w_area.iterrows():
            day = wrow["date"]
            try:
                interest_resid = float(resid_map.loc[(day, area)])
            except KeyError:
                interest_resid = 0.0
            exp = expected_daily_covers(
                store,
                day,
                wrow,
                interest_resid,
                area_std.get(area, 8.0),
            )
            # 人数に離散化 + ごく小さなノイズ
            n_people = int(round(exp + rng.normal(0, 4)))
            n_people = int(np.clip(n_people, 30, 160))

            by_hour = allocate_hours(n_people, is_weekend=day.dayofweek >= 5)
            order_seq = 0

            for hour, people_in_hour in by_hour.items():
                parties = sample_party_sizes(people_in_hour)
                n_parties = len(parties)
                # 時間帯内で伝票時刻をだいたい昇順にばらす
                base_minutes = sorted(rng.integers(0, 60, size=n_parties).tolist())
                for pi, party_size in enumerate(parties):
                    order_seq += 1
                    order_no = f"{sid}-{day.strftime('%Y%m%d')}-{order_seq:04d}"
                    minute = int(base_minutes[pi])
                    second = int(rng.integers(0, 60))
                    # 閉店時刻寄せ: 吉祥寺は22:30まで
                    if store["area"] == "吉祥寺" and hour == 22 and minute > 25:
                        minute = int(rng.integers(0, 20))
                    if store["area"] == "渋谷" and hour == 22 and minute > 50:
                        minute = int(rng.integers(0, 40))
                    odt = datetime.combine(day.date(), dtime(hour, minute, second))

                    # 会計は人数分まとめて1伝票
                    for _ in range(party_size):
                        for prod, qty, unit in pick_products_for_guest(store["price_tier"], hour):
                            # ごく稀にラーメン2玉
                            if prod["商品カテゴリー"] == "ラーメン" and rng.random() < 0.04:
                                qty = 2
                            sales_rows.append(
                                {
                                    "店舗番号": sid,
                                    "注文日時": odt.strftime("%Y-%m-%d %H:%M:%S"),
                                    "注文番号": order_no,
                                    "品番": prod["品番"],
                                    "商品名": prod["商品名"],
                                    "個数": qty,
                                    "売上": unit * qty,
                                }
                            )

    return pd.DataFrame(sales_rows)


def write_daily_diag(sales: pd.DataFrame, weather: pd.DataFrame, trends: pd.DataFrame) -> pd.DataFrame:
    """相関チェック用の日次サマリ（任意の診断CSV）。"""
    s = sales.copy()
    s["date"] = pd.to_datetime(s["注文日時"]).dt.normalize()
    store_area = {x["店舗番号"]: x["area"] for x in STORES}
    s["area"] = s["店舗番号"].map(store_area)

    daily = (
        s.groupby(["date", "area", "店舗番号"], as_index=False)
        .agg(
            売上合計=("売上", "sum"),
            伝票数=("注文番号", "nunique"),
            明細行数=("品番", "count"),
        )
    )
    # 客数近似 = ラーメン本数
    ramen_codes = {p["品番"] for p in PRODUCTS if p["商品カテゴリー"] == "ラーメン"}
    r = s[s["品番"].isin(ramen_codes)].groupby(["date", "area"], as_index=False).agg(客数近似=("個数", "sum"))
    daily = daily.merge(r, on=["date", "area"], how="left")

    w = weather.copy()
    w["date"] = pd.to_datetime(w["date"]).dt.normalize()
    t = trends.copy()
    t["date"] = pd.to_datetime(t["date"]).dt.normalize()

    daily = daily.merge(
        w[["date", "area", "temp_mean_c", "precipitation_mm", "weather_label"]],
        on=["date", "area"],
        how="left",
    )
    daily = daily.merge(t[["date", "area", "interest"]], on=["date", "area"], how="left")
    return daily


def main() -> None:
    weather = pd.read_csv(WEATHER_PATH)
    trends = pd.read_csv(TRENDS_PATH)

    dim_store, dim_product = build_masters()
    fact_sales = simulate_sales(weather, trends)
    daily = write_daily_diag(fact_sales, weather, trends)

    # 並び
    fact_sales = fact_sales.sort_values(["注文日時", "注文番号", "品番"]).reset_index(drop=True)

    paths = {
        "dim_store": OUT / "dim_store.csv",
        "dim_product": OUT / "dim_product.csv",
        "fact_sales": OUT / "fact_sales.csv",
        "daily_summary_for_check": OUT / "daily_summary_for_check.csv",
    }
    dim_store.to_csv(paths["dim_store"], index=False, encoding="utf-8-sig")
    dim_product.to_csv(paths["dim_product"], index=False, encoding="utf-8-sig")
    fact_sales.to_csv(paths["fact_sales"], index=False, encoding="utf-8-sig")
    daily.to_csv(paths["daily_summary_for_check"], index=False, encoding="utf-8-sig")

    # レポート
    print("=== 出力 ===")
    for k, p in paths.items():
        print(f"  {k}: {p}  rows={sum(1 for _ in open(p, encoding='utf-8-sig')) - 1}")

    print("\n=== 売上サマリ ===")
    print(f"明細行数: {len(fact_sales):,}")
    print(f"伝票数: {fact_sales['注文番号'].nunique():,}")
    print(f"売上合計: ¥{fact_sales['売上'].sum():,}")
    print(fact_sales.groupby("店舗番号")["売上"].sum())

    print("\n=== 相関（日次・エリア） interest / precip / temp vs 売上合計 ===")
    for col in ["interest", "precipitation_mm", "temp_mean_c"]:
        c = daily[["売上合計", col]].corr().iloc[0, 1]
        print(f"  corr(売上合計, {col}) = {c:.3f}")
    c2 = daily[["客数近似", "interest"]].corr().iloc[0, 1]
    print(f"  corr(客数近似, interest) = {c2:.3f}")

    print("\n=== 店舗×平均日次 ===")
    g = daily.groupby("店舗番号").agg(
        平均売上=("売上合計", "mean"),
        平均客数=("客数近似", "mean"),
        平均伝票=("伝票数", "mean"),
    )
    print(g.round(1))


if __name__ == "__main__":
    main()

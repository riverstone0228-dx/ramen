# Databricks notebook source
# MAGIC %md
# MAGIC # ラーメンデモ用 外部データ取得
# MAGIC
# MAGIC | # | データ | 期間 | 保存先 |
# MAGIC |---|--------|------|--------|
# MAGIC | 1 | Google トレンド（関心度 0–100） | 2026-06-01 〜 2026-07-31（日次） | `workspace.ramen_bronze.google_trend` |
# MAGIC | 2 | 天気・気温・降水量 | 同期間・日次 | `workspace.ramen_bronze.weather` |
# MAGIC
# MAGIC ## キーワード / エリア
# MAGIC - トレンド: `ラーメン 新宿` / `ラーメン 渋谷` / `ラーメン 吉祥寺`
# MAGIC - 天気: 新宿・渋谷・吉祥寺（近似緯度経度）
# MAGIC
# MAGIC ## データソース
# MAGIC | データ | API | 備考 |
# MAGIC |--------|-----|------|
# MAGIC | Google Trends | [pytrends](https://pypi.org/project/pytrends/) | 値は**相対関心度**（検索回数の絶対値ではない）。429 やブロック時は **デモ用合成データ** にフォールバック |
# MAGIC | 天気 | [Open-Meteo Historical API](https://open-meteo.com/en/docs/historical-weather-api) | 無料・APIキー不要。アーカイブ（ERA5 等） |
# MAGIC
# MAGIC > **注**: 「相関値」ではなく Google Trends の **日次 interest（関心度）** を保存します。売上との相関は別ノートで分析してください。

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. ライブラリ

# COMMAND ----------

# MAGIC %pip install pytrends requests -q

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. パラメータ

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace", "Catalog")
dbutils.widgets.text("schema", "ramen_bronze", "Schema")
dbutils.widgets.text("start_date", "2026-06-01", "Start date (YYYY-MM-DD)")
dbutils.widgets.text("end_date", "2026-07-31", "End date (YYYY-MM-DD)")
dbutils.widgets.dropdown(
    "google_mode",
    "auto",
    ["auto", "api", "synthetic"],
    "Google Trends mode",
)
# auto: まず API、失敗したら合成
# api: API のみ（失敗で止める）
# synthetic: 合成のみ（デモ再現用）

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
start_date = dbutils.widgets.get("start_date")
end_date = dbutils.widgets.get("end_date")
google_mode = dbutils.widgets.get("google_mode")

GOOGLE_TABLE = f"{catalog}.{schema}.google_trend"
WEATHER_TABLE = f"{catalog}.{schema}.weather"

KEYWORDS = [
    {"keyword": "ラーメン 新宿", "area": "新宿"},
    {"keyword": "ラーメン 渋谷", "area": "渋谷"},
    {"keyword": "ラーメン 吉祥寺", "area": "吉祥寺"},
]

# エリア代表点（Open-Meteo 用）
LOCATIONS = [
    {"area": "新宿", "lat": 35.6938, "lon": 139.7034},
    {"area": "渋谷", "lat": 35.6595, "lon": 139.7004},
    {"area": "吉祥寺", "lat": 35.7032, "lon": 139.5797},
]

print(f"period={start_date} .. {end_date}")
print(f"google_mode={google_mode}")
print(f"tables: {GOOGLE_TABLE} / {WEATHER_TABLE}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. スキーマ作成

# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
print(f"schema ready: {catalog}.{schema}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Google トレンド取得
# MAGIC
# MAGIC - `pytrends` の `interest_over_time` は指定タイムフレーム内の **相対値（0–100）**
# MAGIC - キーワードは **1語ずつ** 取得（複数同時だと相対比較で歪むため）
# MAGIC - Google は 429 や Databricks IP ブロックが起きやすい → `auto` で合成にフォールバック

# COMMAND ----------

from datetime import datetime, timedelta
import time
import numpy as np
import pandas as pd
import requests
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
    TimestampType,
)

# WMO weather code → 簡易ラベル（Open-Meteo の weather_code）
WMO_LABELS = {
    0: "快晴",
    1: "ほぼ晴れ",
    2: "一部曇り",
    3: "曇り",
    45: "霧",
    48: "着氷性の霧",
    51: "霧雨（弱）",
    53: "霧雨（中）",
    55: "霧雨（強）",
    61: "雨（弱）",
    63: "雨（中）",
    65: "雨（強）",
    71: "雪（弱）",
    73: "雪（中）",
    75: "雪（強）",
    80: "にわか雨（弱）",
    81: "にわか雨（中）",
    82: "にわか雨（強）",
    95: "雷雨",
    96: "雷雨（弱い雹）",
    99: "雷雨（強い雹）",
}


def date_range(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="D")


def synthetic_google_trends(
    keywords: list, start: str, end: str, seed: int = 42
) -> pd.DataFrame:
    """デモ再現用: 曜日・週末・梅雨っぽい揺らぎを入れた関心度。"""
    rng = np.random.default_rng(seed)
    dates = date_range(start, end)
    base = {
        "ラーメン 新宿": 62.0,
        "ラーメン 渋谷": 58.0,
        "ラーメン 吉祥寺": 48.0,
    }
    rows = []
    for kw_meta in keywords:
        kw = kw_meta["keyword"]
        area = kw_meta["area"]
        level = base.get(kw, 50.0)
        for i, d in enumerate(dates):
            # 金土日はやや高い / 猛暑日の連想で夏中旬に山
            dow_boost = {4: 8, 5: 14, 6: 12}.get(d.dayofweek, 0)
            seasonal = 6 * np.sin(2 * np.pi * i / 30)
            noise = float(rng.normal(0, 4))
            interest = level + dow_boost + seasonal + noise
            interest = int(np.clip(round(interest), 0, 100))
            rows.append(
                {
                    "date": d.date(),
                    "keyword": kw,
                    "area": area,
                    "interest": interest,
                    "source": "synthetic_demo",
                    "geo": "JP",
                }
            )
    return pd.DataFrame(rows)


def fetch_google_trends_api(
    keywords: list, start: str, end: str, sleep_sec: float = 2.0
) -> pd.DataFrame:
    from pytrends.request import TrendReq

    pt = TrendReq(hl="ja-JP", tz=540, retries=2, backoff_factor=0.4)
    timeframe = f"{start} {end}"
    frames = []

    for kw_meta in keywords:
        kw = kw_meta["keyword"]
        area = kw_meta["area"]
        print(f"[Google Trends] fetch: {kw!r} timeframe={timeframe}")
        pt.build_payload([kw], cat=0, timeframe=timeframe, geo="JP", gprop="")
        iot = pt.interest_over_time()
        if iot is None or iot.empty:
            raise RuntimeError(f"empty interest_over_time for {kw}")

        tmp = iot.reset_index().rename(columns={"date": "date", kw: "interest"})
        # isPartial 列がある場合は落とす
        if "isPartial" in tmp.columns:
            tmp = tmp.drop(columns=["isPartial"])
        tmp["date"] = pd.to_datetime(tmp["date"]).dt.date
        tmp["keyword"] = kw
        tmp["area"] = area
        tmp["source"] = "pytrends"
        tmp["geo"] = "JP"
        tmp["interest"] = tmp["interest"].astype(int)
        frames.append(tmp[["date", "keyword", "area", "interest", "source", "geo"]])
        time.sleep(sleep_sec)

    return pd.concat(frames, ignore_index=True)


def load_google_trends(
    mode: str, keywords: list, start: str, end: str
) -> pd.DataFrame:
    if mode == "synthetic":
        print("Google Trends: synthetic_demo only")
        return synthetic_google_trends(keywords, start, end)

    if mode == "api":
        return fetch_google_trends_api(keywords, start, end)

    # auto
    try:
        df = fetch_google_trends_api(keywords, start, end)
        print(f"Google Trends API OK: rows={len(df)}")
        return df
    except Exception as e:
        print(f"Google Trends API failed ({type(e).__name__}: {e})")
        print("→ falling back to synthetic_demo")
        return synthetic_google_trends(keywords, start, end)


pdf_trends = load_google_trends(google_mode, KEYWORDS, start_date, end_date)
print(pdf_trends.head(10))
print(
    f"google_trend rows={len(pdf_trends)}, "
    f"range={pdf_trends['date'].min()}..{pdf_trends['date'].max()}, "
    f"source={pdf_trends['source'].unique().tolist()}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. 天気・気温・降水量（Open-Meteo）

# COMMAND ----------


def fetch_weather_open_meteo(
    locations: list, start: str, end: str, timeout: int = 60
) -> pd.DataFrame:
    url = "https://archive-api.open-meteo.com/v1/archive"
    rows = []

    for loc in locations:
        area, lat, lon = loc["area"], loc["lat"], loc["lon"]
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "daily": ",".join(
                [
                    "weather_code",
                    "temperature_2m_mean",
                    "temperature_2m_max",
                    "temperature_2m_min",
                    "precipitation_sum",
                ]
            ),
            "timezone": "Asia/Tokyo",
        }
        print(f"[Open-Meteo] {area} lat={lat}, lon={lon}")
        r = requests.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        payload = r.json()
        daily = payload.get("daily") or {}
        times = daily.get("time") or []
        if not times:
            raise RuntimeError(f"no daily data for {area}: {payload}")

        for i, t in enumerate(times):
            code = daily["weather_code"][i]
            code_i = int(code) if code is not None else None
            rows.append(
                {
                    "date": datetime.strptime(t, "%Y-%m-%d").date(),
                    "area": area,
                    "latitude": float(payload.get("latitude", lat)),
                    "longitude": float(payload.get("longitude", lon)),
                    "temp_mean_c": daily["temperature_2m_mean"][i],
                    "temp_max_c": daily["temperature_2m_max"][i],
                    "temp_min_c": daily["temperature_2m_min"][i],
                    "precipitation_mm": daily["precipitation_sum"][i],
                    "weather_code": code_i,
                    "weather_label": WMO_LABELS.get(code_i, f"code_{code_i}"),
                    "source": "open-meteo_archive",
                    "timezone": "Asia/Tokyo",
                }
            )
        time.sleep(0.3)

    return pd.DataFrame(rows)


pdf_weather = fetch_weather_open_meteo(LOCATIONS, start_date, end_date)
print(pdf_weather.head(10))
print(
    f"weather rows={len(pdf_weather)}, "
    f"range={pdf_weather['date'].min()}..{pdf_weather['date'].max()}"
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Spark 変換 & テーブル保存

# COMMAND ----------

ingested_at = datetime.utcnow()

pdf_trends = pdf_trends.copy()
pdf_trends["ingested_at"] = ingested_at

pdf_weather = pdf_weather.copy()
pdf_weather["ingested_at"] = ingested_at

trend_schema = StructType(
    [
        StructField("date", DateType(), False),
        StructField("keyword", StringType(), False),
        StructField("area", StringType(), False),
        StructField("interest", IntegerType(), False),
        StructField("source", StringType(), True),
        StructField("geo", StringType(), True),
        StructField("ingested_at", TimestampType(), True),
    ]
)

weather_schema = StructType(
    [
        StructField("date", DateType(), False),
        StructField("area", StringType(), False),
        StructField("latitude", DoubleType(), True),
        StructField("longitude", DoubleType(), True),
        StructField("temp_mean_c", DoubleType(), True),
        StructField("temp_max_c", DoubleType(), True),
        StructField("temp_min_c", DoubleType(), True),
        StructField("precipitation_mm", DoubleType(), True),
        StructField("weather_code", IntegerType(), True),
        StructField("weather_label", StringType(), True),
        StructField("source", StringType(), True),
        StructField("timezone", StringType(), True),
        StructField("ingested_at", TimestampType(), True),
    ]
)

sdf_trends = spark.createDataFrame(pdf_trends, schema=trend_schema)
sdf_weather = spark.createDataFrame(pdf_weather, schema=weather_schema)

(
    sdf_trends.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(GOOGLE_TABLE)
)
(
    sdf_weather.write.format("delta")
    .mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable(WEATHER_TABLE)
)

print(f"saved: {GOOGLE_TABLE} rows={sdf_trends.count()}")
print(f"saved: {WEATHER_TABLE} rows={sdf_weather.count()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. 確認クエリ

# COMMAND ----------

spark.sql(f"SELECT * FROM {GOOGLE_TABLE} ORDER BY date, area LIMIT 30").display()

# COMMAND ----------

spark.sql(
    f"""
SELECT area, COUNT(*) AS days,
       ROUND(AVG(interest), 1) AS avg_interest,
       MIN(interest) AS min_interest,
       MAX(interest) AS max_interest,
       FIRST(source) AS source
FROM {GOOGLE_TABLE}
GROUP BY area
ORDER BY area
"""
).display()

# COMMAND ----------

spark.sql(f"SELECT * FROM {WEATHER_TABLE} ORDER BY date, area LIMIT 30").display()

# COMMAND ----------

spark.sql(
    f"""
SELECT area, COUNT(*) AS days,
       ROUND(AVG(temp_mean_c), 1) AS avg_temp,
       ROUND(SUM(precipitation_mm), 1) AS total_precip_mm,
       FIRST(source) AS source
FROM {WEATHER_TABLE}
GROUP BY area
ORDER BY area
"""
).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.（任意）結合プレビュー — 後続の売上相関用

# COMMAND ----------

spark.sql(
    f"""
SELECT
  g.date,
  g.area,
  g.keyword,
  g.interest AS google_interest,
  w.temp_mean_c,
  w.precipitation_mm,
  w.weather_label
FROM {GOOGLE_TABLE} g
JOIN {WEATHER_TABLE} w
  ON g.date = w.date AND g.area = w.area
ORDER BY g.date, g.area
LIMIT 40
"""
).display()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 補足
# MAGIC
# MAGIC ### Google Trends
# MAGIC - `interest` は対象期間内の相対スケール（0–100）。他キーワードとの絶対比較には向かない場合あり
# MAGIC - Databricks から 429 が出やすい → ウィジェット `google_mode=auto`（既定）で合成にフォールバック
# MAGIC - 本番デモで毎回同じ値が欲しい → `google_mode=synthetic`
# MAGIC - 実データを強制 → `google_mode=api`（失敗時はセルが止まる）
# MAGIC
# MAGIC ### 天気
# MAGIC - Open-Meteo Archive（緯度経度・日次集計）。エリアは代表座標の近似
# MAGIC - 近接エリア（新宿・渋谷）は気温が近いのは正常
# MAGIC
# MAGIC ### 期待行数
# MAGIC - トレンド: 3 keywords × 61 days ≒ **183 行**（6月30日 + 7月31日）
# MAGIC - 天気: 3 areas × 61 days ≒ **183 行**

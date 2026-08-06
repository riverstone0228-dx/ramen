# 麺屋 蒼空 — デモデータ & 商品画像

Databricks / レポート用のラーメン3店舗デモデータです。

**Repository:** [riverstone0228-dx/ramen](https://github.com/riverstone0228-dx/ramen)

## 商品画像（レポート用 URL）

200×200 PNG。公開 raw URL です。

| 品番 | 商品名 | 画像 |
|------|--------|------|
| R01 | 特製醤油ラーメン | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/R01.png |
| R02 | 濃厚豚骨ラーメン | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/R02.png |
| R03 | 鶏清湯ラーメン | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/R03.png |
| R04 | 辛味噌ラーメン | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/R04.png |
| R05 | つけ麺（特盛） | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/R05.png |
| T01 | 味玉 | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/T01.png |
| T02 | チャーシュー | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/T02.png |
| T03 | 海苔増し | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/T03.png |
| T04 | メンマ | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/T04.png |
| S01 | 半チャーハン | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/S01.png |
| S02 | 餃子（5個） | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/S02.png |
| S03 | 枝豆 | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/S03.png |
| S04 | 瓶ビール | https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/S04.png |

Markdown 例:

```markdown
![特製醤油ラーメン](https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/R01.png)
```

HTML 例:

```html
<img src="https://raw.githubusercontent.com/riverstone0228-dx/ramen/main/product_images/R01.png" width="200" height="200" alt="特製醤油ラーメン" />
```

## データ CSV

| ファイル | 内容 |
|----------|------|
| `dim_store.csv` | 店舗マスタ（新宿・渋谷・吉祥寺） |
| `dim_product.csv` | 商品マスタ（写真URL付き） |
| `fact_sales.csv` | 売上明細（2026-06-01 〜 2026-07-31） |
| `weather.csv` | エリア別天気 |
| `google_trends.csv` | Google トレンド近似 |
| `daily_summary_for_check.csv` | 日次サマリ（相関確認用） |

## Scripts

- `generate_sales_simulation.py` — 売上シミュレーション
- `generate_product_images.py` — Gemini で商品画像生成
- `load_external_weather_and_google_trends.py` — Databricks 用ノートソース

## License

Demo assets for training / analytics demos.

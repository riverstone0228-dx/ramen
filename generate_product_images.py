#!/usr/bin/env python3
"""
麺屋 蒼空 — 商品写真 13品を Gemini Image API で一括生成

前提:
  export GEMINI_API_KEY='...'
  pip3 install -U google-genai pillow

使い方:
  python3 generate_product_images.py
  python3 generate_product_images.py --skip-existing   # 既存 PNG を飛ばす
  python3 generate_product_images.py --size 200
  python3 generate_product_images.py --model gemini-2.5-flash-image
  python3 generate_product_images.py --sleep 4          # API 間隔(秒)
  python3 generate_product_images.py --update-csv       # dim_product.csv の写真URLを更新

出力:
  product_images/R01.png ... S04.png
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from io import BytesIO
from pathlib import Path

from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
OUT_DIR = BASE_DIR / "product_images"
DIM_PRODUCT_CSV = BASE_DIR / "dim_product.csv"

# 統一スタイル（バッチ間のトーン合わせ用）
STYLE = (
    "Square professional Japanese restaurant menu product photo, "
    "subject centered, clean seamless white/light gray background, "
    "soft studio lighting, appetizing, high detail, "
    "no text, no watermark, no logo, no brand name, no human face, "
    "photorealistic food photography."
)

# ラーメン・どんぶり系のカメラ統一（斜め上／3/4俯瞰。真上フラット禁止）
CAMERA_BOWL = (
    "Camera: three-quarter elevated view, camera at about 35–40 degrees above the table, "
    "looking slightly down at the bowl so both the near rim and far rim are visible, "
    "bowl has clear oval foreshortening and side wall depth is visible, "
    "NOT a pure top-down bird's-eye flat lay, NOT 90-degree overhead, NOT eye-level side profile."
)

# 品番, 商品名, 英語被写体指示
PRODUCTS: list[dict[str, str]] = [
    {
        "品番": "R01",
        "商品名": "特製醤油ラーメン",
        "camera": "bowl",
        "prompt": (
            "Japanese soy-sauce ramen (shoyu ramen) in a ceramic white ramen bowl, "
            "clear brown broth, thin noodles, chashu, green onion, menma, "
            "soft-boiled egg half, full bowl occupying center of frame."
        ),
    },
    {
        "品番": "R02",
        "商品名": "濃厚豚骨ラーメン",
        "camera": "bowl",
        "prompt": (
            "Japanese tonkotsu ramen in a ramen bowl, creamy white pork-bone broth, "
            "thin noodles, chashu pork, green onion, black garlic oil hint, "
            "rich appetizing look, full bowl centered."
        ),
    },
    {
        "品番": "R03",
        "商品名": "鶏清湯ラーメン",
        "camera": "bowl",
        "prompt": (
            "Japanese clear chicken broth ramen (torigara chintan) in a light ramen bowl, "
            "golden clear soup, chicken chashu, mitsuba or green onion, "
            "elegant thin noodles, full bowl centered."
        ),
    },
    {
        "品番": "R04",
        "商品名": "辛味噌ラーメン",
        "camera": "bowl",
        "prompt": (
            "Japanese spicy miso ramen in a ramen bowl, red-orange spicy miso broth, "
            "ground meat, chili, bean sprouts, green onion, noodles, "
            "spicy and appetizing, full bowl centered."
        ),
    },
    {
        "品番": "R05",
        "商品名": "つけ麺（特盛）",
        "camera": "bowl",
        "prompt": (
            "Japanese tsukemen set on table: large portion cold noodles on a bamboo strainer "
            "or plate next to a small hot dipping broth bowl with rich tsuyu, "
            "toppings on the noodles; both vessels visible with depth, same elevated angle."
        ),
    },
    {
        "品番": "T01",
        "商品名": "味玉",
        "prompt": (
            "Japanese ramen topping: soft-boiled seasoned ajitama egg cut in half, "
            "jammy orange yolk, glossy brown soy marinade, on a small white plate, "
            "slightly elevated three-quarter angle."
        ),
    },
    {
        "品番": "T02",
        "商品名": "チャーシュー",
        "prompt": (
            "Japanese ramen topping: thick slices of braised chashu pork belly, "
            "caramelized edges, arranged on a small white plate, "
            "slightly elevated three-quarter angle."
        ),
    },
    {
        "品番": "T03",
        "商品名": "海苔増し",
        "prompt": (
            "Japanese ramen topping: dark crisp nori seaweed sheets, "
            "stack or fan-shaped arrangement on a small white dish, "
            "slightly elevated three-quarter angle."
        ),
    },
    {
        "品番": "T04",
        "商品名": "メンマ",
        "prompt": (
            "Japanese ramen topping: seasoned menma bamboo shoots, "
            "golden-brown glossy strips on a small white plate, "
            "slightly elevated three-quarter angle."
        ),
    },
    {
        "品番": "S01",
        "商品名": "半チャーハン",
        "prompt": (
            "Japanese Chinese-style half fried rice (han chahan) on a small plate, "
            "egg, green onion, slight soy color, chopsticks optional, "
            "slightly elevated three-quarter angle."
        ),
    },
    {
        "品番": "S02",
        "商品名": "餃子（5個）",
        "prompt": (
            "Five pan-fried Japanese gyoza dumplings in a row on a plate, "
            "crispy golden bottoms, steam, small soy-vinegar dipping sauce cup, "
            "slightly elevated three-quarter angle."
        ),
    },
    {
        "品番": "S03",
        "商品名": "枝豆",
        "prompt": (
            "Salted Japanese edamame in a small bowl or basket, "
            "bright green pods, simple appetizer presentation, "
            "slightly elevated three-quarter angle."
        ),
    },
    {
        "品番": "S04",
        "商品名": "瓶ビール",
        "prompt": (
            "Japanese beer in a brown glass bottle next to a cold empty beer glass "
            "with condensation, restaurant table setting, no readable brand logo "
            "or only unreadable label abstract, slightly elevated three-quarter angle."
        ),
    },
]


def build_prompt(item: dict[str, str]) -> str:
    parts = [
        STYLE,
        f"Menu item Japanese name context: {item['商品名']}.",
        f"Subject: {item['prompt']}",
    ]
    if item.get("camera") == "bowl":
        parts.append(CAMERA_BOWL)
    return "\n".join(parts)


def extract_image_bytes(response) -> bytes | None:
    """generate_content のレスポンスから最初の画像バイトを取り出す。"""
    if not response or not getattr(response, "candidates", None):
        return None
    for cand in response.candidates:
        content = getattr(cand, "content", None)
        if not content or not getattr(content, "parts", None):
            continue
        for part in content.parts:
            inline = getattr(part, "inline_data", None)
            if inline is not None and getattr(inline, "data", None):
                return inline.data
            # 一部SDKは as_image() を持たせる
            if hasattr(part, "as_image"):
                try:
                    img = part.as_image()
                    if img is not None:
                        buf = BytesIO()
                        img.save(buf, format="PNG")
                        return buf.getvalue()
                except Exception:
                    pass
    return None


def generate_one(
    client,
    model: str,
    item: dict[str, str],
    size: int,
    out_path: Path,
    retries: int = 3,
    retry_wait: float = 8.0,
) -> None:
    from google.genai import types

    prompt = build_prompt(item)
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                ),
            )
            raw = extract_image_bytes(response)
            if not raw:
                raise RuntimeError(
                    f"画像データが返りませんでした (品番={item['品番']}). "
                    f"セーフティフィルタやモデル名を確認してください。 response={response!r}"
                )
            img = Image.open(BytesIO(raw)).convert("RGB")
            img = img.resize((size, size), Image.Resampling.LANCZOS)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(out_path, format="PNG", optimize=True)
            return
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            # レート制限っぽいときだけ長めに待つ
            wait = retry_wait * attempt
            if "429" in msg or "rate" in msg or "quota" in msg:
                wait = max(wait, 20.0)
            print(
                f"  ! attempt {attempt}/{retries} failed for {item['品番']}: {e}"
            )
            if attempt < retries:
                print(f"  ... sleep {wait:.0f}s and retry")
                time.sleep(wait)

    raise RuntimeError(f"{item['品番']} 生成失敗: {last_err}")


def update_dim_product_csv(csv_path: Path, size: int) -> None:
    """商品写真URL を相対パス product_images/{品番}.png に更新。"""
    import csv

    if not csv_path.exists():
        print(f"skip --update-csv: {csv_path} がありません")
        return

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fieldnames = list(rows[0].keys()) if rows else []

    if "品番" not in fieldnames or "商品写真URL" not in fieldnames:
        raise RuntimeError("dim_product.csv に 品番 / 商品写真URL 列が必要です")

    for row in rows:
        code = row["品番"]
        # Databricks アップロード後は Volume パスに差し替えやすい相対パス
        row["商品写真URL"] = f"product_images/{code}.png"

    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"updated: {csv_path} (商品写真URL → product_images/{{品番}}.png)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 13 product images via Gemini")
    parser.add_argument("--model", default="gemini-2.5-flash-image")
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--sleep", type=float, default=3.5, help="request interval seconds")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--update-csv", action="store_true")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="特定品番のみ 例: --only R01 T01",
    )
    args = parser.parse_args()

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("ERROR: 環境変数 GEMINI_API_KEY が未設定です。", file=sys.stderr)
        print("  export GEMINI_API_KEY='...'", file=sys.stderr)
        return 1

    try:
        from google import genai
    except ImportError:
        print("ERROR: google-genai がありません。 pip3 install -U google-genai pillow", file=sys.stderr)
        return 1

    client = genai.Client(api_key=api_key)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    targets = PRODUCTS
    if args.only:
        only = set(args.only)
        targets = [p for p in PRODUCTS if p["品番"] in only]
        missing = only - {p["品番"] for p in targets}
        if missing:
            print(f"WARNING: 未知の品番を無視: {sorted(missing)}")

    print(f"model={args.model} size={args.size} out={OUT_DIR}")
    print(f"items={len(targets)}")

    ok, skipped, failed = 0, 0, []

    for i, item in enumerate(targets, 1):
        code = item["品番"]
        out_path = OUT_DIR / f"{code}.png"
        print(f"[{i}/{len(targets)}] {code} {item['商品名']} → {out_path.name}")

        if args.skip_existing and out_path.exists() and out_path.stat().st_size > 0:
            print("  skip (exists)")
            skipped += 1
            continue

        try:
            generate_one(client, args.model, item, args.size, out_path)
            print(f"  saved ({out_path.stat().st_size:,} bytes)")
            ok += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            failed.append((code, str(e)))

        # 最後以外は間隔
        if i < len(targets):
            time.sleep(args.sleep)

    if args.update_csv:
        update_dim_product_csv(DIM_PRODUCT_CSV, args.size)

    print("\n=== summary ===")
    print(f"  ok={ok} skipped={skipped} failed={len(failed)}")
    if failed:
        for code, err in failed:
            print(f"  - {code}: {err}")
        return 2

    print(f"  all images under: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

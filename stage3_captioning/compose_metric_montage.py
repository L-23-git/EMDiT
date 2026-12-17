#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

from data_utils import (
    read_caption_records,
    reference_texts,
    resolve_image_path,
    select_indices,
)
from evaluate_umbrae_caption import align_predictions, load_predictions
from metric_rank_windows import (
    score_clip_metric,
    score_coco_metric,
)

DEFAULT_GROUPS = "Best=1-4,Medium=41-44,Worst=81-84"
DEFAULT_PROMPT = "Describe this <image> in detail."
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rank predictions by one metric and compose a 2-column, "
            "Best/Medium/Worst figure."
        )
    )
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--captions", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True, help="Output PNG path.")
    parser.add_argument("--pdf-output", default=None)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--metric",
        required=True,
        choices=(
            "clip_s",
            "refclip_s",
            "bleu1",
            "bleu2",
            "bleu3",
            "bleu4",
            "meteor",
            "rouge",
            "cider",
            "spice",
        ),
    )
    parser.add_argument(
        "--groups",
        default=DEFAULT_GROUPS,
        help=(
            "Groups in label=start-end form. Each group must contain four "
            "ranks and is laid out as 2 columns x 2 rows."
        ),
    )
    parser.add_argument("--caption-key", default="object")
    parser.add_argument("--reference-keys", nargs="+", default=None)
    parser.add_argument(
        "--image-key",
        default="image",
        help="Prediction or caption field containing the displayed image path.",
    )
    parser.add_argument(
        "--split-level", choices=("test", "class", "image"), default="test"
    )
    parser.add_argument("--images-per-class", type=int, default=10)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clip-device", default="cuda:0")
    parser.add_argument("--clip-batch-size", type=int, default=32)
    parser.add_argument("--canvas-width", type=int, default=1480)
    parser.add_argument("--canvas-height", type=int, default=1380)
    parser.add_argument("--allow-missing-images", action="store_true")
    args = parser.parse_args()
    if args.canvas_width < 900 or args.canvas_height < 1000:
        parser.error("canvas must be at least 900x1000")
    return args

def parse_groups(value: str) -> List[Tuple[str, int, int]]:
    groups = []
    for part in value.split(","):
        part = part.strip().replace("–", "-").replace("—", "-")
        if not part:
            continue
        if "=" not in part or "-" not in part:
            raise ValueError(f"Invalid group {part!r}; expected label=start-end")
        label, window = part.split("=", 1)
        start_text, end_text = window.split("-", 1)
        start = int(start_text)
        end = int(end_text)
        if start < 1 or end - start + 1 != 4:
            raise ValueError(f"Group {part!r} must contain exactly four ranks")
        groups.append((label.strip(), start, end))
    if not groups:
        raise ValueError("At least one group is required")
    return groups

def find_font(
    size: int,
    bold: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = (
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf",
    )
    roots = (
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path("/System/Library/Fonts"),
    )
    for name in names:
        for root in roots:
            matches = list(root.rglob(name)) if root.exists() else []
            if matches:
                return ImageFont.truetype(str(matches[0]), size)
    return ImageFont.load_default()

def fit_image(path: Path, size: Tuple[int, int]) -> Image.Image:
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    x = (size[0] - image.width) // 2
    y = (size[1] - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas

def placeholder_image(size: Tuple[int, int]) -> Image.Image:
    image = Image.new("RGB", size, (238, 238, 238))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, size[0] - 1, size[1] - 1), outline=(180, 180, 180), width=2)
    draw.text(
        (size[0] // 2, size[1] // 2),
        "missing",
        fill=(120, 120, 120),
        anchor="mm",
    )
    return image

def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: int,
) -> List[str]:
    words = text.split()
    lines: List[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    if not lines:
        return [""]
    return lines

def draw_rotated_label(
    canvas: Image.Image,
    text: str,
    center: Tuple[int, int],
    font: ImageFont.ImageFont,
) -> None:
    probe = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    label = Image.new("RGBA", (width + 16, height + 16), (0, 0, 0, 0))
    label_draw = ImageDraw.Draw(label)
    label_draw.text((8, 8), text, font=font, fill=(60, 60, 60, 255))
    label = label.rotate(90, expand=True)
    x = center[0] - label.width // 2
    y = center[1] - label.height // 2
    canvas.alpha_composite(label, (x, y))

def draw_card(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    card_box: Tuple[int, int, int, int],
    item: Dict[str, Any],
    prompt: str,
    image_key: str,
    image_root: Path,
    allow_missing: bool,
    fonts: Dict[str, ImageFont.ImageFont],
) -> None:
    x0, y0, x1, y1 = card_box
    image_size = (150, 150)
    image_x = x0 + 12
    image_y = y0 + 12
    image_value = item.get(image_key, item.get("image"))
    if item.get("_missing"):
        canvas.paste(placeholder_image(image_size), (image_x, image_y))
    elif image_value:
        image_path = resolve_image_path(image_value, image_root)
    else:
        image_path = None

    if not item.get("_missing"):
        if image_path is not None and image_path.is_file():
            image = fit_image(image_path, image_size)
            canvas.paste(image, (image_x, image_y))
        elif allow_missing:
            canvas.paste(placeholder_image(image_size), (image_x, image_y))
        else:
            raise FileNotFoundError(f"Missing image: {image_path}")

    text_x = image_x + image_size[0] + 14
    text_width = max(10, x1 - text_x - 12)
    prompt_box = (text_x, y0 + 12, x1 - 12, y0 + 66)
    draw.rounded_rectangle(
        prompt_box,
        radius=8,
        fill=(245, 245, 245),
        outline=(220, 220, 220),
        width=1,
    )
    prompt_lines = wrap_text(draw, prompt, fonts["small"], text_width - 18)
    prompt_lines = prompt_lines[:2]
    for index, line in enumerate(prompt_lines):
        draw.text(
            (prompt_box[0] + 9, prompt_box[1] + 9 + index * 22),
            line,
            font=fonts["small"],
            fill=(70, 70, 70),
        )

    caption_box = (text_x, y0 + 78, x1 - 12, y1 - 38)
    draw.rounded_rectangle(
        caption_box,
        radius=8,
        fill=(255, 255, 255),
        outline=(215, 215, 215),
        width=1,
    )
    caption = str(item.get("prediction", "")).strip()
    caption_lines = wrap_text(
        draw,
        caption,
        fonts["body"],
        caption_box[2] - caption_box[0] - 20,
    )
    max_lines = max(1, (caption_box[3] - caption_box[1] - 16) // 25)
    for index, line in enumerate(caption_lines[:max_lines]):
        draw.text(
            (caption_box[0] + 10, caption_box[1] + 9 + index * 25),
            line,
            font=fonts["body"],
            fill=(35, 35, 35),
        )

def main() -> None:
    args = parse_args()
    groups = parse_groups(args.groups)
    records = read_caption_records(args.captions)

    if args.split_level == "test":
        selected_indices = list(range(len(records)))
    else:
        selected_indices = select_indices(
            records,
            split_level=args.split_level,
            images_per_class=args.images_per_class,
            val_ratio=args.val_ratio,
            seed=args.seed,
        )

    prediction_records = load_predictions(args.predictions)
    aligned = align_predictions(
        prediction_records,
        records,
        selected_indices,
    )
    position_by_index = {
        index: position for position, index in enumerate(selected_indices)
    }
    predictions = [record["prediction"] for record in aligned]
    references = [
        reference_texts(
            records[index],
            caption_key=args.caption_key,
            reference_keys=args.reference_keys,
        )
        for index in selected_indices
    ]

    if args.metric in ("clip_s", "refclip_s"):
        image_paths = [
            resolve_image_path(records[index][args.image_key], args.image_root)
            if args.image_key in records[index]
            else resolve_image_path(records[index]["image"], args.image_root)
            for index in selected_indices
        ]
        values = score_clip_metric(
            args.metric,
            predictions,
            references,
            image_paths,
            args.clip_device,
            args.clip_batch_size,
        )
    else:
        values = score_coco_metric(
            args.metric,
            predictions,
            references,
        )

    ranked = sorted(
        enumerate(
            zip(selected_indices, predictions, values),
            start=1,
        ),
        key=lambda item: (-item[1][2], item[1][0]),
    )

    canvas = Image.new("RGBA", (args.canvas_width, args.canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    fonts = {
        "title": find_font(28, bold=True),
        "label": find_font(30, bold=True),
        "body": find_font(22),
        "small": find_font(17),
    }

    left_margin = 95
    top_margin = 55
    group_gap = 18
    card_gap = 12
    column_width = (args.canvas_width - left_margin - 24 - card_gap) // 2
    group_height = (
        args.canvas_height - top_margin - 20 - group_gap * (len(groups) - 1)
    ) // len(groups)
    card_height = (group_height - card_gap) // 2

    draw.text(
        (left_margin, 8),
        f"{args.metric.upper()} ranking",
        font=fonts["title"],
        fill=(30, 30, 30),
    )

    for group_index, (group_label, start, end) in enumerate(groups):
        group_y = top_margin + group_index * (group_height + group_gap)
        group_center_y = group_y + group_height // 2
        draw_rotated_label(
            canvas,
            group_label,
            (left_margin // 2, group_center_y),
            fonts["label"],
        )

        group_ranks = list(range(start, end + 1))
        for position, rank in enumerate(group_ranks):
            row = position // 2
            column = position % 2
            card_x = left_margin + column * (column_width + card_gap)
            card_y = group_y + row * (card_height + card_gap)
            card_box = (
                card_x,
                card_y,
                card_x + column_width,
                card_y + card_height,
            )
            if rank <= len(ranked):
                source = ranked[rank - 1][1]
                source_index, prediction, score = source
                source_position = position_by_index[source_index]
                prediction_raw = aligned[source_position].get("raw", {})
                item = {
                    **records[source_index],
                    **prediction_raw,
                    **aligned[source_position],
                    "prediction": prediction,
                    "metric_value": float(score),
                    "rank": rank,
                }
            else:
                item = {
                    "image": "",
                    "prediction": "",
                    "metric_value": math.nan,
                    "rank": rank,
                    "_missing": True,
                }
            draw.rounded_rectangle(
                card_box,
                radius=12,
                outline=(180, 180, 180),
                width=1,
            )
            draw_card(
                canvas,
                draw,
                card_box,
                item,
                args.prompt,
                args.image_key,
                Path(args.image_root),
                args.allow_missing_images,
                fonts,
            )
            draw.text(
                (card_box[0] + 12, card_box[3] - 25),
                f"#{rank}  {args.metric}={float(item['metric_value']):.4f}"
                if not math.isnan(float(item["metric_value"]))
                else f"#{rank}  missing",
                font=fonts["small"],
                fill=(100, 100, 100),
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path)
    if args.pdf_output:
        pdf_path = Path(args.pdf_output)
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.convert("RGB").save(pdf_path, "PDF", resolution=150.0)
    print(f"Saved: {output_path}")
    if args.pdf_output:
        print(f"Saved: {args.pdf_output}")

if __name__ == "__main__":
    main()

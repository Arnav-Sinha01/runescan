"""OCR helpers for RuneScan.

MangaOCR for small Japanese bubbles (best on manga), EasyOCR/CRAFT for
everything else and for KR/CN. The routing lives in ``recognize_text``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageEnhance, ImageOps

try:
    import easyocr  # type: ignore
except ImportError:
    easyocr = None

try:
    from manga_ocr import MangaOcr  # type: ignore
except ImportError:
    MangaOcr = None


@dataclass(slots=True)
class OcrBox:
    x: int
    y: int
    width: int
    height: int
    raw_text: str = ""
    confidence: float = 0.0
    language_hint: str = ""

    @property
    def area(self) -> int:
        return self.width * self.height

    def expanded(self, image_size: tuple[int, int], margin: int = 18) -> "OcrBox":
        image_w, image_h = image_size
        x = max(self.x - margin, 0)
        y = max(self.y - margin, 0)
        right = min(self.x + self.width + margin, image_w)
        bottom = min(self.y + self.height + margin, image_h)
        return OcrBox(
            x=x,
            y=y,
            width=max(1, right - x),
            height=max(1, bottom - y),
            raw_text=self.raw_text,
            confidence=self.confidence,
            language_hint=self.language_hint,
        )


def _emit(log: Callable[[str], None] | None, message: str) -> None:
    if log:
        log(message)


@lru_cache(maxsize=4)
def _easyocr_reader(lang_code: str):
    if easyocr is None:
        raise RuntimeError("EasyOCR is not installed.")
    mapping = {
        "ja": ["ja", "en"],
        "ko": ["ko", "en"],
        "zh_sim": ["ch_sim", "en"],
        "zh_tra": ["ch_tra", "en"],
    }
    languages = mapping.get(lang_code)
    if not languages:
        raise RuntimeError(f"Unsupported OCR reader language: {lang_code}")
    return easyocr.Reader(languages, gpu=False, verbose=False)


@lru_cache(maxsize=1)
def _manga_ocr():
    if MangaOcr is None:
        raise RuntimeError("Manga OCR is not installed.")
    return MangaOcr()


def has_ocr_support() -> bool:
    return easyocr is not None or MangaOcr is not None


def warm_ocr_support(log: Callable[[str], None] | None = None) -> None:
    if easyocr is None and MangaOcr is None:
        _emit(log, "OCR runtime is unavailable in the current Python interpreter.")
        return
    if easyocr is not None:
        try:
            _easyocr_reader("ja")
            _emit(log, "Japanese OCR reader is ready.")
        except Exception as exc:
            _emit(log, f"Japanese OCR warmup failed: {exc}")
    if MangaOcr is not None:
        try:
            _manga_ocr()
            _emit(log, "Manga OCR reader is ready.")
        except Exception as exc:
            _emit(log, f"Manga OCR warmup failed: {exc}")
    elif easyocr is None:
        _emit(log, "EasyOCR is unavailable; projection fallback is the only OCR path.")


def _horizontal_gap(a: OcrBox, b: OcrBox) -> int:
    return max(0, max(a.x, b.x) - min(a.x + a.width, b.x + b.width))


def _vertical_gap(a: OcrBox, b: OcrBox) -> int:
    return max(0, max(a.y, b.y) - min(a.y + a.height, b.y + b.height))


def _vertical_overlap_ratio(a: OcrBox, b: OcrBox) -> float:
    top = max(a.y, b.y)
    bottom = min(a.y + a.height, b.y + b.height)
    overlap = max(0, bottom - top)
    return overlap / float(max(1, min(a.height, b.height)))


def _horizontal_overlap_ratio(a: OcrBox, b: OcrBox) -> float:
    left = max(a.x, b.x)
    right = min(a.x + a.width, b.x + b.width)
    overlap = max(0, right - left)
    return overlap / float(max(1, min(a.width, b.width)))


def _should_merge_boxes(a: OcrBox, b: OcrBox) -> bool:
    # Merge adjacent fragments on the same reading line.
    if _vertical_overlap_ratio(a, b) >= 0.45:
        return _horizontal_gap(a, b) <= max(28, int(min(a.height, b.height) * 2.0))

    # Allow short vertical stacks only for narrow vertical-text fragments,
    # not for wide date columns or long prose blocks.
    narrow_vertical = max(a.width, b.width) <= 64 and max(a.height, b.height) >= int(max(a.width, b.width) * 1.8)
    if narrow_vertical and _horizontal_overlap_ratio(a, b) >= 0.68:
        return _vertical_gap(a, b) <= max(14, int(min(a.width, b.width) * 0.8))

    return False


def _merge_pair(a: OcrBox, b: OcrBox) -> OcrBox:
    x = min(a.x, b.x)
    y = min(a.y, b.y)
    right = max(a.x + a.width, b.x + b.width)
    bottom = max(a.y + a.height, b.y + b.height)
    keep = a if a.confidence >= b.confidence else b
    return OcrBox(
        x=x,
        y=y,
        width=right - x,
        height=bottom - y,
        raw_text=keep.raw_text,
        confidence=max(a.confidence, b.confidence),
        language_hint=keep.language_hint,
    )


def _merge_boxes(boxes: list[OcrBox]) -> list[OcrBox]:
    merged = sorted(boxes, key=lambda box: (box.y, box.x))
    changed = True
    while changed:
        changed = False
        output: list[OcrBox] = []
        for box in merged:
            target_index = None
            for index, current in enumerate(output):
                if _should_merge_boxes(box, current):
                    target_index = index
                    break
            if target_index is None:
                output.append(box)
            else:
                output[target_index] = _merge_pair(output[target_index], box)
                changed = True
        merged = output
    return merged


def _resize_for_detection(image: Image.Image, max_width: int = 1280) -> tuple[Image.Image, float]:
    width, height = image.size
    if width <= max_width:
        return image, 1.0
    scale = max_width / float(width)
    resized = image.resize((max_width, max(1, int(height * scale))), Image.BILINEAR)
    return resized, width / float(resized.size[0])


def _detection_variants(image: Image.Image) -> list[tuple[str, Image.Image]]:
    gray = ImageOps.grayscale(image)
    contrast = ImageEnhance.Contrast(gray).enhance(2.0).convert("RGB")
    return [
        ("orig", image),
        ("contrast", contrast),
    ]


def _recognition_variants(image: Image.Image) -> list[tuple[str, Image.Image]]:
    rgb = image.convert("RGB")
    gray = ImageOps.grayscale(rgb)
    contrast = ImageEnhance.Contrast(gray).enhance(2.6)
    autocontrast = ImageOps.autocontrast(gray)
    binary = autocontrast.point(lambda px: 255 if px > 188 else 0, mode="1").convert("RGB")
    return [
        ("orig", rgb),
        ("autocontrast", autocontrast.convert("RGB")),
        ("contrast", contrast.convert("RGB")),
        ("binary", binary),
    ]


def _reader_priority(language_hint: str) -> int:
    order = {"ja": 0, "ko": 1, "zh_sim": 2, "zh_tra": 3}
    return order.get(language_hint, 99)


def _score_boxes(boxes: list[OcrBox]) -> float:
    if not boxes:
        return 0.0
    return sum(max(box.confidence, 0.15) for box in boxes) + (0.35 * len(boxes))


def _average_confidence(boxes: list[OcrBox]) -> float:
    if not boxes:
        return 0.0
    return sum(box.confidence for box in boxes) / float(len(boxes))


def _normalize_ocr_text(text: str, language_hint: str = "") -> str:
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned:
        return ""
    normalized = (language_hint or "").strip().lower()
    if normalized == "zh":
        normalized = "zh_sim"
    if normalized in {"", "ja", "zh_sim", "zh_tra"}:
        cleaned = re.sub(r"(?<=[\u3040-\u30ff\u3400-\u9fff])\s+(?=[\u3040-\u30ff\u3400-\u9fff])", "", cleaned)
    if normalized == "ja":
        cleaned = re.sub(r"\s+([。、！？』」])", r"\1", cleaned)
        cleaned = re.sub(r"([『「])\s+", r"\1", cleaned)
    return cleaned.strip()


def _has_native_script(boxes: list[OcrBox], language_hint: str) -> bool:
    text = " ".join(box.raw_text for box in boxes)
    if language_hint == "ja":
        return any(("\u3040" <= char <= "\u30ff") for char in text)
    if language_hint == "ko":
        return any(("\uac00" <= char <= "\ud7af") for char in text)
    if language_hint.startswith("zh"):
        return any(("\u3400" <= char <= "\u9fff") for char in text)
    return False


def _has_any_native_text(boxes: list[OcrBox]) -> bool:
    text = " ".join(box.raw_text for box in boxes)
    return any(
        ("\u3040" <= char <= "\u30ff")
        or ("\u3400" <= char <= "\u9fff")
        or ("\uac00" <= char <= "\ud7af")
        for char in text
    )


def _read_boxes(image: Image.Image, language_hint: str) -> list[OcrBox]:
    reader = _easyocr_reader(language_hint)
    results = reader.readtext(
        np.array(image),
        detail=1,
        paragraph=False,
        text_threshold=0.55,
        low_text=0.25,
        link_threshold=0.35,
    )
    image_w, image_h = image.size
    boxes: list[OcrBox] = []
    for item in results:
        if len(item) < 3:
            continue
        polygon, text, confidence = item
        xs = [int(point[0]) for point in polygon]
        ys = [int(point[1]) for point in polygon]
        x = max(min(xs), 0)
        y = max(min(ys), 0)
        right = min(max(xs), image_w)
        bottom = min(max(ys), image_h)
        width = max(1, right - x)
        height = max(1, bottom - y)
        if width < 12 or height < 12:
            continue
        if width * height < 180:
            continue
        margin = max(14, min(width, height) // 4)
        boxes.append(
            OcrBox(
                x=x,
                y=y,
                width=width,
                height=height,
                raw_text=str(text or "").strip(),
                confidence=float(confidence or 0.0),
                language_hint=language_hint,
            ).expanded((image_w, image_h), margin=margin)
        )
    return boxes


def _scale_boxes(boxes: list[OcrBox], scale: float) -> list[OcrBox]:
    if scale == 1.0:
        return boxes
    scaled: list[OcrBox] = []
    for box in boxes:
        scaled.append(
            OcrBox(
                x=int(round(box.x * scale)),
                y=int(round(box.y * scale)),
                width=max(1, int(round(box.width * scale))),
                height=max(1, int(round(box.height * scale))),
                raw_text=box.raw_text,
                confidence=box.confidence,
                language_hint=box.language_hint,
            )
        )
    return scaled


def _projection_text_boxes(image: Image.Image) -> list[OcrBox]:
    image_w, image_h = image.size
    if image_w < 720 or image_h < 520:
        return []

    gray = np.array(ImageOps.grayscale(image))
    analysis_left = int(image_w * 0.18)
    analysis_right = int(image_w * 0.82)
    analysis_top = int(image_h * 0.12)
    analysis_bottom = int(image_h * 0.94)
    region = gray[analysis_top:analysis_bottom, analysis_left:analysis_right]
    if region.size == 0:
        return []

    dark_mask = region < 225
    row_strength = dark_mask.sum(axis=1)
    min_row_pixels = max(10, int(region.shape[1] * 0.012))

    boxes: list[OcrBox] = []
    start = -1
    for row_index, strength in enumerate(row_strength):
        if strength >= min_row_pixels:
            if start < 0:
                start = row_index
            continue
        if start < 0:
            continue
        end = row_index - 1
        band_h = end - start + 1
        if 10 <= band_h <= max(88, int(image_h * 0.09)):
            band = dark_mask[start : end + 1, :]
            col_strength = band.sum(axis=0)
            active_cols = np.where(col_strength >= max(1, band_h // 6))[0]
            if active_cols.size > 0:
                segments: list[tuple[int, int]] = []
                segment_start = int(active_cols[0])
                previous = int(active_cols[0])
                split_gap = max(18, int(region.shape[1] * 0.03))
                for value in active_cols[1:]:
                    column = int(value)
                    if column - previous > split_gap:
                        segments.append((segment_start, previous + 1))
                        segment_start = column
                    previous = column
                segments.append((segment_start, previous + 1))

                for left, right in segments:
                    width = right - left
                    if int(image_w * 0.08) <= width <= int(image_w * 0.68):
                        x = max(0, analysis_left + left - 10)
                        y = max(0, analysis_top + start - 6)
                        w = min(image_w - x, width + 20)
                        h = min(image_h - y, band_h + 12)
                        boxes.append(
                            OcrBox(
                                x=x,
                                y=y,
                                width=max(1, w),
                                height=max(1, h),
                                raw_text="",
                                confidence=0.26,
                                language_hint="",
                            )
                        )
        start = -1

    if not boxes:
        return []

    boxes.sort(key=lambda box: (box.y, box.x))
    deduped: list[OcrBox] = []
    for box in boxes:
        duplicate = False
        for current in deduped:
            if (
                abs(box.x - current.x) <= 12
                and abs(box.y - current.y) <= 8
                and abs(box.width - current.width) <= 24
                and abs(box.height - current.height) <= 12
            ):
                duplicate = True
                break
        if not duplicate:
            deduped.append(box)
    return deduped


def _looks_like_bright_text_page(image: Image.Image) -> bool:
    image_w, image_h = image.size
    if image_w < 960 or image_h < 700:
        return False

    gray = np.array(ImageOps.grayscale(image))
    mean_brightness = float(gray.mean())
    dark_ratio = float((gray < 220).mean())
    return mean_brightness >= 212.0 and 0.008 <= dark_ratio <= 0.18


def _looks_like_reading_body_box(box: OcrBox, image_size: tuple[int, int]) -> bool:
    image_w, image_h = image_size
    center_x = box.x + (box.width / 2.0)
    return (
        box.y >= int(image_h * 0.16)
        and box.height <= int(image_h * 0.12)
        and int(image_w * 0.16) <= box.width <= int(image_w * 0.74)
        and (image_w * 0.22) <= center_x <= (image_w * 0.78)
    )


def _projection_looks_like_novel_page(boxes: list[OcrBox], image_size: tuple[int, int]) -> bool:
    if len(boxes) < 4:
        return False
    body_like = sum(1 for box in boxes if _looks_like_reading_body_box(box, image_size))
    return body_like >= max(4, len(boxes) // 2)


def _projection_looks_like_title_list_page(boxes: list[OcrBox], image_size: tuple[int, int]) -> bool:
    if len(boxes) < 6:
        return False
    image_w, image_h = image_size
    row_like = [
        box
        for box in boxes
        if box.y >= int(image_h * 0.14)
        and box.height <= int(image_h * 0.085)
        and int(image_w * 0.10) <= box.width <= int(image_w * 0.45)
        and (image_w * 0.18) <= (box.x + (box.width / 2.0)) <= (image_w * 0.58)
    ]
    if len(row_like) < 6:
        return False
    first_row_y = min(box.y for box in row_like)
    last_row_y = max(box.y for box in row_like)
    return first_row_y <= int(image_h * 0.40) and (last_row_y - first_row_y) >= int(image_h * 0.26)


def _usable_box_text_count(boxes: list[OcrBox]) -> int:
    count = 0
    for box in boxes:
        normalized = _normalize_ocr_text(box.raw_text, language_hint=box.language_hint)
        hint = box.language_hint or "ja"
        if _score_recognized_text(normalized, hint) >= 18:
            count += 1
    return count


def detect_text_boxes(image: Image.Image, log: Callable[[str], None] | None = None) -> list[OcrBox]:
    if easyocr is None:
        fallback_boxes = _projection_text_boxes(image)
        if fallback_boxes:
            _emit(log, f"EasyOCR is unavailable; projection fallback supplied {len(fallback_boxes)} text region(s).")
            return fallback_boxes
        _emit(log, "EasyOCR is unavailable; OCR box detection skipped.")
        return []

    prepared, scale = _resize_for_detection(image)
    best_boxes: list[OcrBox] = []
    bright_page = _looks_like_bright_text_page(image)
    fallback_runs = [
        ("ja", "orig"),
        ("ja", "contrast"),
        ("ko", "orig"),
        ("ko", "contrast"),
        ("zh_sim", "orig"),
        ("zh_sim", "contrast"),
        ("zh_tra", "orig"),
        ("zh_tra", "contrast"),
    ]
    variants = dict(_detection_variants(prepared))

    for language_hint, variant_name in fallback_runs:
        variant = variants[variant_name]
        try:
            boxes = _read_boxes(variant, language_hint)
        except Exception as exc:
            _emit(log, f"OCR reader {language_hint} skipped: {exc}")
            continue
        boxes = _scale_boxes(boxes, scale)
        if _score_boxes(boxes) > _score_boxes(best_boxes):
            best_boxes = boxes
        if (
            language_hint in {"ja", "ko"}
            and _score_boxes(best_boxes) >= 2.2
            and _average_confidence(best_boxes) >= 0.5
            and _has_native_script(best_boxes, language_hint)
        ):
            break
        if (
            language_hint == "ja"
            and len(best_boxes) >= 5
            and _score_boxes(best_boxes) >= 1.8
            and (_average_confidence(best_boxes) >= 0.30 or _has_native_script(best_boxes, "ja"))
        ):
            break
        if (
            language_hint == "ja"
            and bright_page
            and _has_native_script(best_boxes, "ja")
            and len(best_boxes) >= 3
        ):
            break

    merged = _merge_boxes(best_boxes)
    image_w, image_h = image.size
    filtered = [
        box
        for box in merged
        if box.area >= 900
        and box.width >= 28
        and box.height >= 28
        and box.area <= int(image_w * image_h * 0.42)
        and not (box.width >= int(image_w * 0.72) and box.height >= int(image_h * 0.18))
        and not (box.width >= int(image_w * 0.92) and box.height >= int(image_h * 0.45))
    ]
    body_box_count = sum(1 for box in filtered if _looks_like_reading_body_box(box, image.size))
    line_like_body_count = sum(
        1
        for box in filtered
        if box.y >= int(image_h * 0.34)
        and box.y <= int(image_h * 0.88)
        and box.height <= int(image_h * 0.055)
        and int(image_w * 0.18) <= box.width <= int(image_w * 0.68)
        and (image_w * 0.22) <= (box.x + (box.width / 2.0)) <= (image_w * 0.78)
    )
    native_easy_boxes = _has_any_native_text(filtered)
    usable_text_boxes = _usable_box_text_count(filtered)
    if len(filtered) < 2 or body_box_count < 4 or (_looks_like_bright_text_page(image) and line_like_body_count < 4):
        fallback_boxes = _projection_text_boxes(image)
        projection_useful = _projection_looks_like_novel_page(fallback_boxes, image.size) or _projection_looks_like_title_list_page(fallback_boxes, image.size)
        if fallback_boxes and projection_useful:
            if not filtered:
                filtered = fallback_boxes
                _emit(log, f"Projection fallback supplied {len(filtered)} text region(s).")
            else:
                combined = _merge_boxes(filtered + fallback_boxes)
                combined_filtered = [
                    box
                    for box in combined
                    if box.area >= 900
                    and box.width >= 28
                    and box.height >= 28
                    and box.area <= int(image_w * image_h * 0.42)
                    and not (box.width >= int(image_w * 0.72) and box.height >= int(image_h * 0.18))
                    and not (box.width >= int(image_w * 0.92) and box.height >= int(image_h * 0.45))
                ]
                combined_body_count = sum(
                    1 for box in combined_filtered if _looks_like_reading_body_box(box, image.size)
                )
                combined_usable_text_boxes = _usable_box_text_count(combined_filtered)
                if (
                    body_box_count < 4
                    or (_looks_like_bright_text_page(image) and line_like_body_count < 4)
                    or combined_body_count > body_box_count
                    or combined_usable_text_boxes > usable_text_boxes
                    or (not native_easy_boxes and len(combined_filtered) > len(filtered))
                ):
                    filtered = combined_filtered
                    _emit(log, f"Projection fallback supplemented OCR with {len(fallback_boxes)} text region(s).")
    filtered.sort(key=lambda box: (box.y, box.x, _reader_priority(box.language_hint)))
    _emit(log, f"OCR detected {len(filtered)} candidate text region(s).")
    return filtered


def recognize_japanese_text(crop: Image.Image, log: Callable[[str], None] | None = None) -> str:
    return recognize_text(crop, language_hint="ja", log=log)


def recognize_text_balanced(
    crop: Image.Image,
    language_hint: str = "ja",
    *,
    max_width: int = 1400,
) -> str:
    """Middle OCR tier — accuracy/latency compromise for novel mode.

    Runs EasyOCR on two preprocessing variants (autocontrast + high
    contrast) and keeps the higher-scoring result. Skips MangaOCR
    (still too slow on big paragraph crops). Crops above ``max_width``
    are downscaled but with a higher ceiling than the fast path.

    Roughly 2-3× the cost of ``recognize_text_fast`` but recovers most
    of the recognition accuracy lost by the single-variant fast path.
    """
    if easyocr is None:
        return ""
    normalized = (language_hint or "ja").strip().lower()
    if normalized == "zh":
        normalized = "zh_sim"
    try:
        reader = _easyocr_reader(normalized)
    except RuntimeError:
        return ""

    work = crop
    if work.width > max_width:
        scale = max_width / float(work.width)
        new_size = (max_width, max(1, int(work.height * scale)))
        work = work.resize(new_size, Image.BILINEAR)

    gray = ImageOps.grayscale(work)
    autocontrast = ImageOps.autocontrast(gray).convert("RGB")
    high_contrast = ImageEnhance.Contrast(gray).enhance(2.6).convert("RGB")

    best = ""
    best_score = 0
    for variant in (autocontrast, high_contrast):
        try:
            lines = reader.readtext(np.array(variant), detail=0, paragraph=True)
        except Exception:
            continue
        candidate = _normalize_ocr_text(
            " ".join(str(line).strip() for line in lines if str(line).strip()).strip(),
            language_hint=normalized,
        )
        score = _score_recognized_text(candidate, normalized)
        if score > best_score:
            best = candidate
            best_score = score
    return best


def recognize_text_quality(
    crop: Image.Image,
    language_hint: str = "ja",
    *,
    max_width: int = 1800,
    manga_max_pixels: int = 600_000,
) -> str:
    """Highest OCR tier — closest to the original recognize_text ladder.

    Three EasyOCR variants (orig, autocontrast, high-contrast). For crops
    below ``manga_max_pixels`` (≈ 800×750 px or smaller), MangaOCR is
    also consulted because it dominates on stylized / vertical / small
    bubble text; the higher-scoring result wins.

    Cold cost on a 1920×1080 page is ~15-30 s. Warm cost via
    _SOURCE_TEXT_CACHE is near-zero, so steady-state scans after the
    first one stay fast.
    """
    if easyocr is None and MangaOcr is None:
        return ""
    normalized = (language_hint or "ja").strip().lower()
    if normalized == "zh":
        normalized = "zh_sim"

    work = crop
    if work.width > max_width:
        scale = max_width / float(work.width)
        new_size = (max_width, max(1, int(work.height * scale)))
        work = work.resize(new_size, Image.BILINEAR)

    best = ""
    best_score = 0

    if easyocr is not None:
        try:
            reader = _easyocr_reader(normalized)
        except RuntimeError:
            reader = None
        if reader is not None:
            gray = ImageOps.grayscale(work)
            variants = [
                ("orig", work),
                ("autocontrast", ImageOps.autocontrast(gray).convert("RGB")),
                ("contrast", ImageEnhance.Contrast(gray).enhance(2.6).convert("RGB")),
            ]
            for _name, variant in variants:
                try:
                    lines = reader.readtext(np.array(variant), detail=0, paragraph=True)
                except Exception:
                    continue
                candidate = _normalize_ocr_text(
                    " ".join(str(line).strip() for line in lines if str(line).strip()).strip(),
                    language_hint=normalized,
                )
                score = _score_recognized_text(candidate, normalized)
                if score > best_score:
                    best = candidate
                    best_score = score

    # MangaOCR is good but slow on big crops. Gate on pixel count to
    # avoid spending 20+ seconds on a full paragraph block where the
    # EasyOCR variants already gave us a usable result.
    if MangaOcr is not None and normalized in {"", "ja"}:
        if work.width * work.height <= manga_max_pixels and best_score < 90:
            try:
                manga = _manga_ocr()
                for _name, variant in _recognition_variants(work)[:2]:
                    candidate = _normalize_ocr_text(
                        manga(variant).strip(), language_hint="ja"
                    )
                    score = _score_recognized_text(candidate, "ja") + 12
                    if score > best_score:
                        best = candidate
                        best_score = score
                    if best_score >= 82:
                        break
            except Exception:
                pass

    return best


def recognize_text_fast(
    crop: Image.Image,
    language_hint: str = "ja",
    *,
    max_width: int = 900,
) -> str:
    """Fast EasyOCR-only recognition for live scanning of dense prose.

    ``recognize_text`` is accurate but slow on CPU: it runs four image
    preprocessing variants through EasyOCR and may also call MangaOCR as
    a low-confidence fallback (~10 s per block on a 1080p prose crop). For
    the live novel-mode scan loop that runs every ~1 s we need much
    cheaper recognition, so this helper:

    * skips MangaOCR entirely
    * runs a single preprocessing variant (autocontrast — the most reliable
      single pass on light/dark themes)
    * downscales crops above ``max_width`` proportionally to bound runtime
      (text legibility stays usable down to ~600-800 px width)

    Trades some recognition accuracy on stylized fonts for ~5-10× speedup;
    the LM translation step is forgiving of mild OCR noise because it
    operates on whole paragraphs rather than per-character.
    """
    if easyocr is None:
        return ""
    normalized = (language_hint or "ja").strip().lower()
    if normalized == "zh":
        normalized = "zh_sim"
    try:
        reader = _easyocr_reader(normalized)
    except RuntimeError:
        return ""

    work = crop
    if work.width > max_width:
        scale = max_width / float(work.width)
        new_size = (max_width, max(1, int(work.height * scale)))
        work = work.resize(new_size, Image.BILINEAR)

    gray = ImageOps.grayscale(work)
    autocontrast = ImageOps.autocontrast(gray).convert("RGB")
    try:
        lines = reader.readtext(np.array(autocontrast), detail=0, paragraph=True)
    except Exception:
        return ""
    return _normalize_ocr_text(
        " ".join(str(line).strip() for line in lines if str(line).strip()).strip(),
        language_hint=normalized,
    )


def _recognize_with_easyocr(crop: Image.Image, language_hint: str) -> str:
    if easyocr is None:
        return ""
    reader = _easyocr_reader(language_hint)
    variants = _recognition_variants(crop)
    best = ""
    best_score = 0
    for _variant_name, variant in variants:
        lines = reader.readtext(np.array(variant), detail=0, paragraph=True)
        cleaned = _normalize_ocr_text(
            " ".join(str(line).strip() for line in lines if str(line).strip()).strip(),
            language_hint=language_hint,
        )
        score = _score_recognized_text(cleaned, language_hint)
        if score > best_score:
            best = cleaned
            best_score = score
    return best


def _score_recognized_text(text: str, language_hint: str) -> int:
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    score = len(cleaned)
    latin_count = sum(1 for char in cleaned if "A" <= char <= "Z" or "a" <= char <= "z")
    digit_count = sum(1 for char in cleaned if char.isdigit())
    space_count = cleaned.count(" ")
    if language_hint == "ko" and any("\uac00" <= char <= "\ud7af" for char in cleaned):
        score += 40
    if language_hint == "ja" and any(("\u3040" <= char <= "\u30ff") or ("\u3400" <= char <= "\u9fff") for char in cleaned):
        kana_count = sum(1 for char in cleaned if "\u3040" <= char <= "\u30ff")
        han_count = sum(1 for char in cleaned if "\u3400" <= char <= "\u9fff")
        score += 40
        score += min(24, kana_count * 2)
        if kana_count > 0 and han_count > 0:
            score += 12
        if latin_count:
            score -= latin_count * 3
        if space_count and (kana_count + han_count) >= max(2, len(cleaned) // 3):
            score -= space_count * 3
    if language_hint.startswith("zh") and any("\u3400" <= char <= "\u9fff" for char in cleaned):
        score += 35
        if latin_count:
            score -= latin_count * 2
        if space_count and sum(1 for char in cleaned if "\u3400" <= char <= "\u9fff") >= max(2, len(cleaned) // 3):
            score -= space_count * 2
    if "/" in cleaned and digit_count >= 4:
        score -= 18
    score -= cleaned.count("?") * 5
    return score


def _looks_like_bright_line(crop: Image.Image) -> bool:
    gray = np.array(ImageOps.grayscale(crop))
    if gray.size == 0:
        return False
    mean_brightness = float(gray.mean())
    dark_ratio = float((gray < 220).mean())
    return mean_brightness >= 195.0 and dark_ratio <= 0.28


def recognize_text(
    crop: Image.Image,
    language_hint: str = "",
    log: Callable[[str], None] | None = None,
) -> str:
    """The OCR ladder. Route a crop to the best recogniser and return text.

    Order of attempts:
      1. MangaOCR first for small square-ish JP crops (bubbles).
         Early exit if the score is already good (>= 82).
      2. EasyOCR with a language-priority fallback (ja -> ko -> zh_sim
         -> zh_tra). Every candidate gets scored; the best one wins.
      3. Another MangaOCR pass if we still don't have a good JP score.
      4. Full EasyOCR sweep as a safety net.
      5. Bare MangaOCR call as a last resort.

    ``language_hint`` biases the order. ``"zh"`` is normalised to
    ``"zh_sim"`` because that's what EasyOCR expects.
    """
    normalized = (language_hint or "").strip().lower()
    if normalized == "zh":
        normalized = "zh_sim"

    best_text = ""
    best_score = 0
    is_horizontal_line = crop.width >= int(crop.height * 2.2)
    # Long horizontal crops are almost always headers or continuous
    # prose - EasyOCR wins on those. Small square-ish crops are manga
    # bubbles - hand them to MangaOCR first.
    prefer_easyocr = (crop.width >= 380 and is_horizontal_line) or (is_horizontal_line and _looks_like_bright_line(crop))
    prefer_manga_first = normalized in {"", "ja"} and (crop.width <= 520 or not is_horizontal_line)

    if prefer_manga_first:
        try:
            if MangaOcr is not None:
                manga_variants = _recognition_variants(crop)[:2]
                for _variant_name, variant in manga_variants:
                    candidate = _normalize_ocr_text(_manga_ocr()(variant).strip(), language_hint="ja")
                    score = _score_recognized_text(candidate, "ja") + 12
                    if score > best_score:
                        best_text = candidate
                        best_score = score
                    if best_score >= 82:
                        return best_text
        except Exception as exc:
            _emit(log, f"Manga OCR failed: {exc}")

    if prefer_easyocr or normalized not in {"", "ja"} or best_score < 68:
        order = {
            "ja": ["ja", "ko", "zh_sim", "zh_tra"],
            "ko": ["ko", "ja", "zh_sim", "zh_tra"],
            "zh_sim": ["zh_sim", "zh_tra", "ja", "ko"],
            "zh_tra": ["zh_tra", "zh_sim", "ja", "ko"],
        }.get(normalized, ["ja", "ko", "zh_sim", "zh_tra"])

        for code in order:
            try:
                text = _recognize_with_easyocr(crop, code).strip()
            except Exception as exc:
                _emit(log, f"OCR text recognition failed for {code}: {exc}")
                continue
            score = _score_recognized_text(text, code)
            if score > best_score:
                best_text = text
                best_score = score
            if code in {"ja", "ko"} and best_score >= 76:
                break

    if normalized in {"", "ja"} and best_score < 72:
        try:
            if MangaOcr is not None:
                for _variant_name, variant in _recognition_variants(crop)[:2]:
                    candidate = _normalize_ocr_text(_manga_ocr()(variant).strip(), language_hint="ja")
                    score = _score_recognized_text(candidate, "ja") + 12
                    if score > best_score:
                        best_text = candidate
                        best_score = score
        except Exception as exc:
            _emit(log, f"Manga OCR failed: {exc}")

    order = {
        "ja": ["ja", "ko", "zh_sim", "zh_tra"],
        "ko": ["ko", "ja", "zh_sim", "zh_tra"],
        "zh_sim": ["zh_sim", "zh_tra", "ja", "ko"],
        "zh_tra": ["zh_tra", "zh_sim", "ja", "ko"],
    }.get(normalized, ["ja", "ko", "zh_sim", "zh_tra"])

    for code in order:
        try:
            text = _recognize_with_easyocr(crop, code).strip()
        except Exception as exc:
            _emit(log, f"OCR text recognition failed for {code}: {exc}")
            continue
        score = _score_recognized_text(text, code)
        if score > best_score:
            best_text = text
            best_score = score
        if code in {"ja", "ko"} and best_score >= 76:
            break

    if best_text:
        return best_text

    if MangaOcr is None:
        return ""
    try:
        text = _normalize_ocr_text(_manga_ocr()(crop).strip(), language_hint="ja")
    except Exception as exc:
        _emit(log, f"Manga OCR failed: {exc}")
        return ""
    return text

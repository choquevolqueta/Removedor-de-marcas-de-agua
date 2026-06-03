"""Local-only object/watermark removal.

Engines:
  * `lama_fill_mask`      — local CNN inpainting (simple-lama-inpainting + torch).
  * `rembg_subject_mask`  — local background removal (rembg + ISNet/U²-Net).
  * `sam_segment_at_point`— local click-to-mask (MobileSAM via ultralytics).

Plus pure-CV helpers for color-based subject extraction (no models needed).

All inpainting engines share the same (bgr, mask) interface and the same
pre-processing (mask dilation, bbox crop with padding, optional downsample)
and post-processing (Poisson seamless clone with feathered-alpha fallback).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

_lama_instance = None
_sam_instance = None
_rembg_sessions: dict = {}

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

Bbox = tuple[int, int, int, int]  # (y1, y2, x1, x2)

LAMA_MAX_DIM = 1024  # LaMa is trained at 256-512; keep crops ≤ this so it
                     # operates in-distribution. Bigger photos get downsampled.


def watermark_bbox(height: int, width: int, region_size: int, margin: int, corner: str) -> Bbox:
    size = min(region_size, height - margin, width - margin)
    if corner == "br":
        return height - margin - size, height - margin, width - margin - size, width - margin
    if corner == "bl":
        return height - margin - size, height - margin, margin, margin + size
    if corner == "tr":
        return margin, margin + size, width - margin - size, width - margin
    if corner == "tl":
        return margin, margin + size, margin, margin + size
    raise ValueError(f"Unknown corner: {corner}")


# ----------------------------------------------------------------------------
# Pre/post-processing shared by all engines
# ----------------------------------------------------------------------------

def _dilate(mask: np.ndarray, dilate_px: int) -> np.ndarray:
    if dilate_px <= 0:
        return mask
    k = dilate_px * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel)


def _crop_around_mask(bgr: np.ndarray, mask: np.ndarray, padding: int):
    H, W = bgr.shape[:2]
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        raise RuntimeError("Máscara vacía")
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    cy1 = max(0, y1 - padding)
    cy2 = min(H, y2 + padding)
    cx1 = max(0, x1 - padding)
    cx2 = min(W, x2 + padding)
    return bgr[cy1:cy2, cx1:cx2].copy(), mask[cy1:cy2, cx1:cx2].copy(), (cy1, cy2, cx1, cx2)


def _maybe_downsample(crop_bgr: np.ndarray, crop_mask: np.ndarray, max_dim: int):
    ch, cw = crop_bgr.shape[:2]
    md = max(ch, cw)
    if md <= max_dim:
        return crop_bgr, crop_mask, 1.0
    scale = max_dim / md
    sw = max(1, int(round(cw * scale)))
    sh = max(1, int(round(ch * scale)))
    small_bgr = cv2.resize(crop_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(crop_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
    _, small_mask = cv2.threshold(small_mask, 127, 255, cv2.THRESH_BINARY)
    return small_bgr, small_mask, scale


def _feather_paste(bgr: np.ndarray, crop_bgr: np.ndarray, result_crop: np.ndarray,
                   crop_mask: np.ndarray, bounds, feather_px: int) -> np.ndarray:
    """Blend result back into the original image.

    Tries Poisson seamless cloning first (cv2.seamlessClone with NORMAL_CLONE),
    which matches gradients across the seam and removes most luminance/color
    mismatches. Falls back to a feathered-alpha blend if seamlessClone refuses
    (mask too close to a crop edge, or other geometric error).
    """
    cy1, cy2, cx1, cx2 = bounds
    ch, cw = crop_bgr.shape[:2]
    if result_crop.shape[:2] != (ch, cw):
        result_crop = cv2.resize(result_crop, (cw, ch), interpolation=cv2.INTER_LANCZOS4)

    ys, xs = np.where(crop_mask > 0)
    if ys.size > 0:
        y_min, y_max = int(ys.min()), int(ys.max())
        x_min, x_max = int(xs.min()), int(xs.max())
        margin = 5
        if (y_min >= margin and y_max < ch - margin
                and x_min >= margin and x_max < cw - margin):
            try:
                center = ((x_min + x_max) // 2, (y_min + y_max) // 2)
                mask8 = (crop_mask > 0).astype(np.uint8) * 255
                blended = cv2.seamlessClone(
                    result_crop, crop_bgr, mask8, center, cv2.NORMAL_CLONE
                )
                out = bgr.copy()
                out[cy1:cy2, cx1:cx2] = blended
                return out
            except cv2.error:
                pass

    alpha = crop_mask.astype(np.float32) / 255.0
    if feather_px > 0:
        k = feather_px * 2 + 1
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    alpha = alpha[..., None]
    blended = (crop_bgr.astype(np.float32) * (1 - alpha)
               + result_crop.astype(np.float32) * alpha).astype(np.uint8)
    result = bgr.copy()
    result[cy1:cy2, cx1:cx2] = blended
    return result


# ----------------------------------------------------------------------------
# Engine: LaMa (local CNN inpainting)
# ----------------------------------------------------------------------------

def _get_lama():
    """Lazy-load LaMa (downloads ~200 MB weights on first call)."""
    global _lama_instance
    if _lama_instance is None:
        try:
            from simple_lama_inpainting import SimpleLama
        except ImportError as e:
            raise RuntimeError(
                "Requires simple-lama-inpainting and torch. "
                "Install with: pip install torch simple-lama-inpainting"
            ) from e
        _lama_instance = SimpleLama()
    return _lama_instance


def _run_lama(bgr_crop: np.ndarray, mask_crop: np.ndarray) -> np.ndarray:
    from PIL import Image
    image_pil = Image.fromarray(cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB))
    mask_pil = Image.fromarray(mask_crop, mode="L")
    lama = _get_lama()
    out_pil = lama(image_pil, mask_pil)
    return cv2.cvtColor(np.array(out_pil), cv2.COLOR_RGB2BGR)


def lama_fill_mask(
    bgr: np.ndarray,
    mask: np.ndarray,
    context_padding: int = 160,
    dilate_px: int = 10,
    feather_px: int = 8,
    passes: int = 1,
) -> np.ndarray:
    """Inpaint with LaMa over an arbitrary binary mask. Local, fast.

    `passes` >= 2 re-runs LaMa on its own output. Each extra pass tends to
    smooth residual artifacts at the cost of proportional time. Use 2-3 for
    tricky textures, 1 for clean scenes.
    """
    if mask.shape[:2] != bgr.shape[:2]:
        raise ValueError("mask and image must have the same shape")
    if not np.any(mask):
        return bgr.copy()

    work_mask = _dilate(mask, dilate_px)
    crop_bgr, crop_mask, bounds = _crop_around_mask(bgr, work_mask, context_padding)
    proc_bgr, proc_mask, scale = _maybe_downsample(crop_bgr, crop_mask, LAMA_MAX_DIM)

    proc_result = proc_bgr
    for _ in range(max(1, int(passes))):
        proc_result = _run_lama(proc_result, proc_mask)

    if scale < 1.0:
        ch, cw = crop_bgr.shape[:2]
        proc_result = cv2.resize(proc_result, (cw, ch), interpolation=cv2.INTER_LANCZOS4)
    return _feather_paste(bgr, crop_bgr, proc_result, crop_mask, bounds, feather_px)


# ----------------------------------------------------------------------------
# Segmentation: MobileSAM (click → object mask)
# ----------------------------------------------------------------------------

def _get_sam():
    """Lazy-load MobileSAM via ultralytics (~40 MB weights on first call)."""
    global _sam_instance
    if _sam_instance is not None:
        return _sam_instance
    try:
        from ultralytics import SAM
    except ImportError as e:
        raise RuntimeError(
            "MobileSAM requiere ultralytics. Instala con: "
            "pip install ultralytics"
        ) from e
    _sam_instance = SAM("mobile_sam.pt")
    return _sam_instance


def sam_segment_at_point(bgr: np.ndarray, point: tuple[int, int]) -> np.ndarray:
    """Run MobileSAM at a positive click. Returns binary uint8 mask shape (H, W)."""
    sam = _get_sam()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x, y = int(point[0]), int(point[1])
    results = sam.predict(
        source=rgb,
        points=[[[x, y]]],
        labels=[[1]],
        verbose=False,
    )
    if not results or results[0].masks is None or len(results[0].masks.data) == 0:
        raise RuntimeError("MobileSAM no devolvió ninguna máscara para ese click")
    masks = results[0].masks.data
    if hasattr(results[0], "probs") and results[0].probs is not None:
        idx = int(results[0].probs.top1)
    else:
        idx = 0
    mask_np = masks[idx].cpu().numpy()
    if mask_np.dtype != np.uint8:
        mask_np = (mask_np > 0.5).astype(np.uint8) * 255
    if mask_np.shape != bgr.shape[:2]:
        mask_np = cv2.resize(mask_np, (bgr.shape[1], bgr.shape[0]),
                             interpolation=cv2.INTER_NEAREST)
    return mask_np


# ----------------------------------------------------------------------------
# Engine: rembg (background removal — returns subject alpha mask)
# ----------------------------------------------------------------------------

REMBG_DEFAULT_MODEL = "u2net"
REMBG_HQ_MODEL = "isnet-general-use"  # CNN tipo U²-Net entrenada en DIS-5K


def _get_rembg_session(model_name: str = REMBG_DEFAULT_MODEL):
    """Lazy-load rembg session, cacheada por nombre de modelo.

    Pesos descargados al cache de rembg en el primer uso de cada modelo:
    - u2net: ~170 MB
    - isnet-general-use: ~170 MB (mejor en bordes finos / detalles intrincados)
    """
    if model_name in _rembg_sessions:
        return _rembg_sessions[model_name]
    try:
        from rembg import new_session
    except ImportError as e:
        raise RuntimeError(
            "rembg no está instalado. Instala con: pip install rembg"
        ) from e
    _rembg_sessions[model_name] = new_session(model_name)
    return _rembg_sessions[model_name]


def rembg_subject_mask(bgr: np.ndarray, model_name: str = REMBG_DEFAULT_MODEL) -> np.ndarray:
    """Detecta el sujeto principal y devuelve su canal alpha como máscara uint8.

    Valores: 255 = sujeto sólido, 0 = fondo, intermedios = bordes anti-alias
    (pelo, pelaje). Esta es la pieza que reproduce el comportamiento de Canva.
    """
    try:
        from rembg import remove
    except ImportError as e:
        raise RuntimeError(
            "rembg no está instalado. Instala con: pip install rembg"
        ) from e
    session = _get_rembg_session(model_name)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgba = remove(rgb, session=session)
    if rgba.ndim != 3 or rgba.shape[2] != 4:
        raise RuntimeError(f"rembg devolvió shape inesperado: {rgba.shape}")
    return rgba[:, :, 3].copy()


def white_background_mask(bgr: np.ndarray, low: int = 220, high: int = 248) -> np.ndarray:
    """Devuelve el alpha del sujeto asumiendo fondo blanco (o casi blanco).

    Pensada para logos/objetos sobre fondo blanco. Usa el canal mínimo de cada
    pixel como métrica de "blancura": si min(R,G,B) está cerca de 255 el pixel
    es casi blanco → alpha 0 (fondo); si es bajo es color saturado u oscuro →
    alpha 255 (sujeto). La transición lineal entre `low` y `high` da bordes
    anti-alias suaves para que líneas finas y texto no queden dentados.

    Importante: un color claro como rosa pálido (255, 200, 200) tiene min=200,
    así que queda opaco — solo gris/blanco real (todos los canales altos por
    igual) cae al fondo.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Esperaba imagen BGR, recibí shape {bgr.shape}")
    if not (0 <= low < high <= 255):
        raise ValueError(f"Umbrales inválidos: low={low}, high={high}")
    min_ch = bgr.min(axis=2).astype(np.float32)
    alpha = np.clip((high - min_ch) / float(high - low) * 255.0, 0.0, 255.0)
    return alpha.astype(np.uint8)


def auto_background_mask(
    bgr: np.ndarray,
    tolerance: int = 25,
    soft_band: int = 25,
) -> np.ndarray:
    """Quita-fondos por color, detectando el color de fondo automáticamente.

    Generaliza `white_background_mask` para fondos no-blancos: muestrea las 4
    esquinas, toma la mediana de cada una, y usa la mediana global como color
    de referencia. Cualquier pixel cuya distancia euclidiana al color de fondo
    sea ≤ `tolerance` → alpha 0; ≥ `tolerance + soft_band` → alpha 255; entre
    medias rampa lineal para anti-alias suave.

    Funciona para fondos blancos, grises, beige, celestes pálidos, etc., y
    tolera variación de iluminación moderada en las esquinas (la mediana de
    medianas filtra esquinas anómalas como cuando el sujeto invade una).

    Pensado como fallback rápido cuando el modelo neuronal (rembg/ISNet) no
    está disponible. No reemplaza a un modelo entrenado para fondos complejos.
    """
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Esperaba imagen BGR, recibí shape {bgr.shape}")
    H, W = bgr.shape[:2]
    sample = max(10, min(H, W) // 50)
    corners = [
        bgr[:sample, :sample],
        bgr[:sample, -sample:],
        bgr[-sample:, :sample],
        bgr[-sample:, -sample:],
    ]
    medians = np.array([np.median(c.reshape(-1, 3), axis=0) for c in corners],
                       dtype=np.float32)
    bg_color = np.median(medians, axis=0)
    diff = bgr.astype(np.float32) - bg_color
    distance = np.sqrt((diff * diff).sum(axis=2))
    alpha = np.clip((distance - tolerance) / max(1, soft_band) * 255.0,
                    0.0, 255.0)
    return alpha.astype(np.uint8)


def auto_subject_mask_via_sam(
    bgr: np.ndarray,
    low: int = 220,
    high: int = 248,
    min_area_ratio: float = 0.0005,
    max_blobs: int = 8,
    feather_px: int = 3,
) -> np.ndarray:
    """Detecta sujetos no-blancos automáticamente usando MobileSAM.

    Pipeline:
    1) `white_background_mask` marca los píxeles que NO son blancos.
    2) `cv2.connectedComponentsWithStats` agrupa esos píxeles en blobs y
       descarta los más pequeños que `min_area_ratio` del área de la imagen
       (filtra ruido JPEG y polvo).
    3) Para cada blob (hasta `max_blobs`, los más grandes), se busca un punto
       interior robusto vía `distanceTransform` (el píxel más profundo dentro
       del blob, garantizado dentro del objeto incluso para formas cóncavas).
    4) Se invoca `sam_segment_at_point` en cada uno y se combinan las máscaras
       con OR.
    5) Se suaviza el borde con un blur ligero para que el alpha tenga
       anti-alias en lugar de quedar binario duro.

    Si SAM no está disponible o no produce nada, devuelve la máscara de
    `white_background_mask` como fallback.
    """
    H, W = bgr.shape[:2]
    base_alpha = white_background_mask(bgr, low=low, high=high)

    binary = (base_alpha > 127).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n_labels <= 1:
        return base_alpha

    min_area = max(100, int(H * W * min_area_ratio))
    blobs = [(i, int(stats[i, cv2.CC_STAT_AREA]))
             for i in range(1, n_labels)
             if stats[i, cv2.CC_STAT_AREA] >= min_area]
    if not blobs:
        return base_alpha

    blobs.sort(key=lambda b: -b[1])
    blobs = blobs[:max_blobs]

    try:
        _get_sam()
    except Exception:
        return base_alpha

    combined = np.zeros((H, W), dtype=np.uint8)
    for label_id, _area in blobs:
        blob_mask = (labels == label_id).astype(np.uint8)
        dist = cv2.distanceTransform(blob_mask, cv2.DIST_L2, 5)
        _, _, _, max_loc = cv2.minMaxLoc(dist)
        try:
            seg = sam_segment_at_point(bgr, max_loc)
        except Exception:
            continue
        combined = np.maximum(combined, seg)

    if not np.any(combined):
        return base_alpha

    if feather_px > 0:
        k = feather_px * 2 + 1
        combined = cv2.GaussianBlur(combined, (k, k), 0)
    return combined


# ----------------------------------------------------------------------------
# CLI (batch LaMa watermark removal on a fixed corner region)
# ----------------------------------------------------------------------------

def lama_fill(bgr: np.ndarray, target: Bbox, context_padding: int = 120) -> np.ndarray:
    """Run LaMa over a rectangular target region (used by the CLI)."""
    H, W = bgr.shape[:2]
    y1, y2, x1, x2 = target
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y1:y2, x1:x2] = 255
    return lama_fill_mask(bgr, mask, context_padding)


def remove_watermark(
    image_path: Path,
    output_path: Path,
    region_size: int,
    margin: int,
    corner: str,
    debug: bool = False,
) -> None:
    data = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f"Could not read image: {image_path}")

    has_alpha = img.ndim == 3 and img.shape[2] == 4
    if has_alpha:
        bgr = img[:, :, :3]
        alpha = img[:, :, 3]
    else:
        bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        alpha = None

    H, W = bgr.shape[:2]
    target = watermark_bbox(H, W, region_size, margin, corner)
    result = lama_fill(bgr, target)

    if has_alpha:
        result = np.dstack([result, alpha])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, result)
    if not ok:
        raise RuntimeError(f"Could not encode image: {output_path}")
    buf.tofile(str(output_path))

    if debug:
        dbg = bgr.copy()
        ty1, ty2, tx1, tx2 = target
        cv2.rectangle(dbg, (tx1, ty1), (tx2 - 1, ty2 - 1), (0, 0, 255), 2)
        debug_path = output_path.with_name(output_path.stem + "_debug" + output_path.suffix)
        ok, buf = cv2.imencode(ext, dbg)
        if ok:
            buf.tofile(str(debug_path))


def collect_inputs(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_EXTS else []
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Remove the Gemini sparkle watermark with LaMa.")
    p.add_argument("input", type=Path, help="Image file or folder")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="Output file or folder (default: alongside input with _clean suffix)")
    p.add_argument("--size", type=int, default=110,
                   help="Side of the square watermark region in pixels (default: 110)")
    p.add_argument("--margin", type=int, default=12,
                   help="Pixels between the region and the image edge (default: 12)")
    p.add_argument("--corner", choices=["br", "bl", "tr", "tl"], default="br",
                   help="Corner where the watermark sits (default: br = bottom-right)")
    p.add_argument("-r", "--recursive", action="store_true",
                   help="Recurse into subfolders when input is a directory")
    p.add_argument("--debug", action="store_true",
                   help="Also save a debug image showing the target bbox in red")
    return p.parse_args()


def resolve_output(src: Path, input_root: Path, output_root: Path | None) -> Path:
    if output_root is None:
        return src.with_name(f"{src.stem}_clean{src.suffix}")
    if input_root.is_file():
        if output_root.suffix:
            return output_root
        return output_root / src.name
    rel = src.relative_to(input_root)
    return output_root / rel


def main() -> int:
    args = parse_args()

    if not args.input.exists():
        print(f"Input does not exist: {args.input}", file=sys.stderr)
        return 2

    files = collect_inputs(args.input, args.recursive)
    if not files:
        print("No supported images found.", file=sys.stderr)
        return 1

    ok_count = 0
    for src in files:
        try:
            dst = resolve_output(src, args.input, args.output)
            remove_watermark(
                image_path=src,
                output_path=dst,
                region_size=args.size,
                margin=args.margin,
                corner=args.corner,
                debug=args.debug,
            )
            print(f"OK  {src.name}  ->  {dst}")
            ok_count += 1
        except Exception as e:
            print(f"ERR {src.name}: {e}", file=sys.stderr)

    print(f"\nDone: {ok_count}/{len(files)} processed.")
    return 0 if ok_count == len(files) else 1


if __name__ == "__main__":
    sys.exit(main())

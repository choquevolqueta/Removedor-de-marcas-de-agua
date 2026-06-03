# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running the app

```bash
# Launch the GUI
python gui.py

# CLI (batch watermark removal with LaMa)
python remover.py <image_or_folder> [--size 110] [--margin 12] [--corner br] [-r] [--debug]
```

## Dependencies

All dependencies are now mandatory and local — no cloud APIs.

```bash
pip install -r requirements.txt
```

First-use weight downloads (cached after the first run):
- `simple-lama-inpainting`: ~200 MB (LaMa weights)
- `rembg` ISNet/U²-Net: ~170 MB
- `ultralytics` MobileSAM: ~40 MB

## Architecture

Two files with a clean separation:

**`remover.py`** — all inpainting/segmentation logic, no GUI. All inpainting engines accept the same `(bgr: np.ndarray, mask: np.ndarray, **kwargs) -> np.ndarray` signature.

**`gui.py`** — Tkinter app that drives `remover.py`. Runs engine calls in daemon threads; results are posted back to the main thread via `root.after(0, callback)`.

### Shared pre/post-processing pipeline (LaMa)

LaMa calls go through these steps in `remover.py`:
1. `_dilate(mask, dilate_px)` — expand mask edges with an elliptical kernel
2. `_crop_around_mask(bgr, mask, padding)` — tight bbox + context padding
3. `_maybe_downsample(crop, mask, max_dim)` — scale down to `LAMA_MAX_DIM=1024`
4. Engine inference (with optional `passes` for iterative refinement)
5. `_feather_paste(...)` — Poisson seamless clone (preferred) or feathered-alpha fallback

### Engines

| Label | Function | Notes |
|---|---|---|
| LaMa | `lama_fill_mask` | Local CNN via `simple_lama_inpainting`. Supports `passes` (1-3). |
| Quitar fondo | `rembg_subject_mask` | Returns the **subject alpha** (not an inpaint). ISNet/U²-Net via `rembg`. Skips the LaMa crop/feather pipeline. |

Plus pure-CV helpers for color-based subject extraction (no models): `white_background_mask`, `auto_background_mask`, `auto_subject_mask_via_sam`.

All heavy models are lazy-loaded as module-level singletons (`_lama_instance`, `_sam_instance`, `_rembg_sessions`).

### GUI tools

- **Pincel (p)** / **Goma (g)** — paint / erase mask with configurable brush
- **Zoom (z)** — wheel zooms toward cursor; click+drag pans; Space bar is spring-loaded pan
- **Auto (a)** — click a point → MobileSAM segments the object and ORs it into the mask
- Wheel in pincel/goma mode adjusts brush size; wheel in zoom mode adjusts magnification
- Buttons yield focus back to `canvas_right` after click so keyboard shortcuts keep working

### Quitar fondo (Canva-style)

Selecting engine **"Quitar fondo"** branches the GUI into a subject/alpha mode:

- **No mask painted** → runs `rembg_subject_mask` automatically (one click, "Canva button").
- **Mask painted** (by hand or via SAM clicks) → that mask is used directly as the subject alpha (manual override).

Once the alpha is set (`App.alpha_mask`), the right canvas renders the image over a checkerboard. Pincel **adds** to the subject (alpha → 255), goma **cuts** more (alpha → 0). `_save_default` switches to a `_nobg` suffix and `_write` forces `.png` to preserve the alpha channel. Press **"Reiniciar imagen"** to exit the mode.

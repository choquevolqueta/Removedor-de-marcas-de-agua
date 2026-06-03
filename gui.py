"""Tkinter GUI for the local-only watermark/object remover.

Workflow:
  1. Drag an image onto the window (or pulsa Abrir).
  2. Paint over what you want removed on the right canvas (red overlay).
  3. Pulsa "✦ Refill LaMa" para rellenar la zona, o "✦ Quitar fondo"
     para extraer el sujeto sobre transparencia.
  4. Save the result.

Shortcuts:
  p     — pincel (paint mask)
  g     — goma  (erase mask)
  z     — zoom  (wheel = zoom toward cursor, click+drag = pan)
  space — temporarily switch to pan (click+drag) while held; release to restore

In pincel/goma the wheel adjusts brush size; in zoom it adjusts magnification.
"""

from __future__ import annotations

import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import IntVar, StringVar, filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except ImportError:
    HAS_DND = False
    TkinterDnD = None

from remover import (
    REMBG_HQ_MODEL,
    auto_background_mask,
    lama_fill_mask,
    rembg_subject_mask,
    sam_segment_at_point,
)

PREVIEW_MAX = 460
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

ZOOM_MIN = 1.0
ZOOM_MAX = 10.0
ZOOM_STEP = 1.25

# Tk event.state bit for the Shift modifier on Windows/Linux.
SHIFT_MASK = 0x0001
# How many undo snapshots to keep. Each snapshot copies working_bgr +
# mask + alpha, so memory ≈ MAX_UNDO × image_size × 5 bytes.
MAX_UNDO = 10


class App:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Removedor de objetos (LaMa) — pincel · goma · zoom")

        self.original_bgr: np.ndarray | None = None
        self.working_bgr: np.ndarray | None = None
        self.mask: np.ndarray | None = None
        # Alpha del sujeto cuando se ha aplicado "Quitar fondo". Cuando está
        # set, pincel/goma editan este canal y la vista usa tablero ajedrez.
        self.alpha_mask: np.ndarray | None = None
        self._checker_cache: tuple[int, int, np.ndarray] | None = None
        self.current_path: Path | None = None

        # Zoom + viewport state for the right (paint) canvas.
        self.zoom: float = 1.0
        self.view_cx: float = 0.0
        self.view_cy: float = 0.0
        self._right_crop: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x, y, w, h) in image coords
        self._right_canvas_size: tuple[int, int] = (0, 0)
        self._left_scale: float = 1.0

        self._last_paint: tuple[int, int] | None = None
        self._pan_start: tuple[int, int, float, float] | None = None
        self._space_held: bool = False
        self._shift_held: bool = False
        self._stroke_edit_alpha: bool = False  # locked at mouse-down, used through drag
        self._cursor_before_space: str = "crosshair"
        self._cursor_canvas_pos: tuple[int, int] | None = None  # for brush preview
        # Undo stack: each entry = (working_bgr, mask, alpha_mask) all copied.
        self._undo_stack: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = []

        self.brush_size_var = IntVar(value=30)
        self.dilate_var = IntVar(value=10)
        self.passes_var = IntVar(value=1)
        self.tool_var = StringVar(value="pincel")
        self.status_var = StringVar(
            value=("Arrastra una imagen o pulsa Abrir." if HAS_DND
                   else "Pulsa Abrir para cargar una imagen.")
        )

        self._processing = False

        self._build_ui()
        self._bind_shortcuts()

        if HAS_DND:
            root.drop_target_register(DND_FILES)
            root.dnd_bind("<<Drop>>", self._on_drop)

    def _btn(self, parent, text, command, **kw) -> ttk.Button:
        """ttk.Button that yields focus back to the paint canvas after click,
        so keyboard shortcuts (space, p, g, z) keep working."""
        def wrapped():
            command()
            if hasattr(self, "canvas_right"):
                self.canvas_right.focus_set()
        return ttk.Button(parent, text=text, command=wrapped, takefocus=False, **kw)

    def _build_ui(self) -> None:
        # --- Fila 1: acciones de archivo + acciones globales ---
        row_actions = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        row_actions.pack(fill="x")
        self._btn(row_actions, "Abrir imagen…",
                  self._open_dialog).pack(side="left")
        tk.Button(row_actions, text="✦ Quitar fondo",
                  command=lambda: (self._white_bg_remove(),
                                   self.canvas_right.focus_set()),
                  bg="#2d8cff", fg="white", activebackground="#1f6fd8",
                  activeforeground="white", relief="raised", bd=1,
                  font=("", 10, "bold"), takefocus=0,
                  ).pack(side="left", padx=(12, 0))
        tk.Button(row_actions, text="✦ Refill LaMa",
                  command=lambda: (self._refill_lama(),
                                   self.canvas_right.focus_set()),
                  bg="#28a745", fg="white", activebackground="#1f8a37",
                  activeforeground="white", relief="raised", bd=1,
                  font=("", 10, "bold"), takefocus=0,
                  ).pack(side="left", padx=(8, 0))
        self._btn(row_actions, "Limpiar máscara",
                  self._clear_mask).pack(side="left", padx=(20, 4))
        self._btn(row_actions, "Reiniciar imagen",
                  self._reset_image).pack(side="left")

        # --- Fila 2: herramientas + sliders ---
        row_tools = ttk.Frame(self.root, padding=(8, 4, 8, 4))
        row_tools.pack(fill="x")
        ttk.Label(row_tools, text="Herramienta:").pack(side="left")
        self._btn(row_tools, "Pincel (p)", lambda: self._set_tool("pincel"),
                  width=11).pack(side="left", padx=(4, 0))
        self._btn(row_tools, "Goma (g)", lambda: self._set_tool("goma"),
                  width=10).pack(side="left", padx=2)
        self._btn(row_tools, "Zoom (z)", lambda: self._set_tool("zoom"),
                  width=10).pack(side="left", padx=2)
        self._btn(row_tools, "Auto (a)", lambda: self._set_tool("auto"),
                  width=10).pack(side="left", padx=(2, 6))
        self.tool_label = ttk.Label(row_tools, textvariable=self.tool_var,
                                    foreground="#c33", width=8,
                                    font=("", 10, "bold"))
        self.tool_label.pack(side="left", padx=(0, 12))

        ttk.Label(row_tools, text="Pincel:").pack(side="left")
        tk.Scale(row_tools, from_=4, to=200, variable=self.brush_size_var,
                 orient="horizontal", resolution=1, showvalue=False,
                 length=110, takefocus=0).pack(side="left", padx=4)
        ttk.Label(row_tools, textvariable=self.brush_size_var,
                  width=4).pack(side="left", padx=(0, 12))

        ttk.Label(row_tools, text="Engordar máscara:").pack(side="left")
        tk.Scale(row_tools, from_=0, to=50, variable=self.dilate_var,
                 orient="horizontal", resolution=1, showvalue=False,
                 length=80, takefocus=0).pack(side="left", padx=4)
        ttk.Label(row_tools, textvariable=self.dilate_var,
                  width=3).pack(side="left", padx=(0, 12))

        ttk.Label(row_tools, text="Pasadas LaMa:").pack(side="left")
        tk.Scale(row_tools, from_=1, to=3, variable=self.passes_var,
                 orient="horizontal", resolution=1, showvalue=False,
                 length=60, takefocus=0).pack(side="left", padx=4)
        ttk.Label(row_tools, textvariable=self.passes_var,
                  width=2).pack(side="left")

        mid = ttk.Frame(self.root, padding=8)
        mid.pack(fill="both", expand=True)
        self.canvas_left = tk.Canvas(mid, width=PREVIEW_MAX, height=PREVIEW_MAX,
                                     bg="#1e1e1e", highlightthickness=0)
        self.canvas_left.grid(row=0, column=0, padx=4)
        self.canvas_right = tk.Canvas(mid, width=PREVIEW_MAX, height=PREVIEW_MAX,
                                      bg="#1e1e1e", highlightthickness=0,
                                      cursor="crosshair")
        self.canvas_right.grid(row=0, column=1, padx=4)
        ttk.Label(mid, text="Original (referencia)").grid(row=1, column=0)
        ttk.Label(mid, text="Pinta aquí lo que quieres borrar").grid(row=1, column=1)

        # Mouse bindings on right canvas.
        self.canvas_right.bind("<Button-1>", self._on_mouse_down)
        self.canvas_right.bind("<B1-Motion>", self._on_mouse_drag)
        self.canvas_right.bind("<ButtonRelease-1>", self._on_mouse_up)
        self.canvas_right.bind("<Motion>", self._on_mouse_motion)
        self.canvas_right.bind("<Leave>", self._on_mouse_leave)
        self.canvas_right.bind("<MouseWheel>", self._on_wheel)
        self.canvas_right.bind("<Button-4>", self._on_wheel)
        self.canvas_right.bind("<Button-5>", self._on_wheel)
        self.canvas_right.config(takefocus=1)

        # Redraw brush preview when the brush slider moves.
        self.brush_size_var.trace_add("write", lambda *_: self._draw_brush_cursor())

        bottom = ttk.Frame(self.root, padding=8)
        bottom.pack(fill="x")
        self._btn(bottom, "Guardar como…", self._save_as).pack(side="left")
        self._btn(bottom, "Guardar al lado (_clean)", self._save_default).pack(side="left", padx=6)
        ttk.Label(bottom, textvariable=self.status_var,
                  foreground="#666").pack(side="left", padx=12)

    def _bind_shortcuts(self) -> None:
        for k in ("p", "P"):
            self.root.bind_all(f"<KeyPress-{k}>", lambda e: self._set_tool("pincel"))
        for k in ("g", "G"):
            self.root.bind_all(f"<KeyPress-{k}>", lambda e: self._set_tool("goma"))
        for k in ("z", "Z"):
            self.root.bind_all(f"<KeyPress-{k}>", lambda e: self._set_tool("zoom"))
        for k in ("a", "A"):
            self.root.bind_all(f"<KeyPress-{k}>", lambda e: self._set_tool("auto"))
        # Space is spring-loaded: pan while held, restore on release.
        self.root.bind_all("<KeyPress-space>", self._on_space_press)
        self.root.bind_all("<KeyRelease-space>", self._on_space_release)
        # Shift modifier: edits alpha del cutout en vez de la máscara roja.
        for k in ("Shift_L", "Shift_R"):
            self.root.bind_all(f"<KeyPress-{k}>", lambda e: self._on_shift(True))
            self.root.bind_all(f"<KeyRelease-{k}>", lambda e: self._on_shift(False))
        # Undo
        self.root.bind_all("<Control-z>", self._undo)
        self.root.bind_all("<Control-Z>", self._undo)

    def _on_space_press(self, event) -> str:
        if self._space_held:
            return "break"  # ignore auto-repeat
        self._space_held = True
        self._cursor_before_space = str(self.canvas_right.cget("cursor"))
        self.canvas_right.config(cursor="fleur")
        prev = self.tool_var.get()
        self.status_var.set(f"Mano (espacio) — vuelve a {prev} al soltar")
        return "break"

    def _on_space_release(self, event) -> str:
        if not self._space_held:
            return "break"
        self._space_held = False
        self.canvas_right.config(cursor=self._cursor_before_space)
        self._pan_start = None
        self._last_paint = None
        self.status_var.set("")
        return "break"

    def _on_shift(self, held: bool) -> None:
        if self._shift_held == held:
            return
        self._shift_held = held
        if hasattr(self, "canvas_right"):
            self._draw_brush_cursor()

    def _push_undo(self) -> None:
        """Snapshot del estado antes de una acción mutante."""
        if self.working_bgr is None:
            return
        snapshot = (
            self.working_bgr.copy(),
            self.mask.copy() if self.mask is not None else None,
            self.alpha_mask.copy() if self.alpha_mask is not None else None,
        )
        self._undo_stack.append(snapshot)
        if len(self._undo_stack) > MAX_UNDO:
            self._undo_stack.pop(0)

    def _undo(self, event=None) -> str:
        if self._processing:
            self.status_var.set("Espera a que termine el procesado antes de deshacer.")
            return "break"
        if not self._undo_stack:
            self.status_var.set("Nada que deshacer.")
            return "break"
        bgr, mask, alpha = self._undo_stack.pop()
        self.working_bgr = bgr
        self.mask = mask if mask is not None else np.zeros(bgr.shape[:2], dtype=np.uint8)
        self.alpha_mask = alpha
        self._refresh_paint_canvas()
        self.status_var.set(f"Deshecho. ({len(self._undo_stack)} pasos restantes)")
        return "break"

    def _set_tool(self, tool: str) -> None:
        if tool not in ("pincel", "goma", "zoom", "auto"):
            return
        self.tool_var.set(tool)
        if tool == "pincel":
            color, cursor = "#c33", "crosshair"
        elif tool == "goma":
            color, cursor = "#3a3", "crosshair"
        elif tool == "zoom":
            color, cursor = "#36c", "fleur"
        else:  # auto (SAM click-to-segment)
            color, cursor = "#a40", "target"
        self.tool_label.config(foreground=color)
        self.canvas_right.config(cursor=cursor)
        if hasattr(self, "canvas_right"):
            self._draw_brush_cursor()

    def _open_dialog(self) -> None:
        path = filedialog.askopenfilename(filetypes=[
            ("Imágenes", "*.png *.jpg *.jpeg *.webp *.bmp"),
            ("Todos los archivos", "*.*"),
        ])
        if path:
            self._load(Path(path))

    def _on_drop(self, event) -> None:
        raw = event.data.strip()
        if raw.startswith("{") and raw.endswith("}"):
            raw = raw[1:-1]
        first = raw.split("} {")[0].strip("{}")
        self._load(Path(first))

    def _load(self, path: Path) -> None:
        if path.suffix.lower() not in SUPPORTED_EXTS:
            messagebox.showwarning("Formato no soportado",
                                   f"Solo {', '.join(sorted(SUPPORTED_EXTS))}.")
            return
        try:
            data = np.fromfile(str(path), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                raise RuntimeError("No se pudo decodificar la imagen.")
            self.original_bgr = img
            self.working_bgr = img.copy()
            self.mask = np.zeros(img.shape[:2], dtype=np.uint8)
            self.alpha_mask = None
            self._checker_cache = None
            self._undo_stack.clear()
            self.current_path = path
            H, W = img.shape[:2]
            self.zoom = 1.0
            self.view_cx, self.view_cy = W / 2.0, H / 2.0
            self.status_var.set(f"Cargada: {path.name}  ({W}×{H})  ·  pinta sobre lo que quieras borrar")
            self._show(img, self.canvas_left)
            self._refresh_paint_canvas()
            self.canvas_right.focus_set()
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo cargar la imagen:\n{e}")

    def _clear_mask(self) -> None:
        if self.mask is None:
            return
        if np.any(self.mask):
            self._push_undo()
        self.mask[:] = 0
        self._refresh_paint_canvas()
        self.status_var.set("Máscara limpiada.")

    def _reset_image(self) -> None:
        if self.original_bgr is None:
            return
        self.working_bgr = self.original_bgr.copy()
        self.mask = np.zeros(self.original_bgr.shape[:2], dtype=np.uint8)
        self.alpha_mask = None
        self._undo_stack.clear()
        H, W = self.original_bgr.shape[:2]
        self.zoom = 1.0
        self.view_cx, self.view_cy = W / 2.0, H / 2.0
        self._refresh_paint_canvas()
        self.status_var.set("Imagen reiniciada al original cargado.")

    def _refill_lama(self) -> None:
        if self._processing:
            self.status_var.set("Ya hay un procesado en curso, espera…")
            return
        if self.working_bgr is None or self.mask is None:
            self.status_var.set("Carga una imagen primero.")
            return
        if not np.any(self.mask):
            self.status_var.set("Pinta primero sobre lo que quieres borrar.")
            return
        dilate = int(self.dilate_var.get())
        passes = int(self.passes_var.get())
        self._push_undo()
        bgr = self.working_bgr.copy()
        mask = self.mask.copy()
        extra = f" ×{passes} pasadas" if passes > 1 else ""
        self.status_var.set(f"Refill con LaMa{extra} (CPU)…")
        self._processing = True
        self.root.update_idletasks()
        threading.Thread(
            target=self._lama_worker,
            args=(bgr, mask, dilate, passes),
            daemon=True,
        ).start()

    def _white_bg_remove(self) -> None:
        if self.working_bgr is None:
            self.status_var.set("Carga una imagen primero.")
            return
        if self._processing:
            self.status_var.set("Ya hay un procesado en curso, espera…")
            return
        self._push_undo()
        self._processing = True
        self.status_var.set(
            "Quitando fondo con ISNet (1ª vez baja ~170 MB; luego 5-15 s)…")
        self.root.update_idletasks()
        bgr = self.working_bgr.copy()
        threading.Thread(
            target=self._white_bg_worker, args=(bgr,), daemon=True).start()

    def _white_bg_worker(self, bgr: np.ndarray) -> None:
        try:
            alpha = rembg_subject_mask(bgr, model_name=REMBG_HQ_MODEL)
            self.root.after(0, self._white_bg_done, alpha)
        except Exception as e:
            self.root.after(0, self._white_bg_error, e)

    def _white_bg_done(self, alpha: np.ndarray) -> None:
        self._processing = False
        self.alpha_mask = alpha
        self._refresh_paint_canvas()
        self.status_var.set(
            "Fondo eliminado. Pincel/Goma = máscara roja para Refill. "
            "Shift+Pincel = restaurar sujeto, Shift+Goma = recortar más.")

    def _white_bg_error(self, e: Exception) -> None:
        self._processing = False
        self.status_var.set(
            f"Falló ISNet: {e}. Aplicando detección por color de fondo…")
        try:
            self.alpha_mask = auto_background_mask(self.working_bgr)
            self._refresh_paint_canvas()
        except Exception as e2:
            messagebox.showerror("Quitar fondo", str(e2))

    def _canvas_to_image(self, x: int, y: int) -> tuple[int, int]:
        cx, cy, cw, ch = self._right_crop
        sw, sh = self._right_canvas_size
        if sw <= 0 or sh <= 0:
            return 0, 0
        img_x = int(round(cx + (x / sw) * cw))
        img_y = int(round(cy + (y / sh) * ch))
        return img_x, img_y

    def _paint_segment(self, p0: tuple[int, int], p1: tuple[int, int],
                       edit_alpha: bool) -> None:
        """Pinta sobre el inpaint mask o sobre el alpha del sujeto.

        edit_alpha=False  → pinta el inpaint mask (overlay rojo, lo que LaMa
                            usará al pulsar Refill).
        edit_alpha=True   → pinta el alpha del cutout (pincel restaura sujeto,
                            goma lo recorta). Solo tiene sentido si hay alpha.
        """
        target = self.alpha_mask if edit_alpha else self.mask
        if target is None:
            return
        value = 255 if self.tool_var.get() == "pincel" else 0
        thickness = max(1, int(self.brush_size_var.get()))
        cv2.line(target, p0, p1, value, thickness=thickness, lineType=cv2.LINE_8)
        cv2.circle(target, p1, max(1, thickness // 2), value, -1, lineType=cv2.LINE_8)

    def _on_mouse_down(self, event) -> None:
        if self.working_bgr is None:
            return
        event.widget.focus_set()
        self._cursor_canvas_pos = (event.x, event.y)
        if self._space_held or self.tool_var.get() == "zoom":
            self._pan_start = (event.x, event.y, self.view_cx, self.view_cy)
            return
        if self.tool_var.get() == "auto":
            p = self._canvas_to_image(event.x, event.y)
            self._sam_click(p)
            return
        # Lock alpha-edit decision at stroke start so releasing Shift
        # mid-stroke doesn't switch targets halfway through.
        shift = bool(event.state & SHIFT_MASK)
        self._stroke_edit_alpha = shift and self.alpha_mask is not None
        self._push_undo()
        p = self._canvas_to_image(event.x, event.y)
        self._last_paint = p
        self._paint_segment(p, p, self._stroke_edit_alpha)
        self._refresh_paint_canvas()

    def _sam_click(self, point: tuple[int, int]) -> None:
        """Run MobileSAM at the click point and OR the result into the mask."""
        if self.working_bgr is None or self.mask is None:
            return
        self._push_undo()
        self.status_var.set("Segmentando con MobileSAM…")
        self.root.update_idletasks()

        def worker():
            try:
                segmask = sam_segment_at_point(self.working_bgr, point)
                self.root.after(0, self._sam_apply, segmask)
            except Exception as e:
                self.root.after(0, self._sam_error, e)

        threading.Thread(target=worker, daemon=True).start()

    def _sam_apply(self, segmask) -> None:
        if self.mask is None:
            return
        self.mask = np.where((segmask > 0) | (self.mask > 0), 255, 0).astype(np.uint8)
        self._refresh_paint_canvas()
        self.status_var.set("Auto: objeto añadido a la máscara. Click en otro objeto, o cambia a pincel.")

    def _sam_error(self, e: Exception) -> None:
        self.status_var.set(f"SAM falló: {e}")
        messagebox.showerror("MobileSAM", str(e))

    def _on_mouse_drag(self, event) -> None:
        if self.working_bgr is None:
            return
        self._cursor_canvas_pos = (event.x, event.y)
        if self.tool_var.get() == "auto":
            return  # auto mode is click-only
        if self._space_held or self.tool_var.get() == "zoom":
            if self._pan_start is None:
                return
            sx, sy, vx0, vy0 = self._pan_start
            dx, dy = event.x - sx, event.y - sy
            H, W = self.working_bgr.shape[:2]
            base_scale = min(PREVIEW_MAX / W, PREVIEW_MAX / H, 1.0)
            scale = base_scale * self.zoom
            self.view_cx = vx0 - dx / scale
            self.view_cy = vy0 - dy / scale
            self._refresh_paint_canvas()
            return
        if self._last_paint is None:
            return
        p = self._canvas_to_image(event.x, event.y)
        self._paint_segment(self._last_paint, p, self._stroke_edit_alpha)
        self._last_paint = p
        self._refresh_paint_canvas()

    def _on_mouse_up(self, event) -> None:
        self._last_paint = None
        self._pan_start = None

    def _on_mouse_motion(self, event) -> None:
        self._cursor_canvas_pos = (event.x, event.y)
        self._draw_brush_cursor()

    def _on_mouse_leave(self, event) -> None:
        self._cursor_canvas_pos = None
        self.canvas_right.delete("brush_cursor")

    def _draw_brush_cursor(self) -> None:
        """Anillo vacío estilo Photoshop que muestra el diámetro real del pincel.

        Visible solo en pincel/goma y cuando el cursor está dentro del canvas.
        Usa dos circles concéntricos (negro + interior) para verse sobre fondos
        claros u oscuros. El radio se escala con zoom porque `brush_size_var`
        está en píxeles de imagen, no de canvas.

        Anillo interior cambia a azul cuando Shift está mantenido y hay alpha
        activa — pista visual de que el stroke editará el cutout, no la roja.
        """
        self.canvas_right.delete("brush_cursor")
        if self.working_bgr is None or self._cursor_canvas_pos is None:
            return
        if self.tool_var.get() not in ("pincel", "goma"):
            return
        H, W = self.working_bgr.shape[:2]
        base_scale = min(PREVIEW_MAX / W, PREVIEW_MAX / H, 1.0)
        scale = base_scale * self.zoom
        r = max(2.0, (self.brush_size_var.get() / 2.0) * scale)
        x, y = self._cursor_canvas_pos
        alpha_edit = self._shift_held and self.alpha_mask is not None
        inner_color = "#3af0ff" if alpha_edit else "white"
        self.canvas_right.create_oval(x - r - 1, y - r - 1, x + r + 1, y + r + 1,
                                      outline="black", width=1, tags="brush_cursor")
        self.canvas_right.create_oval(x - r, y - r, x + r, y + r,
                                      outline=inner_color, width=1, tags="brush_cursor")

    def _on_wheel(self, event) -> None:
        if self.working_bgr is None:
            return
        delta = -1 if (event.num == 5 or getattr(event, "delta", 0) < 0) else 1
        if self.tool_var.get() == "zoom":
            self._zoom_at(event.x, event.y, delta)
        else:
            new = max(4, min(200, self.brush_size_var.get() + delta * 4))
            self.brush_size_var.set(new)

    def _zoom_at(self, cx_canvas: int, cy_canvas: int, direction: int) -> None:
        old_zoom = self.zoom
        factor = ZOOM_STEP if direction > 0 else 1.0 / ZOOM_STEP
        new_zoom = max(ZOOM_MIN, min(ZOOM_MAX, old_zoom * factor))
        if abs(new_zoom - old_zoom) < 1e-6:
            return
        H, W = self.working_bgr.shape[:2]
        base_scale = min(PREVIEW_MAX / W, PREVIEW_MAX / H, 1.0)
        if new_zoom <= ZOOM_MIN + 1e-6:
            self.zoom = ZOOM_MIN
            self.view_cx, self.view_cy = W / 2.0, H / 2.0
        else:
            old_img_x, old_img_y = self._canvas_to_image(cx_canvas, cy_canvas)
            sw, sh = self._right_canvas_size
            win_w = sw / (base_scale * new_zoom)
            win_h = sh / (base_scale * new_zoom)
            # Place new viewport so the cursor stays over (old_img_x, old_img_y)
            self.view_cx = old_img_x - (cx_canvas / sw - 0.5) * win_w
            self.view_cy = old_img_y - (cy_canvas / sh - 0.5) * win_h
            self.zoom = new_zoom
        self._refresh_paint_canvas()
        self.status_var.set(f"Zoom: {self.zoom:.2f}×")

    def _composite(self) -> np.ndarray | None:
        """Capa base + overlay rojo. Las dos máscaras conviven.

        - Si hay `alpha_mask`: imagen sobre tablero ajedrez según alpha.
        - Encima, si hay `mask` pintada: overlay rojo translúcido.
        Esto permite ver simultáneamente el cutout y la zona a inpaintar.
        """
        if self.working_bgr is None:
            return None
        if self.alpha_mask is not None:
            img = self._composite_alpha()
        else:
            img = self.working_bgr.copy()
        if self.mask is not None and np.any(self.mask):
            red = np.zeros_like(img)
            red[:] = (0, 0, 220)
            alpha = 0.45
            m = self.mask > 0
            img[m] = (img[m].astype(np.float32) * (1 - alpha)
                      + red[m].astype(np.float32) * alpha).astype(np.uint8)
        return img

    def _checkerboard(self, H: int, W: int, square: int = 16) -> np.ndarray:
        """Patrón de ajedrez gris (igual que Canva) para fondo transparente."""
        if (self._checker_cache is not None
                and self._checker_cache[0] == H
                and self._checker_cache[1] == W):
            return self._checker_cache[2]
        yy, xx = np.indices((H, W))
        pattern = ((yy // square) + (xx // square)) % 2
        cb = np.full((H, W, 3), 235, dtype=np.uint8)
        cb[pattern == 1] = 200
        self._checker_cache = (H, W, cb)
        return cb

    def _composite_alpha(self) -> np.ndarray:
        H, W = self.working_bgr.shape[:2]
        cb = self._checkerboard(H, W)
        a = self.alpha_mask.astype(np.float32) / 255.0
        a = a[..., None]
        out = (self.working_bgr.astype(np.float32) * a
               + cb.astype(np.float32) * (1 - a))
        return out.astype(np.uint8)

    def _refresh_paint_canvas(self) -> None:
        if self.working_bgr is None:
            return
        composite = self._composite()
        self._show(composite, self.canvas_right)
        self._draw_brush_cursor()

    def _show(self, bgr: np.ndarray, canvas: tk.Canvas) -> None:
        H, W = bgr.shape[:2]
        base_scale = min(PREVIEW_MAX / W, PREVIEW_MAX / H, 1.0)
        sw = max(1, int(W * base_scale))
        sh = max(1, int(H * base_scale))

        if canvas is self.canvas_right and self.zoom > ZOOM_MIN:
            win_w = sw / (base_scale * self.zoom)
            win_h = sh / (base_scale * self.zoom)
            cx = max(win_w / 2, min(W - win_w / 2, self.view_cx))
            cy = max(win_h / 2, min(H - win_h / 2, self.view_cy))
            self.view_cx, self.view_cy = cx, cy
            x1 = max(0, int(round(cx - win_w / 2)))
            y1 = max(0, int(round(cy - win_h / 2)))
            x2 = min(W, int(round(x1 + win_w)))
            y2 = min(H, int(round(y1 + win_h)))
            crop = bgr[y1:y2, x1:x2]
            rendered = cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_NEAREST
                                  if self.zoom > 3 else cv2.INTER_AREA)
            self._right_crop = (x1, y1, x2 - x1, y2 - y1)
        else:
            rendered = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            if canvas is self.canvas_right:
                self._right_crop = (0, 0, W, H)
            else:
                self._left_scale = base_scale

        if canvas is self.canvas_right:
            self._right_canvas_size = (sw, sh)

        rgb = cv2.cvtColor(rendered, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        canvas.config(width=sw, height=sh)
        canvas.delete("all")
        canvas.create_image(0, 0, anchor="nw", image=photo)
        canvas.image = photo

    def _lama_worker(self, bgr, mask, dilate, passes) -> None:
        try:
            result = lama_fill_mask(bgr, mask, dilate_px=dilate, passes=passes)
            self.root.after(0, self._on_lama_done, result)
        except Exception as e:
            self.root.after(0, self._on_process_error, e)

    def _on_lama_done(self, result: np.ndarray) -> None:
        self._processing = False
        self.working_bgr = result
        if self.mask is not None:
            self.mask[:] = 0
        self._refresh_paint_canvas()
        self.status_var.set("Procesado con LaMa. Pinta de nuevo para iterar, o pulsa Guardar.")

    def _on_process_error(self, e: Exception) -> None:
        self._processing = False
        self.status_var.set(f"Error: {e}")
        messagebox.showerror("Error", f"Falló el procesado:\n{e}")

    def _save_default(self) -> None:
        if self.working_bgr is None or self.current_path is None:
            self.status_var.set("Procesa la imagen primero.")
            return
        suffix = "_nobg" if self.alpha_mask is not None else "_clean"
        out = self.current_path.with_name(
            f"{self.current_path.stem}{suffix}{self.current_path.suffix}")
        self._write(out)

    def _save_as(self) -> None:
        if self.working_bgr is None:
            self.status_var.set("Procesa la imagen primero.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("WEBP", "*.webp")],
        )
        if path:
            self._write(Path(path))

    def _write(self, path: Path) -> None:
        if self.alpha_mask is not None:
            # Forzar PNG: ningún otro formato común preserva alpha de forma fiable.
            if path.suffix.lower() != ".png":
                path = path.with_suffix(".png")
            bgra = np.dstack([self.working_bgr, self.alpha_mask])
            ok, buf = cv2.imencode(".png", bgra)
        else:
            ext = path.suffix.lower() or ".png"
            ok, buf = cv2.imencode(ext, self.working_bgr)
        if not ok:
            messagebox.showerror("Error", "No se pudo codificar la imagen.")
            return
        buf.tofile(str(path))
        self.status_var.set(f"Guardada: {path}")


def main() -> int:
    root = TkinterDnD.Tk() if HAS_DND else tk.Tk()
    App(root)
    if not HAS_DND:
        print("Aviso: tkinterdnd2 no está instalado, drag-and-drop deshabilitado.",
              file=sys.stderr)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

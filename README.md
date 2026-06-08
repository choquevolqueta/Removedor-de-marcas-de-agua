# Removedor de IA

Herramienta local para eliminar marcas de agua, objetos y fondos de imágenes — sin APIs en la nube. Todo corre en tu máquina.

<img width="1074" height="637" alt="image" src="https://github.com/user-attachments/assets/2d8a78d5-ed03-447d-b26d-bb59e0c1d850" />


## Características

- **Eliminar objetos / marcas de agua** — pinta sobre el área con el pincel y LaMa rellena de forma inteligente
- **Quitar fondo** — extrae el sujeto con transparencia (estilo Canva), un solo clic
- **Click-to-mask automático** — haz clic en un objeto y MobileSAM lo segmenta solo
- **Zoom + paneo** — navega imágenes grandes con comodidad
- **Deshacer (Ctrl+Z)** — hasta 10 pasos
- **CLI por lotes** — procesa carpetas completas desde la terminal
- **100% local** — sin conexión a internet una vez descargados los pesos

## Instalación

```bash
git clone https://github.com/tu-usuario/removedor-de-ia.git
cd removedor-de-ia
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

> **Primera ejecución:** los pesos se descargan automáticamente:
> - LaMa (~200 MB), ISNet/U²-Net (~170 MB), MobileSAM (~40 MB)

## Uso

### GUI

```bash
python gui.py
```

1. Arrastra una imagen a la ventana (o usa **Abrir**)
2. Pinta la zona a eliminar con el pincel (canvas derecho)
3. Pulsa **✦ Refill LaMa** para rellenar, o **✦ Quitar fondo** para fondo transparente
4. Guarda el resultado

### Atajos de teclado

| Tecla | Acción |
|-------|--------|
| `p` | Pincel — pintar máscara |
| `g` | Goma — borrar máscara |
| `z` | Zoom — rueda: zoom al cursor; arrastrar: paneo |
| `Espacio` | Paneo temporal (soltar para restaurar) |
| `a` | Auto-segmentar con SAM (clic en objeto) |
| `Ctrl+Z` | Deshacer |

En modo pincel/goma la rueda ajusta el tamaño del pincel; en modo zoom ajusta la magnificación.

### CLI (por lotes)

```bash
# Eliminar marca de agua en esquina inferior derecha
python remover.py imagen.jpg

# Opciones
python remover.py carpeta/ --size 110 --margin 12 --corner br -r --debug
```

| Parámetro | Descripción | Default |
|-----------|-------------|---------|
| `--size` | Tamaño de la región en píxeles | `110` |
| `--margin` | Margen desde el borde | `12` |
| `--corner` | Esquina: `br`, `bl`, `tr`, `tl` | `br` |
| `-r` | Procesar subcarpetas recursivamente | — |
| `--debug` | Guardar imagen de debug con la máscara | — |

## Motores

| Motor | Descripción |
|-------|-------------|
| **LaMa** | Inpainting con red CNN local (`simple-lama-inpainting`). Soporta múltiples pasadas (1-3) para mejores resultados. |
| **Quitar fondo** | Extrae el sujeto como alpha transparente usando ISNet/U²-Net (`rembg`). |
| **MobileSAM** | Segmentación por punto de clic para crear máscaras precisas. |

## Dependencias principales

- [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting) — motor LaMa
- [rembg](https://github.com/danielgatis/rembg) — eliminación de fondo
- [ultralytics](https://github.com/ultralytics/ultralytics) — MobileSAM
- OpenCV, NumPy, Pillow, Tkinter

## Formatos soportados

`.png` · `.jpg` · `.jpeg` · `.webp` · `.bmp`

## Licencia

MIT

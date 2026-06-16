import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk
from paddleocr import PaddleOCR
import cv2
import numpy as np

# ─────────────────────────────────────────────
# OCR global
# ─────────────────────────────────────────────
ocr = PaddleOCR(
    use_textline_orientation=True,
    lang="es"
)


# ─────────────────────────────────────────────
# Preprocesamiento
# ─────────────────────────────────────────────
def variantes_imagen(img: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    Genera variantes de preprocesamiento para maximizar la legibilidad.
    Devuelve lista de (nombre, imagen_preprocesada).
    """
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Otsu – bueno para fondos uniformes
    _, otsu = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # CLAHE – contraste local, ideal para iluminación desigual en cilindros
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    clahe_img = clahe.apply(gris)
    _, clahe_bin = cv2.threshold(clahe_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Nitidez (unsharp mask)
    blur = cv2.GaussianBlur(gris, (0, 0), 3)
    nitida = cv2.addWeighted(gris, 1.5, blur, -0.5, 0)

    bases = [
        ("Original", img),
        ("Otsu",     otsu),
        ("CLAHE",    clahe_bin),
        ("Nítida",   nitida),
    ]

    angulos = [
        ("0°",   None),
        ("90°",  cv2.ROTATE_90_CLOCKWISE),
        ("180°", cv2.ROTATE_180),
        ("270°", cv2.ROTATE_90_COUNTERCLOCKWISE),
    ]

    variantes = []
    for nom_base, img_base in bases:
        for nom_ang, rotacion in angulos:
            if rotacion is None:
                variantes.append((f"{nom_base} {nom_ang}", img_base))
            else:
                variantes.append((f"{nom_base} {nom_ang}", cv2.rotate(img_base, rotacion)))

    return variantes


# ─────────────────────────────────────────────
# Corrección cilíndrica (unwarping)
# ─────────────────────────────────────────────
def dewarp_cilindrico(img: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    Para precintos cilíndricos el texto aparece curvado.
    Genera versiones "aplanadas" con distintos factores de corrección.
    """
    h, w = img.shape[:2]
    resultados = []

    # Corrección por transformación de perspectiva horizontal progresiva
    for factor in [0.2, 0.35, 0.5]:
        dx = int(w * factor)
        src = np.float32([
            [dx,        0],
            [w - dx,    0],
            [w,         h],
            [0,         h],
        ])
        dst = np.float32([
            [0,     0],
            [w,     0],
            [w,     h],
            [0,     h],
        ])
        M = cv2.getPerspectiveTransform(src, dst)
        dewarped = cv2.warpPerspective(img, M, (w, h))
        resultados.append((f"Dewarp-trapezoidal-{int(factor*100)}%", dewarped))

    # Corrección por mapa de distorsión logarítmica (simula "desenvolver" el cilindro)
    for intensidad in [0.4, 0.7]:
        mapa_x = np.zeros((h, w), np.float32)
        mapa_y = np.zeros((h, w), np.float32)
        cx = w / 2.0
        for col in range(w):
            offset = intensidad * cx * np.sin(np.pi * (col - cx) / w)
            mapa_x[:, col] = col
            mapa_y[:, col] = np.clip(
                np.arange(h) - offset * (1 - abs(col - cx) / cx),
                0, h - 1
            )
        unwrapped = cv2.remap(
            img, mapa_x, mapa_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )
        resultados.append((f"Dewarp-log-{int(intensidad*100)}%", unwrapped))

    return resultados


# ─────────────────────────────────────────────
# OCR y scoring
# ─────────────────────────────────────────────
def ocr_variante(img: np.ndarray) -> tuple[str, float, int]:
    """Corre PaddleOCR sobre una imagen. Devuelve (texto, confianza_promedio, n_chars)."""
    resultado = ocr.ocr(img)
    texto = ""
    score_total = 0
    cantidad = 0

    if resultado and resultado[0]:
        for linea in resultado[0]:
            texto += linea[1][0] + "\n"
            score_total += linea[1][1]
            cantidad += 1

    promedio = score_total / cantidad if cantidad > 0 else 0
    n_chars = len(texto.replace(" ", "").replace("\n", ""))
    return texto, promedio, n_chars


def puntaje_combinado(confianza: float, n_chars: int) -> float:
    """
    Pondera longitud y confianza.
    – Un texto largo con baja confianza puede ser ruido.
    – Un texto corto con alta confianza suele ser real.
    """
    return (n_chars ** 0.7) * (confianza ** 1.3)


def obtener_mejor_ocr(img: np.ndarray, es_cilindrico: bool = False) -> tuple[str, float, str]:
    """
    Prueba múltiples variantes de preprocesamiento y devuelve la mejor.
    Si es_cilindrico=True agrega variantes de corrección de curvatura.
    """
    candidatos: list[tuple[str, np.ndarray]] = []

    # Variantes estándar (original + Otsu + CLAHE + nitidez × 4 rotaciones)
    candidatos.extend(variantes_imagen(img))

    # Variantes cilíndricas: aplica dewarp y luego las mismas variantes de prepro
    if es_cilindrico:
        for nombre_dw, img_dw in dewarp_cilindrico(img):
            for nombre_pp, img_pp in variantes_imagen(img_dw):
                candidatos.append((f"{nombre_dw} + {nombre_pp}", img_pp))

    mejor_texto = ""
    mejor_score = -1.0
    mejor_nombre = ""

    log_lines = []
    for nombre, imagen in candidatos:
        texto, confianza, n_chars = ocr_variante(imagen)
        score = puntaje_combinado(confianza, n_chars)
        log_lines.append(
            f"{nombre:50s} | conf={confianza:.3f} | chars={n_chars:4d} | score={score:.2f}"
        )
        if score > mejor_score:
            mejor_score = score
            mejor_texto = texto
            mejor_nombre = nombre

    print("\n".join(log_lines))
    print(f"\n→ Mejor variante: {mejor_nombre}  (score={mejor_score:.2f})")
    return mejor_texto, mejor_score, mejor_nombre


# ─────────────────────────────────────────────
# Interfaz gráfica
# ─────────────────────────────────────────────
root = tk.Tk()
root.title("Detector de Texto – Precintos")
root.geometry("1200x860")
root.resizable(True, True)

# Variable de modo
modo_cilindrico = tk.BooleanVar(value=False)


def cargar_imagen():
    file_path = filedialog.askopenfilename(
        filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp")]
    )
    if not file_path:
        return

    try:
        text_box.delete(1.0, tk.END)
        text_box.insert(tk.END, "Procesando…")
        root.update()

        # ── Mostrar imagen ──
        pil_img = Image.open(file_path)
        pil_img.thumbnail((900, 280))
        photo = ImageTk.PhotoImage(pil_img)
        image_label.config(image=photo)
        image_label.image = photo

        # ── Cargar con OpenCV y escalar ──
        img_cv = cv2.imread(file_path)
        if img_cv is None:
            raise ValueError("No se pudo leer la imagen con OpenCV.")

        # Escalar si es muy pequeña (mejora OCR)
        h, w = img_cv.shape[:2]
        if max(h, w) < 800:
            factor = 800 / max(h, w)
            img_cv = cv2.resize(
                img_cv, None,
                fx=factor, fy=factor,
                interpolation=cv2.INTER_CUBIC
            )

        # ── OCR ──
        texto_final, score, rotacion = obtener_mejor_ocr(
            img_cv,
            es_cilindrico=modo_cilindrico.get()
        )

        if not texto_final.strip():
            texto_final = "No se detectó texto."

        text_box.delete(1.0, tk.END)
        modo_str = "cilíndrico" if modo_cilindrico.get() else "plano"
        text_box.insert(
            tk.END,
            f"Modo: {modo_str}\n"
            f"Variante elegida: {rotacion}\n"
            f"Puntaje combinado: {score:.2f}\n"
            f"{'─' * 60}\n"
            f"{texto_final}"
        )

    except Exception as e:
        text_box.delete(1.0, tk.END)
        text_box.insert(tk.END, f"Error:\n{e}")


# ── Widgets ──────────────────────────────────

frame_top = tk.Frame(root)
frame_top.pack(fill=tk.X, padx=10, pady=6)

btn = tk.Button(
    frame_top,
    text="📂  Cargar Imagen",
    command=cargar_imagen,
    height=2, width=22,
    font=("", 11)
)
btn.pack(side=tk.LEFT, padx=(0, 20))

chk = tk.Checkbutton(
    frame_top,
    text="Modo cilíndrico  (activa corrección de curvatura)",
    variable=modo_cilindrico,
    font=("", 11)
)
chk.pack(side=tk.LEFT)

# Imagen
image_label = tk.Label(root, bg="#f0f0f0", relief=tk.SUNKEN)
image_label.pack(fill=tk.X, padx=10, pady=4)

# Texto OCR con scrollbar
frame_txt = tk.Frame(root)
frame_txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

scrollbar = tk.Scrollbar(frame_txt)
scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

text_box = tk.Text(
    frame_txt,
    height=20, width=120,
    yscrollcommand=scrollbar.set,
    font=("Courier", 11),
    wrap=tk.WORD
)
text_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
scrollbar.config(command=text_box.yview)

root.mainloop()
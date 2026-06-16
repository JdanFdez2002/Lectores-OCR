import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from paddleocr import PaddleOCR
import cv2, numpy as np

ocr = PaddleOCR(use_textline_orientation=True, lang="es")

ANGULOS = [("0°", None), ("90°", cv2.ROTATE_90_CLOCKWISE),
           ("180°", cv2.ROTATE_180), ("270°", cv2.ROTATE_90_COUNTERCLOCKWISE)]

def preprocesar(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    _, clahe_bin = cv2.threshold(clahe.apply(g), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    nitida = cv2.addWeighted(g, 1.5, cv2.GaussianBlur(g, (0, 0), 3), -0.5, 0)
    bases = [("Original", img), ("Otsu", otsu), ("CLAHE", clahe_bin), ("Nítida", nitida)]
    return [(f"{nb} {na}", cv2.rotate(ib, r) if r else ib)
            for nb, ib in bases for na, r in ANGULOS]

def dewarp(img):
    h, w = img.shape[:2]; cx = w / 2.0; out = []
    for f in [0.2, 0.35, 0.5]:
        dx = int(w * f)
        M = cv2.getPerspectiveTransform(
            np.float32([[dx,0],[w-dx,0],[w,h],[0,h]]),
            np.float32([[0,0],[w,0],[w,h],[0,h]]))
        out.append((f"Trap-{int(f*100)}%", cv2.warpPerspective(img, M, (w, h))))
    for ins in [0.4, 0.7]:
        mx, my = np.zeros((h,w), np.float32), np.zeros((h,w), np.float32)
        for c in range(w):
            off = ins * cx * np.sin(np.pi * (c - cx) / w)
            mx[:, c] = c
            my[:, c] = np.clip(np.arange(h) - off * (1 - abs(c - cx) / cx), 0, h - 1)
        out.append((f"Log-{int(ins*100)}%", cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)))
    return out

def run_ocr(img):
    res = ocr.ocr(img)
    lineas = res[0] if res and res[0] else []
    texto = "\n".join(l[1][0] for l in lineas)
    conf  = sum(l[1][1] for l in lineas) / len(lineas) if lineas else 0
    chars = len(texto.replace(" ","").replace("\n",""))
    return texto, conf, chars

def score(conf, chars): return (chars ** 0.7) * (conf ** 1.3)

def mejor_ocr(img, cilindrico=False):
    candidatos = preprocesar(img)
    if cilindrico:
        candidatos += [(f"{nd}+{np_}", ip)
                       for nd, id_ in dewarp(img)
                       for np_, ip in preprocesar(id_)]
    mejor = max(candidatos, key=lambda x: score(*run_ocr(x[1])[1:]))
    texto, conf, chars = run_ocr(mejor[1])
    return texto, score(conf, chars), mejor[0]

# ── GUI ──────────────────────────────────────
root = tk.Tk()
root.title("Detector de Texto – Precintos")
root.geometry("1200x860")
root.resizable(True, True)
cilindrico = tk.BooleanVar()

def cargar():
    path = filedialog.askopenfilename(
        filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp")])
    if not path: return
    try:
        text_box.delete(1.0, tk.END)
        text_box.insert(tk.END, "Procesando…"); root.update()

        pil = Image.open(path); pil.thumbnail((900, 280))
        photo = ImageTk.PhotoImage(pil)
        img_lbl.config(image=photo); img_lbl.image = photo

        img = cv2.imread(path)
        if img is None: raise ValueError("No se pudo leer la imagen.")
        h, w = img.shape[:2]
        if max(h, w) < 800:
            f = 800 / max(h, w)
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)

        texto, sc, variante = mejor_ocr(img, cilindrico.get())
        text_box.delete(1.0, tk.END)
        text_box.insert(tk.END,
            f"Modo: {'cilíndrico' if cilindrico.get() else 'plano'}\n"
            f"Variante: {variante}\nPuntaje: {sc:.2f}\n{'─'*60}\n"
            f"{texto or 'No se detectó texto.'}")
    except Exception as e:
        text_box.delete(1.0, tk.END); text_box.insert(tk.END, f"Error:\n{e}")

frame_top = tk.Frame(root)
frame_top.pack(fill=tk.X, padx=10, pady=6)
tk.Button(frame_top, text="Cargar Imagen :3", command=cargar,
          height=2, width=22, font=("", 11)).pack(side=tk.LEFT, padx=(0, 20))
tk.Checkbutton(frame_top, text="Modo cilíndrico (activa corrección de curvatura)",
               variable=cilindrico, font=("", 11)).pack(side=tk.LEFT)

img_lbl = tk.Label(root, bg="#f0f0f0", relief=tk.SUNKEN)
img_lbl.pack(fill=tk.X, padx=10, pady=4)

frame_txt = tk.Frame(root)
frame_txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
sb = tk.Scrollbar(frame_txt); sb.pack(side=tk.RIGHT, fill=tk.Y)
text_box = tk.Text(frame_txt, height=20, width=120, yscrollcommand=sb.set,
                   font=("Courier", 11), wrap=tk.WORD)
text_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
sb.config(command=text_box.yview)

root.mainloop()
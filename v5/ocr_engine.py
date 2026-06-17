import cv2
import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from paddleocr import PaddleOCR

class OCREngine:
    def __init__(self, n_workers=4, umbral_fast=40.0):
        # Inicialización del modelo (Asegurado en CPU según tu script)
        self.ocr = PaddleOCR(use_textline_orientation=True, lang="es", use_gpu=False)
        self.ocr_lock = threading.Lock()
        
        self.n_workers = n_workers
        self.umbral_fast = umbral_fast
        self.ANGULOS = [
            ("0°",   None),
            ("90°",  cv2.ROTATE_90_CLOCKWISE),
            ("180°", cv2.ROTATE_180),
            ("270°", cv2.ROTATE_90_COUNTERCLOCKWISE)
        ]

    def a_bgr(self, img: np.ndarray) -> np.ndarray:
        """Garantiza que la imagen sea BGR uint8 de 3 canales para PaddleOCR."""
        if img is None or img.size == 0:
            return None
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    def preprocesar(self, img: np.ndarray) -> list:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        _, clahe_bin = cv2.threshold(clahe.apply(g), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        nitida = cv2.addWeighted(g, 1.5, cv2.GaussianBlur(g, (0, 0), 3), -0.5, 0)

        bases = [
            ("Original", img),
            ("Otsu",     cv2.cvtColor(otsu,     cv2.COLOR_GRAY2BGR)),
            ("CLAHE",    cv2.cvtColor(clahe_bin, cv2.COLOR_GRAY2BGR)),
            ("Nítida",   cv2.cvtColor(nitida,    cv2.COLOR_GRAY2BGR))
        ]

        return [(f"{nb} {na}", cv2.rotate(ib, r) if r else ib)
                for nb, ib in bases for na, r in self.ANGULOS]

    def dewarp(self, img: np.ndarray) -> list:
        h, w = img.shape[:2]
        cx = w / 2.0
        out = []
        
        for f in [0.2, 0.35, 0.5]:
            dx = int(w * f)
            M = cv2.getPerspectiveTransform(
                np.float32([[dx, 0], [w - dx, 0], [w, h], [0, h]]),
                np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
            out.append((f"Trap-{int(f*100)}%", cv2.warpPerspective(img, M, (w, h))))
            
        for ins in [0.4, 0.7]:
            mx, my = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
            for c in range(w):
                off = ins * cx * np.sin(np.pi * (c - cx) / w)
                mx[:, c] = c
                my[:, c] = np.clip(np.arange(h) - off * (1 - abs(c - cx) / cx), 0, h - 1)
            out.append((f"Log-{int(ins*100)}%",
                        cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)))
        return out

    def run_ocr(self, img: np.ndarray) -> tuple:
        img = self.a_bgr(img)
        if img is None:
            return "", 0.0, 0

        # Bloqueo seguro para prevenir fallos en la memoria del modelo compartida
        with self.ocr_lock:
            res = self.ocr.ocr(img)

        lineas = res[0] if res and res[0] else []
        texto = "\n".join(l[1][0] for l in lineas)
        conf = sum(l[1][1] for l in lineas) / len(lineas) if lineas else 0
        chars = len(texto.replace(" ", "").replace("\n", ""))
        return texto, conf, chars

    def score(self, conf: float, chars: int) -> float: 
        return (chars ** 0.7) * (conf ** 1.3)

    def obtener_mejor_ocr(self, img: np.ndarray, cilindrico: bool = False) -> tuple:
        # Fast-path evaluación inicial
        texto_r, conf_r, chars_r = self.run_ocr(img)
        sc_r = self.score(conf_r, chars_r)
        print(f"[Fast] Original 0° → score={sc_r:.2f}")
        
        if sc_r >= self.umbral_fast:
            print("→ Score suficiente, omitiendo variantes.")
            return texto_r, sc_r, "Original 0° (fast-path)"

        candidatos = self.preprocesar(img)
        if cilindrico:
            candidatos += [(f"{nd}+{np_}", ip)
                           for nd, id_ in self.dewarp(img)
                           for np_, ip in self.preprocesar(id_)]

        mejor = (texto_r, sc_r, "Original 0°")

        def evaluar(nombre, imagen):
            t, c, ch = self.run_ocr(imagen)
            s = self.score(c, ch)
            print(f"  {nombre:55s} | score={s:.2f}")
            return nombre, t, s

        # Planificación y balanceo mediante Pool Concurrente
        with ThreadPoolExecutor(max_workers=self.n_workers) as pool:
            futuros = {pool.submit(evaluar, n, i): n for n, i in candidatos}
            for futuro in as_completed(futuros):
                nombre, texto, sc = futuro.result()
                if sc > mejor[1]:
                    mejor = (texto, sc, nombre)

        print(f"\n→ Mejor: {mejor[2]}  (score={mejor[1]:.2f})")
        return mejor
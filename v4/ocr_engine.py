import cv2
import numpy as np
from paddleocr import PaddleOCR

class OCREngine:
    def __init__(self):
        self.ocr = PaddleOCR(use_textline_orientation=True, lang="es")
        self.ANGULOS = [
            ("0°", None), 
            ("90°", cv2.ROTATE_90_CLOCKWISE),
            ("180°", cv2.ROTATE_180), 
            ("270°", cv2.ROTATE_90_COUNTERCLOCKWISE)
        ]

    def preprocesar(self, img: np.ndarray) -> list[tuple[str, np.ndarray]]:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        _, clahe_bin = cv2.threshold(clahe.apply(g), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        nitida = cv2.addWeighted(g, 1.5, cv2.GaussianBlur(g, (0, 0), 3), -0.5, 0)
        
        bases = [("Original", img), ("Otsu", otsu), ("CLAHE", clahe_bin), ("Nítida", nitida)]
        return [(f"{nb} {na}", cv2.rotate(ib, r) if r else ib)
                for nb, ib in bases for na, r in self.ANGULOS]

    def dewarp(self, img: np.ndarray) -> list[tuple[str, np.ndarray]]:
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
            out.append((f"Log-{int(ins*100)}%", cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)))
            
        return out

    def run_ocr(self, img: np.ndarray) -> tuple[str, float, int]:
        res = self.ocr.ocr(img)
        lineas = res[0] if res and res[0] else []
        texto = "\n".join(l[1][0] for l in lineas)
        conf = sum(l[1][1] for l in lineas) / len(lineas) if lineas else 0
        chars = len(texto.replace(" ", "").replace("\n", ""))
        return texto, conf, chars

    def score(self, conf: float, chars: int) -> float: 
        return (chars ** 0.7) * (conf ** 1.3)

    def obtener_mejor_ocr(self, img: np.ndarray, cilindrico: bool = False) -> tuple[str, float, str]:
        candidatos = self.preprocesar(img)
        if cilindrico:
            candidatos += [(f"{nd}+{np_}", ip)
                           for nd, id_ in self.dewarp(img)
                           for np_, ip in self.preprocesar(id_)]

        # SOLUCIÓN DE RENDIMIENTO: Procesamos el OCR una sola vez por variante y guardamos todo en una tupla
        resultados_procesados = []
        for nombre, imagen in candidatos:
            texto, conf, chars = self.run_ocr(imagen)
            sc = self.score(conf, chars)
            resultados_procesados.append((sc, texto, nombre))

        # Buscamos el máximo basándonos directamente en el puntaje ya calculado
        mejor_score, mejor_texto, mejor_nombre = max(resultados_procesados, key=lambda x: x[0])
        
        return mejor_texto, mejor_score, mejor_nombre
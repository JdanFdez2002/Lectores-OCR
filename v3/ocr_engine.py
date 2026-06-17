import cv2
import numpy as np
from paddleocr import PaddleOCR

class OCREngine:
    def __init__(self):
        # Inicializa PaddleOCR una sola vez
        self.ocr = PaddleOCR(
            use_textline_orientation=True,
            lang="es"
        )

    def variantes_imagen(self, img: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Genera variantes de preprocesamiento para maximizar la legibilidad."""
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

    def dewarp_cilindrico(self, img: np.ndarray) -> list[tuple[str, np.ndarray]]:
        """Genera versiones 'aplanadas' para texto curvo en cilindros."""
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

        # Corrección por mapa de distorsión logarítmica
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

    def ocr_variante(self, img: np.ndarray) -> tuple[str, float, int]:
        """Ejecuta el OCR en una variante específica."""
        resultado = self.ocr.ocr(img)
        texto = ""
        score_total = 0
        cantidad = 0

        if resultado and resultado[0]:
            for linea in resultado[0]:
                texto += linea[1][0] + "\n"
                score_total += linea[1][1]
                cantidad += 1

        promedio = score_total / cancellation if cantidad > 0 else 0
        promedio = score_total / cantidad if cantidad > 0 else 0
        n_chars = len(texto.replace(" ", "").replace("\n", ""))
        return texto, promedio, n_chars

    def puntaje_combinado(self, confianza: float, n_chars: int) -> float:
        """Pondera exponencialmente longitud de caracteres y confianza de lectura."""
        return (n_chars ** 0.7) * (confianza ** 1.3)

    def obtener_mejor_ocr(self, img: np.ndarray, es_cilindrico: bool = False) -> tuple[str, float, str]:
        """Prueba todas las permutaciones de imagen y escoge la que tenga mayor score."""
        candidatos: list[tuple[str, np.ndarray]] = []

        # Variantes estándar
        candidatos.extend(self.variantes_imagen(img))

        # Variantes cilíndricas
        if es_cilindrico:
            for nombre_dw, img_dw in self.dewarp_cilindrico(img):
                for nombre_pp, img_pp in self.variantes_imagen(img_dw):
                    candidatos.append((f"{nombre_dw} + {nombre_pp}", img_pp))

        mejor_texto = ""
        mejor_score = -1.0
        mejor_nombre = ""

        log_lines = []
        for nombre, imagen in candidatos:
            texto, confianza, n_chars = self.ocr_variante(imagen)
            score = self.puntaje_combinado(confianza, n_chars)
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
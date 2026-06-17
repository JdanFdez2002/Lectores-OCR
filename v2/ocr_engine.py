import cv2
from paddleocr import PaddleOCR

class OCREngine:
    def __init__(self):
        self.ocr = PaddleOCR(
            use_textline_orientation=True,
            lang="es"
        )

    def obtener_mejor_ocr(self, img):
        """
        Prueba 4 rotaciones de la imagen y devuelve el texto de la que obtenga
        el mejor puntaje de confianza promedio.
        """
        rotaciones = [
            ("0°", img),
            ("90°", cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)),
            ("180°", cv2.rotate(img, cv2.ROTATE_180)),
            ("270°", cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE))
        ]

        mejor_texto = ""
        mejor_score = 0
        mejor_rotacion = ""

        for nombre, imagen_rotada in rotaciones:
            resultado = self.ocr.ocr(imagen_rotada)
            
            texto = ""
            score_total = 0
            cantidad = 0

            if resultado and resultado[0]:
                for linea in resultado[0]:
                    texto += linea[1][0] + "\n"
                    score_total += linea[1][1]
                    cantidad += 1

            promedio = score_total / cantidad if cantidad > 0 else 0
            print(f"Intento {nombre}: Confianza promedio = {promedio:.3f}")

            if promedio > mejor_score:
                mejor_score = promedio
                mejor_texto = texto
                mejor_rotacion = nombre

        return mejor_texto, mejor_score, mejor_rotacion
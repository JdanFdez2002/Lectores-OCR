from paddleocr import PaddleOCR
import cv2

ocr = PaddleOCR(
    lang="es",
    use_textline_orientation=False
)

img = cv2.imread("test.png")

result = ocr.ocr(img)

print(result)
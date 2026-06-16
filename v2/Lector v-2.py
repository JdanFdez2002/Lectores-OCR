import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
from paddleocr import PaddleOCR
import cv2


def obtener_mejor_ocr(img):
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

        resultado = ocr.ocr(imagen_rotada)

        texto = ""
        score_total = 0
        cantidad = 0

        if resultado and resultado[0]:

            for linea in resultado[0]:
                texto += linea[1][0] + "\n"
                score_total += linea[1][1]
                cantidad += 1

        promedio = score_total / cantidad if cantidad > 0 else 0

        print(f"{nombre}: {promedio:.3f}")

        if promedio > mejor_score:
            mejor_score = promedio
            mejor_texto = texto
            mejor_rotacion = nombre

    return mejor_texto, mejor_score, mejor_rotacion


# OCR
ocr = PaddleOCR(
    use_textline_orientation=True,
    lang="es"
)

# Ventana
root = tk.Tk()
root.title("Detector de Texto")
root.geometry("1200x800")


def cargar_imagen():
    file_path = filedialog.askopenfilename(
        filetypes=[("Imágenes", "*.png *.jpg *.jpeg")]
    )

    if not file_path:
        return

    try:
        # Mostrar imagen
        img = Image.open(file_path)

        # Limita el tamaño para que no tape el texto ni el botón
        img.thumbnail((800, 250))

        photo = ImageTk.PhotoImage(img)

        image_label.config(image=photo)
        image_label.image = photo

        # OCR
        img_cv = cv2.imread(file_path)

        texto_final, score, rotacion = obtener_mejor_ocr(img_cv)

        if texto_final.strip() == "":
            texto_final = "No se detectó texto."

        text_box.delete(1.0, tk.END)

        text_box.insert(
            tk.END,
            f"Rotación elegida: {rotacion}\n"
            f"Confianza promedio: {score:.2f}\n\n"
            f"{texto_final}"
        )

    except Exception as e:
        text_box.delete(1.0, tk.END)
        text_box.insert(tk.END, f"Error:\n{e}")


# FOTO
image_label = tk.Label(root)
image_label.pack(pady=10)

# TEXTO OCR
text_box = tk.Text(root, height=15, width=120)
text_box.pack(pady=10)

# BOTÓN
btn = tk.Button(
    root,
    text="Cargar Imagen",
    command=cargar_imagen,
    height=2,
    width=20
)
btn.pack(pady=10)

root.mainloop()
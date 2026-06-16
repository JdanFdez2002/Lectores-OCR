import os                       # Manejar carpetas
import tkinter as tk            # Da interfaz visual
from tkinter import filedialog  # Da interfaz visual
from PIL import Image, ImageTk  # Carga y muestra imágenes
from paddleocr import PaddleOCR # Extractor de texto
from datetime import datetime   # Da los timeStamp para los Outputs

# Funcion de guardado de lectura (Formato fecha, nombre, creacion del txt)
def guardar_resultado(texto):
    fecha = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    nombre_archivo = f"lectura_{fecha}.txt"
    ruta = os.path.join(OUTPUT_FOLDER, nombre_archivo)

    with open(ruta, "w", encoding="utf-8") as archivo:
        archivo.write(texto)
    return ruta

# Crear Carpeta salidas si no existe.
OUTPUT_FOLDER = "OUTPUTS"
if not os.path.exists(OUTPUT_FOLDER):
    os.makedirs(OUTPUT_FOLDER)

# OCR
ocr = PaddleOCR(
    use_textline_orientation=True,
    lang='es'
)

# Ventana
root = tk.Tk()
root.title("Detector de Texto")
root.geometry("900x700")

# Imagen
image_label = tk.Label(root)
image_label.pack(pady=10)

# Texto detectado
text_box = tk.Text(root, height=20, width=100)
text_box.pack(pady=10)

def cargar_imagen():
    file_path = filedialog.askopenfilename(
        filetypes=[("Imagenes", "*.png *.jpg *.jpeg")]
    )

    if not file_path:
        return

    # =========================
    # Mostrar imagen
    # =========================
    img = Image.open(file_path)
    img.thumbnail((600, 600))

    photo = ImageTk.PhotoImage(img)

    image_label.config(image=photo)
    image_label.image = photo

    # =========================
    # OCR
    # =========================
    try:
        resultados = ocr.ocr(file_path)

        texto_final = ""

        for linea in resultados[0]:

            texto = linea[1][0]
            score = linea[1][1]

            texto_final += f"{texto} ({score:.2f})\n"

        if texto_final.strip() == "":
            texto_final = "No se detectó texto."

        text_box.delete(1.0, tk.END)
        text_box.insert(tk.END, texto_final)
         
        guardar_resultado(texto_final) #Guardar el dato en la carpeta

    except Exception as e:
        text_box.delete(1.0, tk.END)
        text_box.insert(tk.END, f"Error:\n{e}")

# Botón
btn = tk.Button(
    root,
    text="Cargar Imagen",
    command=cargar_imagen,
    height=2,
    width=20
)

btn.pack(pady=10)

root.mainloop()
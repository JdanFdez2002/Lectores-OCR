# =============================
# Librerías
# =============================
import os
import tkinter as tk            # Interfaz gráfica (GUI)
from tkinter import filedialog  # Mostrar explorador de archivos nativo
from PIL import Image, ImageTk  # Carga, procesa y adapta imágenes para que sean compatibles con Tkinter
import funciones_OCR               # NUESTRO MÓDULO


# =============================
# Diseño de la Ventana (GUI)
# =============================
root = tk.Tk()
root.title("Lector v-1")  # Título superior de la ventana
root.geometry("900x700")         # Dimensiones de la ventana (Ancho x Alto) en píxeles
# Contenedor para mostrar la imagen seleccionada
image_label = tk.Label(root)
image_label.pack(pady=10)
# Caja de texto multilínea para presentar los resultados del OCR
text_box = tk.Text(root, height=20, width=100)
text_box.pack(pady=10)


# =============================
# Funciones de Interacción
# =============================
def cargar_imagen():
    file_path = filedialog.askopenfilename(filetypes=[("Imagenes", "*.png *.jpg *.jpeg")])  # Explorador de windows para buscar y seleccionar imagen condicionando formato de imagen
    if not file_path:
        return # En caso de que el usuario cancele o cierre el explorador de archivos

    # =========================
    # Mostrar imagen
    # =========================
    img = Image.open(file_path) # Abre la imagen desde la ruta obtenida
    img.thumbnail((600, 600))   # Escala la imagen a un tamaño máximo de 600x600 manteniendo su proporción
    photo = ImageTk.PhotoImage(img) # Transforma la imagen de Pillow a formato compatible con Tkinter
    image_label.config(image=photo) # Asigna la imagen al contenedor visual
    image_label.image = photo       # Guarda una referencia en memoria para evitar que Python la borre

    # =========================
    # OCR y Actualización
    # =========================
    try:
        # A QUÍ ESTÁ LA MAGIA: Llamamos a la lógica pesada que está en tu otro archivo
        texto_final = funciones.procesar_imagen_ocr(file_path)

        text_box.delete(1.0, tk.END)         # Limpia por completo la caja de texto
        text_box.insert(tk.END, texto_final) # Inserta el texto procesado por tu función externa
         
        # AQUÍ TAMBIÉN: Guardamos el archivo usando la función de funciones.py
        funciones.guardar_resultado(texto_final) 

    except Exception as e:
        # Control de errores en caso de fallos críticos del motor de IA o archivos corruptos
        text_box.delete(1.0, tk.END)
        text_box.insert(tk.END, f"Error:\n{e}")


# =============================
# Botón de activación
# =============================
btn = tk.Button(
    root,
    text="Cargar Imagen",
    command=cargar_imagen, # Enlaza el clic del botón directamente con la función ejecutora
    height=2,
    width=20
)
btn.pack(pady=10)


# =============================
# Encendido del Programa
# =============================
root.mainloop() # Mantiene la ventana abierta de manera persistente y escuchando clics
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2

class DetectorApp:
    def __init__(self, root, ocr_engine):
        self.root = root
        self.ocr_engine = ocr_engine
        
        # Configuración de la ventana principal
        self.root.title("Detector de Texto (PaddleOCR)")
        self.root.geometry("1200x800")
        
        self.crear_componentes()

    def crear_componentes(self):
        """Inicializa los botones, etiquetas y cajas de texto."""
        # Visualizador de imagen
        self.image_label = tk.Label(self.root)
        self.image_label.pack(pady=10)

        # Caja de texto para el resultado
        self.text_box = tk.Text(self.root, height=15, width=120)
        self.text_box.pack(pady=10)

        # Botón de acción
        self.btn_cargar = tk.Button(
            self.root,
            text="Cargar Imagen",
            command=self.cargar_imagen,
            height=2,
            width=20
        )
        self.btn_cargar.pack(pady=10)

    def cargar_imagen(self):
        """Maneja la selección de imagen, su visualización y la llamada al OCR."""
        file_path = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg")]
        )

        if not file_path:
            return

        try:
            # 1. Mostrar la vista previa de la imagen de forma segura
            img_pil = Image.open(file_path)
            img_pil.thumbnail((800, 250))  # Mantiene la proporción
            
            photo = ImageTk.PhotoImage(img_pil)
            self.image_label.config(image=photo)
            self.image_label.image = photo  # Evita que el recolector de basura la borre

            # 2. Procesar con OpenCV y pasar al motor OCR
            img_cv = cv2.imread(file_path)
            texto_final, score, rotacion = self.ocr_engine.obtener_mejor_ocr(img_cv)

            if not texto_final.strip():
                texto_final = "No se detectó texto."

            # 3. Mostrar resultados en la UI
            self.actualizar_texto(
                f"Rotación elegida: {rotacion}\n"
                f"Confianza promedio: {score:.2f}\n\n"
                f"{texto_final}"
            )

        except Exception as e:
            self.actualizar_texto(f"Error al procesar la imagen:\n{e}")

    def actualizar_texto(self, mensaje):
        """Función auxiliar para limpiar y escribir en la caja de texto."""
        self.text_box.delete(1.0, tk.END)
        self.text_box.insert(tk.END, mensaje)
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2

class DetectorApp:
    def __init__(self, root, ocr_engine):
        self.root = root
        self.ocr_engine = ocr_engine

        self.root.title("Detector de Texto – Precintos")
        self.root.geometry("1200x860")
        self.root.resizable(True, True)
        
        self.modo_cilindrico = tk.BooleanVar(value=False)
        
        self.crear_widgets()

    def crear_widgets(self):
        """Estructura todos los elementos en pantalla."""
        frame_top = tk.Frame(self.root)
        frame_top.pack(fill=tk.X, padx=10, pady=6)

        self.btn_cargar = tk.Button(
            frame_top,
            text="📂  Cargar Imagen",
            command=self.cargar_imagen,
            height=2, width=22,
            font=("", 11)
        )
        self.btn_cargar.pack(side=tk.LEFT, padx=(0, 20))

        self.chk_cilindrico = tk.Checkbutton(
            frame_top,
            text="Modo cilíndrico  (activa corrección de curvatura)",
            variable=self.modo_cilindrico,
            font=("", 11)
        )
        self.chk_cilindrico.pack(side=tk.LEFT)

        self.image_label = tk.Label(self.root, bg="#f0f0f0", relief=tk.SUNKEN)
        self.image_label.pack(fill=tk.X, padx=10, pady=4)

        frame_txt = tk.Frame(self.root)
        frame_txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        scrollbar = tk.Scrollbar(frame_txt)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.text_box = tk.Text(
            frame_txt,
            height=20, width=120,
            yscrollcommand=scrollbar.set,
            font=("Courier", 11),
            wrap=tk.WORD
        )
        self.text_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.text_box.yview)

    def cargar_imagen(self):
        """Dispara las acciones de carga de archivos y actualización."""
        file_path = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp")]
        )
        if not file_path:
            return

        try:
            self.limpiar_y_escribir("Procesando…")
            self.root.update()

            pil_img = Image.open(file_path)
            pil_img.thumbnail((900, 280))
            photo = ImageTk.PhotoImage(pil_img)
            self.image_label.config(image=photo)
            self.image_label.image = photo

            img_cv = cv2.imread(file_path)
            if img_cv is None:
                raise ValueError("No se pudo leer la imagen con OpenCV.")

            h, w = img_cv.shape[:2]
            if max(h, w) < 800:
                factor = 800 / max(h, w)
                img_cv = cv2.resize(
                    img_cv, None,
                    fx=factor, fy=factor,
                    interpolation=cv2.INTER_CUBIC
                )

            texto_final, score, variante = self.ocr_engine.obtener_mejor_ocr(
                img_cv,
                es_cilindrico=self.modo_cilindrico.get()
            )

            if not texto_final.strip():
                texto_final = "No se detectó texto."

            modo_str = "cilíndrico" if self.modo_cilindrico.get() else "plano"
            self.limpiar_y_escribir(
                f"Modo: {modo_str}\n"
                f"Variante elegida: {variante}\n"
                f"Puntaje combinado: {score:.2f}\n"
                f"{'─' * 60}\n"
                f"{texto_final}"
            )

        except Exception as e:
            self.limpiar_y_escribir(f"Error:\n{e}")

    def limpiar_y_escribir(self, mensaje):
        """Encapsula la limpieza y escritura de la caja de texto."""
        self.text_box.delete(1.0, tk.END)
        self.text_box.insert(tk.END, mensaje)
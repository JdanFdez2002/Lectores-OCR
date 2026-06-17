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
        self.cilindrico = tk.BooleanVar()
        
        self.crear_widgets()

    def crear_widgets(self):
        # Frame de controles superior
        frame_top = tk.Frame(self.root)
        frame_top.pack(fill=tk.X, padx=10, pady=6)
        
        tk.Button(frame_top, text="📂  Cargar Imagen", command=self.cargar,
                  height=2, width=22, font=("", 11)).pack(side=tk.LEFT, padx=(0, 20))
        
        tk.Checkbutton(frame_top, text="Modo cilíndrico (activa corrección de curvatura)",
                       variable=self.cilindrico, font=("", 11)).pack(side=tk.LEFT)

        # Panel de previsualización
        self.img_lbl = tk.Label(self.root, bg="#f0f0f0", relief=tk.SUNKEN)
        self.img_lbl.pack(fill=tk.X, padx=10, pady=4)

        # Panel de textos y barras de desplazamiento
        frame_txt = tk.Frame(self.root)
        frame_txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)
        
        sb = tk.Scrollbar(frame_txt)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.text_box = tk.Text(frame_txt, height=20, width=120, yscrollcommand=sb.set,
                                font=("Courier", 11), wrap=tk.WORD)
        self.text_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.config(command=self.text_box.yview)

    def cargar(self):
        path = filedialog.askopenfilename(
            filetypes=[("Imágenes", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp")])
        if not path: 
            return
            
        try:
            self.text_box.delete(1.0, tk.END)
            self.text_box.insert(tk.END, "Procesando…")
            self.root.update()

            # Renderizado inicial
            pil = Image.open(path)
            pil.thumbnail((900, 280))
            photo = ImageTk.PhotoImage(pil)
            self.img_lbl.config(image=photo)
            self.img_lbl.image = photo

            img = cv2.imread(path)
            if img is None: 
                raise ValueError("No se pudo leer la imagen.")
                
            h, w = img.shape[:2]
            if max(h, w) < 800:
                f = 800 / max(h, w)
                img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)

            # Ejecución del motor concurrente
            texto, sc, variante = self.ocr_engine.obtener_mejor_ocr(img, self.cilindrico.get())
            
            self.text_box.delete(1.0, tk.END)
            self.text_box.insert(tk.END,
                f"Modo: {'cilíndrico' if self.cilindrico.get() else 'plano'}\n"
                f"Variante: {variante}\nPuntaje: {sc:.2f}\n{'─'*60}\n"
                f"{texto or 'No se detectó texto.'}")
                
        except Exception as e:
            self.text_box.delete(1.0, tk.END)
            self.text_box.insert(tk.END, f"Error:\n{e}")
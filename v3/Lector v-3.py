import tkinter as tk
from ocr_engine import OCREngine
from gui import DetectorApp

def iniciar_programa():
    print("Iniciando componentes inteligentes de PaddleOCR...")
    
    # Instanciamos el core matemático y la UI por separado
    motor = OCREngine()
    root = tk.Tk()
    
    # Conectamos ambos componentes
    app = DetectorApp(root, motor)
    
    # Lanzamos el loop interactivo
    root.mainloop()

if __name__ == "__main__":
    iniciar_programa()
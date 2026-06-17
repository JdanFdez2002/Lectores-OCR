import tkinter as tk
from ocr_engine import OCREngine
from gui import DetectorApp

def ejecutar():
    print("Iniciando Lector Inteligente V2...")
    motor = OCREngine()
    root = tk.Tk()
    app = DetectorApp(root, motor)
    root.mainloop()

if __name__ == "__main__":
    ejecutar()
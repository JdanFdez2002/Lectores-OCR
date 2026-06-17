import tkinter as tk
from ocr_engine import OCREngine
from gui import DetectorApp

def ejecutar():
    print("Iniciando Lector de Máximo Rendimiento V2...")
    # Instanciamos configurando el número de hilos de trabajo paralelos si lo deseas
    motor = OCREngine(n_workers=4, umbral_fast=40.0)
    root = tk.Tk()
    app = DetectorApp(root, motor)
    root.mainloop()

if __name__ == "__main__":
    ejecutar()
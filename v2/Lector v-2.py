import tkinter as tk
from ocr_engine import OCREngine
from gui import DetectorApp

def main():
    print("Inicializando PaddleOCR... (esto puede tardar unos segundos)")
    # Instanciamos el motor de procesamiento
    motor_ocr = OCREngine()
    
    # Creamos la ventana de Tkinter
    root = tk.Tk()
    
    # Iniciamos la aplicación inyectándole el motor
    app = DetectorApp(root, motor_ocr)
    
    # Arrancamos el bucle principal
    root.mainloop()

if __name__ == "__main__":
    main()
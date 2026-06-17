
# =============================
# Librerías
# =============================
import os
from datetime import datetime   # Captura la fecha y hora actual del sistema
from paddleocr import PaddleOCR # Motor de IA para el Reconocimiento Óptico de Caracteres


# =============================
# Crear Carpeta de guardado
# =============================
# Nombre del directorio centralizado donde se almacenarán los reportes de texto
CARPETA_GUARDADO = "Historial" 

# Crear la carpeta si no existe
if not os.path.exists(CARPETA_GUARDADO):
    os.makedirs(CARPETA_GUARDADO)


# =============================
# Instanciar el modelo OCR
# =============================
ocr = PaddleOCR(use_textline_orientation=True, lang='es')  # (Rotar imagen T/F, Lenguaje de diccionario)


# =============================
# Funciones lógicas
# =============================

def guardar_resultado(texto):
    """
    Crea y escribe un archivo de texto (.txt) con el resultado del OCR.
    """

    fecha = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") # Timestamp
    nombre_archivo = f"lectura_{fecha}.txt" # Nombre del archivo txt
    ruta = os.path.join(CARPETA_GUARDADO, nombre_archivo) # Ruta compatible para Linux/Windows/MAC

    with open(ruta, "w", encoding="utf-8") as archivo: #Crea el archivo .txt y lo escribe
        archivo.write(texto)
    
    return ruta

def procesar_imagen_ocr(ruta_imagen):
    """
    Escaneo con PaddleOCR sobre imagen
    """
    resultados = ocr.ocr(ruta_imagen)  # Escaneo de la imagen, se almacena una lista con una lista por cada palabra detectada donde se contiene su posicion, texto leído y precisión
    texto_final = "" # Aqui guardamos lo que nos importa para presentar mas tarde

    for linea in resultados[0]: #Se usa resultados[0] para eliminar la "lista envoltorio"
        texto = linea[1][0] # Texto leído
        score = linea[1][1] # precisión
        texto_final += f"{texto} ({score:.2f})\n"

    if texto_final.strip() == "":
        texto_final = "No se detectó texto en la imagen." #En caso de que no se detecte nada xD
        
    return texto_final
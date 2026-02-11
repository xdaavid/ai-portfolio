import gradio as gr
import time
import torch
import json
import numpy as np
import cv2
from pathlib import Path
from PIL import Image, ImageDraw
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F

# Importamos la lógica de reentreno que creamos antes
import sys
sys.path.append(str(Path(__file__).parent)) # Añadir app/ al path
from src.retrain import run_retrain_pipeline

# --- RUTAS ---
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
SRC_DIR = BASE_DIR / "src"
DATA_DIR = BASE_DIR / "data"

NEW_IMAGES_DIR = DATA_DIR / "new_uploads" / "images"
NEW_ANN_DIR = DATA_DIR / "new_uploads" / "annotations"
NEW_ANN_PATH = NEW_ANN_DIR / "instances_new.json"

# Asegurar directorios
NEW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
NEW_ANN_DIR.mkdir(parents=True, exist_ok=True)

# Cargar Manifest para saber nombres de clases
with open(SRC_DIR / "subset_manifest.json") as f:
    manifest = json.load(f)
    # Invertir para buscar ID por Nombre: 'person' -> 1
    NAME_TO_COCO_ID = {v: k for k, v in manifest["contiguous_to_cat_id"].items()} # Esto usa el ID contiguo como key del dict name? No, hay que tener cuidado.
    # El manifest guarda: contiguous_to_name: {"1": "person"}
    # Necesitamos saber qué ID COCO usar. Usaremos el mapping del manifest.
    # contiguous_to_cat_id: {"1": 1, "2": 3, "3": 8} (Ejemplo: person, car, truck)
    CONTIGUOUS_TO_NAME = manifest["label_to_name"]
    # Crear lista para Dropdown
    CLASS_NAMES = list(CONTIGUOUS_TO_NAME.values())

# --- FUNCIONES DE INFERENCIA ---
def get_model():
    # 1. Ver cuál es el modelo activo
    active_json = MODELS_DIR / "active_model.json"
    model_name = "fasterrcnn_cpu_subset.pth"
    if active_json.exists():
        with open(active_json) as f: 
            model_name = json.load(f).get("active_model", model_name)
    
    path = MODELS_DIR / model_name
    num_classes = manifest["num_classes"]
    
    # 2. Cargar arquitectura
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    # 3. Cargar pesos
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, device, model_name

def predict(image, threshold=0.5):
    if image is None: return None, "Sube una imagen"
    
    model, device, model_name = get_model()
    img_tensor = F.to_tensor(image).to(device)
    
    with torch.no_grad():
        prediction = model([img_tensor])[0]
    
    # Dibujar cajas
    draw_img = image.copy()
    draw = ImageDraw.Draw(draw_img)
    
    boxes = prediction['boxes'].cpu().numpy()
    scores = prediction['scores'].cpu().numpy()
    labels = prediction['labels'].cpu().numpy()
    
    results_text = f"Modelo usado: {model_name}\n\n"
    
    for box, score, label in zip(boxes, scores, labels):
        if score >= threshold:
            x1, y1, x2, y2 = box
            label_name = CONTIGUOUS_TO_NAME.get(str(label), str(label))
            
            # Dibujar
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            draw.text((x1, y1), f"{label_name} {score:.2f}", fill="red")
            
            results_text += f"Detectado: {label_name} ({score:.2%})\n"
            
    return draw_img, results_text

# --- FUNCIONES DE ETIQUETADO Y GUARDADO ---

def process_and_save_data(editor_dict, class_name):
    print("--- INICIO DEBUG SAVE ---")
    try:
        # 1. Validación básica de entrada
        if editor_dict is None:
            print("Debug: editor_dict es None")
            return "⚠️ Error: No llegaron datos del editor."
        
        # En Gradio 6.x, a veces llega 'composite' si no se configura bien, 
        # pero con type="pil" debería ser un dict.
        if not isinstance(editor_dict, dict):
            print(f"Debug: Tipo inesperado {type(editor_dict)}")
            return f"⚠️ Error interno: Formato de editor incorrecto ({type(editor_dict)})."

        original_img = editor_dict.get("background")
        layers = editor_dict.get("layers")

        # 2. Validar imagen de fondo
        if original_img is None:
            print("Debug: background es None")
            return "⚠️ Error: No hay imagen de fondo. Sube una imagen primero."
        
        # 3. Validar dibujo (layers)
        if not layers:
            print("Debug: lista 'layers' vacía")
            return "⚠️ Error: No has dibujado nada. Usa el pincel para marcar el objeto."
        
        # Tomamos la primera capa (donde está el dibujo)
        mask = layers[0]
        
        if mask is None:
             print("Debug: La capa 0 es None")
             return "⚠️ Error: Capa de dibujo vacía."

        # 4. Procesamiento de la Máscara
        # Convertimos a numpy para OpenCV
        mask_np = np.array(mask)
        print(f"Debug: Shape de la máscara: {mask_np.shape}")

        # Lógica robusta para detectar dónde se pintó
        coords = None
        
        # Caso A: Imagen RGBA (Red, Green, Blue, Alpha) -> Lo normal en el pincel
        if mask_np.ndim == 3 and mask_np.shape[2] == 4:
            alpha_channel = mask_np[:, :, 3] # Canal de transparencia
            coords = cv2.findNonZero(alpha_channel)
            
        # Caso B: Imagen RGB (sin transparencia explícita, fondo negro)
        elif mask_np.ndim == 3 and mask_np.shape[2] == 3:
            mask_gray = cv2.cvtColor(mask_np, cv2.COLOR_RGB2GRAY)
            coords = cv2.findNonZero(mask_gray)
            
        # Caso C: Imagen en Escala de Grises (2D)
        elif mask_np.ndim == 2:
            coords = cv2.findNonZero(mask_np)
            
        else:
            return f"⚠️ Error: Formato de máscara desconocido {mask_np.shape}"

        if coords is None:
            print("Debug: coords es None (no se detectaron píxeles distintos de 0)")
            return "⚠️ Error: El dibujo parece estar vacío o es totalmente transparente."
        
        # 5. Calcular Bounding Box
        x, y, w, h = cv2.boundingRect(coords)
        print(f"Debug: Bbox encontrado: {x}, {y}, {w}, {h}")
        
        if w < 2 or h < 2:
             return "⚠️ Error: El dibujo es demasiado pequeño."

        # 6. Guardar Imagen
        timestamp = int(time.time()) # Asegúrate de importar time arriba o usar torch time
        file_name = f"retrain_{timestamp}.jpg"
        save_path = NEW_IMAGES_DIR / file_name
        
        # Convertir original a RGB y guardar
        if isinstance(original_img, np.ndarray):
            original_img = Image.fromarray(original_img)
        
        original_img.convert("RGB").save(save_path)
        print(f"Debug: Imagen guardada en {save_path}")

        # 7. Mapeo de Clases (Nombre -> ID)
        label_id = None
        for k, v in CONTIGUOUS_TO_NAME.items():
            if v == class_name:
                label_id = int(k)
                break
        
        if label_id is None:
             return f"⚠️ Error: No se encontró ID para la clase '{class_name}'."

        # Mapeo inverso: Label Contiguo -> COCO ID Real
        cat_id_real = None
        for real_id_str, cont_id in manifest["cat_id_to_contiguous"].items():
            if cont_id == label_id:
                cat_id_real = int(real_id_str)
                break
        
        # Fallback de seguridad: si no encuentra mapeo, usa el label_id (mejor que fallar)
        if cat_id_real is None:
            print("Debug: No se encontró mapeo inverso a COCO ID. Usando ID contiguo.")
            cat_id_real = label_id 

        # 8. Actualizar JSON
        new_entry = {
            "id": timestamp,
            "image_id": timestamp,
            "category_id": cat_id_real, 
            "bbox": [int(x), int(y), int(w), int(h)],
            "area": int(w*h),
            "iscrowd": 0
        }
        
        img_entry = {
            "id": timestamp,
            "file_name": file_name,
            "width": original_img.width,
            "height": original_img.height
        }
        
        data = {"images": [], "annotations": [], "categories": []}
        if NEW_ANN_PATH.exists():
            try:
                with open(NEW_ANN_PATH, "r") as f:
                    content = f.read()
                    if content.strip(): # Si no está vacío
                        data = json.loads(content)
            except Exception as e:
                print(f"Debug: Error leyendo JSON existente: {e}. Creando uno nuevo.")

        data.setdefault("images", []).append(img_entry)
        data.setdefault("annotations", []).append(new_entry)
        # Asegurar categorias si faltan
        if not data.get("categories"):
             # Copiar estructura mínima si se desea, o dejar vacío (el script de train usa el manifest)
             pass 
        
        with open(NEW_ANN_PATH, "w") as f:
            json.dump(data, f, indent=2)
            
        print("--- FIN DEBUG SAVE EXITOSO ---")
        return f"✅ Guardado Exitoso!\nImagen: {file_name}\nClase: {class_name} (ID: {cat_id_real})\nCaja: {x},{y},{w},{h}"

    except Exception as e:
        import traceback
        traceback.print_exc() # Imprime el error completo en la terminal
        return f"❌ Error Crítico: {str(e)}"

def trigger_retraining():
    return run_retrain_pipeline(epochs=1) # 1 Epoch como pediste

# --- INTERFAZ GRADIO ---
with gr.Blocks() as demo:
    gr.Markdown("# 🕵️ Detección de Objetos & Mejora Continua")
    
    with gr.Tabs():
        # TAB 1: PREDECIR
        with gr.TabItem("Inferencia"):
            with gr.Row():
                in_img = gr.Image(type="pil", label="Subir Imagen")
                out_img = gr.Image(type="pil", label="Detección")
            
            btn_predict = gr.Button("Predecir Objeto", variant="primary")
            out_text = gr.Textbox(label="Detalles")
            
            btn_predict.click(predict, inputs=[in_img], outputs=[out_img, out_text])
            
        # TAB 2: MEJORAR MODELO
        with gr.TabItem("Re-entrenar (Human in the loop)"):
            gr.Markdown("""
            **Instrucciones:**
            1. Sube una imagen donde el modelo falló o quieres reforzar.
            2. Usa el **Pincel (icono lápiz)** para pintar sobre el objeto.
            3. Selecciona la clase correcta.
            4. Click en 'Guardar Dato'.
            5. Click en 'Ejecutar Reentrenamiento'.
            """)
            
            with gr.Row():
                # --- CAMBIO AQUÍ: Usamos ImageEditor en vez de Image(tool='sketch') ---
                train_img = gr.ImageEditor(
                    type="pil", 
                    label="Dibuja sobre el objeto", 
                    brush=gr.Brush(colors=["#ff0000"], default_size=20) # Configuración del pincel
                )
                
                class_selector = gr.Dropdown(
                    choices=CLASS_NAMES, 
                    label="Clase Correcta", 
                    value=CLASS_NAMES[0] if CLASS_NAMES else None
                )
            
            btn_save = gr.Button("Guardar Dato para Entrenamiento")
            status_save = gr.Textbox(label="Estado de Datos")
            
            btn_save.click(process_and_save_data, inputs=[train_img, class_selector], outputs=[status_save])
            
            gr.Markdown("---")
            
            btn_train = gr.Button("🚀 Ejecutar Reentrenamiento (1 Epoch)", variant="stop")
            status_train = gr.Textbox(label="Resultado del Entrenamiento")
            
            btn_train.click(trigger_retraining, inputs=[], outputs=[status_train])

if __name__ == "__main__":
    demo.launch()
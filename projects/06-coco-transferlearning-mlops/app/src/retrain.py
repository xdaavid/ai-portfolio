# app/src/retrain.py

import json
import datetime
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as F
from PIL import Image

import mlflow
import mlflow.pytorch


# ============================================================
# RUTAS (robustas para: TrabajoIA/app/src/retrain.py)
# ============================================================
THIS_FILE = Path(__file__).resolve()
SRC_DIR = THIS_FILE.parent               # .../app/src
APP_DIR = THIS_FILE.parents[1]           # .../app
PROJECT_ROOT = THIS_FILE.parents[2]      # .../TrabajoIA

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

# Datos nuevos
NEW_IMAGES_DIR = DATA_DIR / "new_uploads" / "images"
NEW_ANN_PATH = DATA_DIR / "new_uploads" / "annotations" / "instances_new.json"

# Manifest: probamos ubicaciones típicas
MANIFEST_CANDIDATES = [
    PROJECT_ROOT / "subset_manifest.json",
    APP_DIR / "subset_manifest.json",
    SRC_DIR / "subset_manifest.json",
]


def _resolve_manifest_path() -> Path:
    for p in MANIFEST_CANDIDATES:
        if p.exists():
            return p
    return MANIFEST_CANDIDATES[0]  # para error claro


# ============================================================
# DATASET COCO SIMPLE
# ============================================================
class SimpleCocoDataset(Dataset):
    def __init__(self, img_info: dict, img_to_anns: dict, images_dir: Path, label_map: dict):
        self.img_info = img_info
        self.img_to_anns = img_to_anns
        self.images_dir = images_dir
        self.label_map = label_map
        self.ids = list(img_info.keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        info = self.img_info[img_id]
        path = self.images_dir / info["file_name"]

        image = Image.open(path).convert("RGB")
        anns = self.img_to_anns.get(img_id, [])

        boxes, labels = [], []
        for a in anns:
            cat_id = a.get("category_id", None)
            if cat_id is None or cat_id not in self.label_map:
                continue

            x, y, w, h = a["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(self.label_map[cat_id])

        if boxes:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
            }
        else:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
            }

        return F.to_tensor(image), target


def collate_fn(batch):
    return tuple(zip(*batch))


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================
# En app/src/retrain.py

# --- EN app/src/retrain.py ---

# Construimos la ruta ABSOLUTA a la base de datos para no fallar nunca
# .as_posix() convierte las barras invertidas de Windows (\) a normales (/) para que SQLite no falle
DB_PATH = PROJECT_ROOT / "mlflow.db"
TRACKING_URI_FINAL = f"sqlite:///{DB_PATH.as_posix()}"

def run_retrain_pipeline(
    epochs: int = 1,
    batch_size: int = 2,
    lr: float = 0.001,
    momentum: float = 0.9,
    experiment_name: str = "object_detection_retrain",
    registered_model_name: str = "IA_FINAL_Detector",
    mlflow_tracking_uri: str = TRACKING_URI_FINAL, # <--- USAMOS LA RUTA ABSOLUTA
    clean_incoming_after: bool = False,
    max_steps: int | None = None,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Imprimir para depurar (Verás esto en la terminal de la App)
    print(f"--- 🔍 MLflow conectando a: {mlflow_tracking_uri} ---")

    # ---------- Validaciones ----------
    manifest_path = _resolve_manifest_path()
    if not manifest_path.exists():
        return "ERROR: No encuentro subset_manifest.json."

    if not NEW_ANN_PATH.exists():
        return "No hay archivo instances_new.json. Sube y etiqueta imágenes primero."

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- MLflow setup (MODO DB) ----------
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    
    # ---------- Cargar Datos ----------
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    coco_id_to_contiguous = {int(k): int(v) for k, v in manifest["cat_id_to_contiguous"].items()}
    num_classes = int(manifest["num_classes"])

    with open(NEW_ANN_PATH, "r", encoding="utf-8") as f:
        new_coco = json.load(f)

    if not new_coco.get("images"):
        return "No hay imágenes nuevas para entrenar."

    img_info = {int(img["id"]): img for img in new_coco["images"]}
    img_to_anns = defaultdict(list)
    for ann in new_coco["annotations"]:
        img_to_anns[int(ann["image_id"])].append(ann)

    new_dataset = SimpleCocoDataset(
        img_info=img_info,
        img_to_anns=img_to_anns,
        images_dir=NEW_IMAGES_DIR,
        label_map=coco_id_to_contiguous,
    )
    
    # Workers en 0 para evitar bloqueos en Windows
    data_loader = DataLoader(
        new_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0
    )

    # ---------- Cargar Modelo Base ----------
    active_json = MODELS_DIR / "active_model.json"
    default_model_name = "fasterrcnn_cpu_subset.pth"
    model_name = default_model_name
    if active_json.exists():
        try:
            with open(active_json) as f: model_name = json.load(f).get("active_model", default_model_name)
        except: pass
    
    model_path = MODELS_DIR / model_name
    if not model_path.exists(): return f"ERROR: No encuentro modelo base {model_name}"

    # ---------- Entrenamiento ----------
    model = fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.train()
    
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)

    run_name = f"retrain_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # INICIO RUN CON MLFLOW
    try:
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_param("base_model", model_name)
            mlflow.log_param("epochs", epochs)
            mlflow.log_param("db_path_used", str(DB_PATH)) # Logueamos qué DB usamos para estar seguros
            
            final_loss = 0
            for epoch in range(epochs):
                total_loss = 0
                steps = 0
                for images, targets in data_loader:
                    images = [img.to(device) for img in images]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    loss_dict = model(images, targets)
                    losses = sum(loss for loss in loss_dict.values())
                    optimizer.zero_grad()
                    losses.backward()
                    optimizer.step()
                    total_loss += losses.item()
                    steps += 1
                final_loss = total_loss
                mlflow.log_metric("loss_epoch", total_loss, step=epoch)

            # Guardar .pth físico
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            new_model_name = f"model_v2_{timestamp}.pth"
            new_model_path = MODELS_DIR / new_model_name
            torch.save(model.state_dict(), new_model_path)

            with open(active_json, "w", encoding="utf-8") as f:
                json.dump({"active_model": new_model_name}, f, indent=2)

            # Loguear artefacto
            mlflow.log_artifact(str(new_model_path), artifact_path="weights")

            # REGISTRAR MODELO en la pestaña Models
            mlflow.pytorch.log_model(
                model,
                artifact_path="model",
                registered_model_name=registered_model_name
            )
            
            return (
                f"✅ Reentrenamiento y Registro Exitoso.\n"
                f"Versión Registrada: Ver pestaña Models\n"
                f"Archivo: {new_model_name}\n"
                f"DB usada: {DB_PATH.name}"
            )
    except Exception as e:
        print(f"Error detallado MLflow: {e}")
        return f"❌ Error MLflow: {str(e)}"
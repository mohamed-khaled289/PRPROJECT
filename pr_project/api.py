"""FruitLens API.  Run:  uvicorn api:app --host 0.0.0.0 --port 8000"""
import json
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from model import CLASSES, decide, extract, load_dataset, threshold

app = FastAPI(title="FruitLens API")
BASE = Path(__file__).parent
INFO = json.loads((BASE / "fruit_info.json").read_text(encoding="utf-8"))

# Train from the images in data/ at startup, like the Streamlit app does.
X, y = load_dataset(str(BASE / "data"))
LIMIT = threshold(X, y) if len(X) else 0

NOT_FOUND = {"status": "not_found", "title": "Fruit not found",
             "message": "This fruit isn't supported yet.",
             "hint": "We are working on adding more fruits to FruitLens."}


@app.get("/health")
def health():
    return {"status": "ok", "fruits": len(CLASSES), "training_images": len(X)}


@app.get("/fruits")
def fruits():
    return [INFO[c]["name"] for c in CLASSES]


@app.post("/classify")
def classify(image: UploadFile = File(...)):
    try:
        features = extract(image.file)
    except Exception:
        return JSONResponse(status_code=400, content={"status": "error", "message": "Could not read the image."})
    label, confidence = decide(features, X, y, LIMIT)
    if label == "Unknown":
        return NOT_FOUND
    return {"status": "ok", "fruit": INFO[label]["name"], "confidence": round(confidence, 1),
            "info": {k: v for k, v in INFO[label].items() if k != "name"}}

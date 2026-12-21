"""FruitLens API.  Run:  uvicorn api:app --host 0.0.0.0 --port 8000"""
import json
from io import BytesIO
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from model import CLASSES, decide, extract, load_dataset, threshold

app = FastAPI(title="FruitLens API")
INFO = json.loads(Path("fruit_info.json").read_text(encoding="utf-8"))

X, y = load_dataset()  # بيتحمّل مرة واحدة لما السيرفر يشتغل
if len(X) == 0:
    raise SystemExit("No training images found in the data folder.")
LIMIT = threshold(X, y)

NOT_FOUND = {"status": "not_found", "title": "Fruit not found",
             "message": "This fruit isn't supported yet.",
             "hint": "We are working on adding more fruits to FruitLens."}


@app.get("/health")
def health():
    return {"status": "ok", "fruits": len(CLASSES)}


@app.get("/fruits")
def fruits():
    return [INFO.get(c, {}).get("name", c) for c in CLASSES]


@app.post("/classify")
def classify(image: UploadFile = File(...)):
    try:
        features = extract(BytesIO(image.file.read()))
    except Exception:
        return JSONResponse(status_code=400,
                            content={"status": "error", "message": "Could not read the image."})
    label, confidence = decide(features, X, y, LIMIT)
    if label == "Unknown" or label not in INFO:
        return NOT_FOUND
    return {"status": "ok", "fruit": INFO[label]["name"], "confidence": round(float(confidence), 1),
            "info": {k: v for k, v in INFO[label].items() if k != "name"}}
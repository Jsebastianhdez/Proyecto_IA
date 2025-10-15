from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import os
import joblib
from backend.train_model import entrenar_modelo

# 🚀 Crear app FastAPI
app = FastAPI(title="API Mapa de Riesgo")

# 🔓 Permitir conexión desde cualquier origen (para el frontend React)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 📁 Rutas de archivos
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "events.json")
MODEL_PATH = os.path.join(BASE_DIR, "model", "modelo_riesgo.pkl")


# ✅ Endpoint base
@app.get("/")
def home():
    return {"mensaje": "✅ Backend funcionando correctamente"}

# 📡 Endpoint: obtener datos
@app.get("/data")
def get_data():
    """Devuelve los eventos del archivo JSON."""
    try:
        df = pd.read_json(DATA_PATH)
        return df.to_dict(orient="records")
    except Exception as e:
        return {"error": str(e)}

# 🧠 Endpoint: entrenar modelo IA
@app.post("/train")
def train_model():
    """Entrena el modelo con los datos actuales."""
    try:
        model = entrenar_modelo(DATA_PATH)
        return {"mensaje": "✅ Modelo entrenado correctamente"}
    except Exception as e:
        return {"error": str(e)}

# 📈 Modelo de entrada para predicciones
class PrediccionEntrada(BaseModel):
    lat: float
    lon: float
    año: int
    mes: int

# 🔮 Endpoint: predecir nivel de riesgo
@app.post("/predict")
def predict(data: PrediccionEntrada):
    """Predice el nivel de riesgo para una ubicación y periodo."""
    if not os.path.exists(MODEL_PATH):
        return {"error": "El modelo no está entrenado todavía. Usa /train primero."}
    
    try:
        model = joblib.load(MODEL_PATH)
        df = pd.DataFrame([[data.año, data.mes, data.lat, data.lon]], columns=["año", "mes", "lat", "lon"])
        pred = model.predict(df)[0]
        return {"riesgo_predicho": float(pred)}
    except Exception as e:
        return {"error": str(e)}

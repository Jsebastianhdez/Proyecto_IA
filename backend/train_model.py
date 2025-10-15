import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

MODEL_PATH = "./backend/model/modelo_riesgo.pkl"

def entrenar_modelo(data_path=None):
    """
    Entrena un modelo de predicción de riesgo de delitos usando datos de eventos individuales.
    Si no existe 'crime_count', se agrupan los eventos por fecha y coordenadas.
    """
    # 📁 Resolver ruta del archivo
    if data_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        data_path = os.path.join(base_dir, "data", "events.json")

    print(f"📂 Buscando archivo en: {data_path}")

    # 1️⃣ Leer datos
    try:
        df = pd.read_json(data_path)
    except Exception as e:
        raise RuntimeError(f"Error al leer el archivo de datos: {e}")

    # 2️⃣ Si no existe 'crime_count', agrupar para generarlo
    if "crime_count" not in df.columns:
        print("⚙️  No se encontró 'crime_count'. Agrupando datos...")
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = (
            df.groupby(["datetime", "lat", "lon"])
            .size()
            .reset_index(name="crime_count")
        )

    # 3️⃣ Validar columnas necesarias
    columnas_necesarias = {"datetime", "lat", "lon", "crime_count"}
    if not columnas_necesarias.issubset(df.columns):
        raise ValueError(f"Faltan columnas en los datos. Se esperaban: {columnas_necesarias}")

    # 4️⃣ Preprocesamiento
    df["datetime"] = pd.to_datetime(df["datetime"])
    df["año"] = df["datetime"].dt.year
    df["mes"] = df["datetime"].dt.month

    X = df[["año", "mes", "lat", "lon"]]
    y = df["crime_count"]

    # 5️⃣ Entrenar modelo
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    # 6️⃣ Guardar modelo
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, "model")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "modelo_riesgo.pkl")
    joblib.dump(model, model_path)

    print(f"✅ Modelo entrenado y guardado en: {model_path}")
    return model

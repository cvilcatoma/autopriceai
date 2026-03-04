from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
import joblib
import pandas as pd
from sklearn.metrics import r2_score
from fastapi.staticfiles import StaticFiles



app = FastAPI(title="Predicción de Precio Auto Usado")
templates = Jinja2Templates(directory="templates")

app.mount("/static", StaticFiles(directory="static"), name="static")

# Carga el pipeline entrenado (modelo + encoder + preprocesamiento)
MODEL_PATH = "modelo_precio_auto.joblib"
model = joblib.load(MODEL_PATH)

# ---- Calcular R2 del modelo (una sola vez) ----
# Si por alguna razón no se encuentra el archivo, no rompe la app.
R2_SCORE = None
try:
    test_df = pd.read_csv("autos_usados_test.csv")
    X_test = test_df.drop(columns=["precio"])
    y_test = test_df["precio"]
    y_pred_test = model.predict(X_test)
    R2_SCORE = round(r2_score(y_test, y_pred_test), 4)
except Exception:
    R2_SCORE = None

# --------- API (JSON) ----------
class AutoEntrada(BaseModel):
    marca: str = Field(..., examples=["Toyota"])
    anio: int = Field(..., ge=1980, le=2026, examples=[2020])
    kilometraje: int = Field(..., ge=0, le=500000, examples=[60000])
    choques: int = Field(..., ge=0, le=1, examples=[0])  # 0=No, 1=Sí


@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    marcas = [
        "Toyota", "Honda", "Ford", "Chevrolet", "Nissan", "Hyundai",
        "Kia", "Volkswagen", "Mazda", "BMW", "Mercedes", "Audi"
    ]
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "marcas": marcas, "resultado": None, "r2": R2_SCORE}
    )


@app.post("/predict_web", response_class=HTMLResponse)
def predict_web(
    request: Request,
    marca: str = Form(...),
    anio: int = Form(...),
    kilometraje: int = Form(...),
    choques: int = Form(...),
):
    df = pd.DataFrame([{
        "id": 0,  # el modelo fue entrenado con 'id'; le pasamos uno dummy
        "marca": marca,
        "anio": anio,
        "kilometraje": kilometraje,
        "choques": choques
    }])

    pred = float(model.predict(df)[0])

    marcas = [
        "Toyota", "Honda", "Ford", "Chevrolet", "Nissan", "Hyundai",
        "Kia", "Volkswagen", "Mazda", "BMW", "Mercedes", "Audi"
    ]

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "marcas": marcas,
            "resultado": round(pred, 2),
            "form": {
                "marca": marca,
                "anio": anio,
                "kilometraje": kilometraje,
                "choques": choques
            },
            "r2": R2_SCORE
        }
    )


@app.post("/predict")
def predict_api(auto: AutoEntrada):
    df = pd.DataFrame([{
        "id": 0,
        "marca": auto.marca,
        "anio": auto.anio,
        "kilometraje": auto.kilometraje,
        "choques": auto.choques
    }])

    pred = float(model.predict(df)[0])
    return {"precio_estimado": round(pred, 2), "r2_modelo": R2_SCORE}

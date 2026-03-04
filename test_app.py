"""
Tests automáticos para la API de predicción de precios de autos.
Estos tests se ejecutan automáticamente en cada push via GitHub Actions (CI/CD).
"""
import pytest
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score
import joblib
import os


# ─────────────────────────────────────────────
# TESTS DEL MODELO ML
# ─────────────────────────────────────────────

class TestModeloML:
    """Valida que el modelo de ML cumple estándares de calidad mínimos."""

    def test_datos_train_existen(self):
        """El dataset de entrenamiento debe existir."""
        assert os.path.exists("autos_usados_train.csv"), \
            "❌ No se encontró autos_usados_train.csv"

    def test_datos_test_existen(self):
        """El dataset de prueba debe existir."""
        assert os.path.exists("autos_usados_test.csv"), \
            "❌ No se encontró autos_usados_test.csv"

    def test_columnas_correctas(self):
        """El dataset debe tener las columnas esperadas."""
        df = pd.read_csv("autos_usados_train.csv")
        columnas_requeridas = {"id", "marca", "anio", "kilometraje", "choques", "precio"}
        assert columnas_requeridas.issubset(set(df.columns)), \
            f"❌ Faltan columnas. Encontradas: {df.columns.tolist()}"

    def test_sin_valores_nulos(self):
        """El dataset no debe tener valores nulos."""
        df = pd.read_csv("autos_usados_train.csv")
        nulos = df.isnull().sum().sum()
        assert nulos == 0, f"❌ Se encontraron {nulos} valores nulos en el dataset"

    def test_precio_positivo(self):
        """Todos los precios deben ser mayores a 0."""
        df = pd.read_csv("autos_usados_train.csv")
        assert (df["precio"] > 0).all(), "❌ Existen precios negativos o cero"

    def test_anio_rango_valido(self):
        """Los años deben estar en un rango razonable."""
        df = pd.read_csv("autos_usados_train.csv")
        assert df["anio"].between(1980, 2026).all(), \
            "❌ Existen años fuera del rango válido (1980-2026)"

    def test_kilometraje_positivo(self):
        """El kilometraje no puede ser negativo."""
        df = pd.read_csv("autos_usados_train.csv")
        assert (df["kilometraje"] >= 0).all(), "❌ Existen kilometrajes negativos"

    def test_choques_binario(self):
        """El campo choques solo debe tener valores 0 o 1."""
        df = pd.read_csv("autos_usados_train.csv")
        valores_validos = set(df["choques"].unique())
        assert valores_validos.issubset({0, 1}), \
            f"❌ Campo 'choques' tiene valores inesperados: {valores_validos}"


class TestPipelineEntrenamiento:
    """Valida que el pipeline de entrenamiento funciona correctamente."""

    @pytest.fixture(scope="class")
    def pipeline_entrenado(self):
        """Entrena un pipeline de prueba para los tests."""
        train_df = pd.read_csv("autos_usados_train.csv")
        X_train = train_df.drop(columns=["precio"])
        y_train = train_df["precio"]

        preprocessor = ColumnTransformer(transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["marca"]),
            ("num", "passthrough", ["anio", "kilometraje", "choques"]),
        ])
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=100, random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        return pipeline

    def test_r2_minimo_aceptable(self, pipeline_entrenado):
        """El modelo debe tener R² >= 0.85 para ser considerado válido."""
        test_df = pd.read_csv("autos_usados_test.csv")
        X_test = test_df.drop(columns=["precio"])
        y_test = test_df["precio"]
        y_pred = pipeline_entrenado.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        assert r2 >= 0.85, \
            f"❌ R² del modelo es {r2:.4f}, por debajo del mínimo aceptable (0.85)"

    def test_prediccion_toyota_2020(self, pipeline_entrenado):
        """Una predicción concreta debe retornar un precio positivo y razonable."""
        nuevo = pd.DataFrame([{
            "id": 9999,
            "marca": "Toyota",
            "anio": 2020,
            "kilometraje": 60000,
            "choques": 0
        }])
        precio = pipeline_entrenado.predict(nuevo)[0]
        assert precio > 0, "❌ El precio predicho debe ser positivo"
        assert precio < 200000, f"❌ Precio fuera de rango razonable: {precio}"

    def test_auto_con_choque_menor_precio(self, pipeline_entrenado):
        """Un auto con choque debe tener menor precio que uno sin choque (mismas variables)."""
        base = {"id": 1, "marca": "Honda", "anio": 2019, "kilometraje": 50000}
        sin_choque = pipeline_entrenado.predict(pd.DataFrame([{**base, "choques": 0}]))[0]
        con_choque = pipeline_entrenado.predict(pd.DataFrame([{**base, "choques": 1}]))[0]
        assert sin_choque > con_choque, \
            "❌ Un auto sin choque debería valer más que uno con choque"

    def test_auto_nuevo_mayor_precio(self, pipeline_entrenado):
        """Un auto más nuevo debe valer más que uno más viejo (mismo modelo y km)."""
        base = {"id": 1, "marca": "Toyota", "kilometraje": 50000, "choques": 0}
        nuevo = pipeline_entrenado.predict(pd.DataFrame([{**base, "id": 1, "anio": 2022}]))[0]
        viejo = pipeline_entrenado.predict(pd.DataFrame([{**base, "id": 2, "anio": 2015}]))[0]
        assert nuevo > viejo, \
            "❌ Un auto más nuevo debería tener mayor precio"

    def test_guardar_y_cargar_modelo(self, pipeline_entrenado, tmp_path):
        """El modelo debe poder guardarse y cargarse con joblib sin pérdida."""
        ruta = tmp_path / "modelo_test.joblib"
        joblib.dump(pipeline_entrenado, ruta)
        modelo_cargado = joblib.load(ruta)

        nuevo = pd.DataFrame([{
            "id": 0, "marca": "Ford", "anio": 2018,
            "kilometraje": 80000, "choques": 0
        }])
        pred_original = pipeline_entrenado.predict(nuevo)[0]
        pred_cargado = modelo_cargado.predict(nuevo)[0]
        assert abs(pred_original - pred_cargado) < 0.01, \
            "❌ El modelo cargado da predicciones distintas al original"


class TestAPIEndpoints:
    """Valida los endpoints de la API FastAPI."""

    @pytest.fixture(scope="class")
    def client(self):
        """Crea un cliente de prueba para la API."""
        # Entrenamos y guardamos el modelo antes de iniciar la app
        train_df = pd.read_csv("autos_usados_train.csv")
        X_train = train_df.drop(columns=["precio"])
        y_train = train_df["precio"]

        preprocessor = ColumnTransformer(transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["marca"]),
            ("num", "passthrough", ["anio", "kilometraje", "choques"]),
        ])
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(n_estimators=50, random_state=42))
        ])
        pipeline.fit(X_train, y_train)
        joblib.dump(pipeline, "modelo_precio_auto.joblib")

        from fastapi.testclient import TestClient
        from app import app
        return TestClient(app)

    def test_home_retorna_200(self, client):
        """La página principal debe responder con código 200."""
        response = client.get("/")
        assert response.status_code == 200, \
            f"❌ Home retornó {response.status_code}, se esperaba 200"

    def test_predict_api_retorna_precio(self, client):
        """El endpoint /predict debe retornar un precio estimado."""
        payload = {
            "marca": "Toyota",
            "anio": 2020,
            "kilometraje": 60000,
            "choques": 0
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200, \
            f"❌ /predict retornó {response.status_code}"
        data = response.json()
        assert "precio_estimado" in data, "❌ Respuesta no contiene 'precio_estimado'"
        assert data["precio_estimado"] > 0, "❌ El precio estimado debe ser positivo"

    def test_predict_api_validacion_anio(self, client):
        """El endpoint debe rechazar años fuera del rango válido."""
        payload = {
            "marca": "Toyota",
            "anio": 1800,  # año inválido
            "kilometraje": 60000,
            "choques": 0
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422, \
            "❌ Debería rechazar un año inválido con código 422"

    def test_predict_web_retorna_html(self, client):
        """El endpoint web debe retornar HTML con el resultado."""
        response = client.post("/predict_web", data={
            "marca": "Honda",
            "anio": 2019,
            "kilometraje": 45000,
            "choques": 0
        })
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "precio" in response.text.lower() or "$" in response.text

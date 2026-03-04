# 🚗 AutoPrice AI — Predicción de Precio de Autos Usados

![CI/CD Pipeline](https://github.com/TU_USUARIO/autopriceai/actions/workflows/ci-cd.yml/badge.svg)

API REST con Machine Learning para predecir el precio de autos usados,
construida con **FastAPI**, **Scikit-learn** y desplegada con un pipeline
**CI/CD automatizado en GitHub Actions**.

---

## 🏗️ Arquitectura del proyecto

```
autopriceai/
├── .github/
│   └── workflows/
│       └── ci-cd.yml          ← Pipeline CI/CD (GitHub Actions)
├── static/
│   └── styles.css             ← Estilos del frontend
├── templates/
│   └── index.html             ← Interfaz web (Jinja2)
├── app.py                     ← API FastAPI
├── train_and_save_model.py    ← Entrenamiento y serialización del modelo
├── test_app.py                ← Tests automáticos (pytest)
├── autos_usados_train.csv     ← Dataset de entrenamiento
├── autos_usados_test.csv      ← Dataset de prueba
└── requirements.txt           ← Dependencias
```

---

## 🔄 Pipeline CI/CD

Cada vez que se hace un `push` o `pull request` a `main`, GitHub Actions ejecuta automáticamente:

```
Push/PR al repo
      │
      ▼
┌─────────────────┐
│ 1. Calidad      │  Verifica sintaxis Python con Flake8
│    de Código    │
└────────┬────────┘
         │ ✅ pasa
         ▼
┌─────────────────┐
│ 2. Tests        │  Ejecuta 14 tests automáticos con pytest
│    Automáticos  │  Genera reporte de cobertura de código
└────────┬────────┘
         │ ✅ pasa
         ▼
┌─────────────────┐
│ 3. Validación   │  Entrena el modelo y verifica R² >= 0.85
│    del Modelo   │  Gate de calidad: bloquea si el modelo es malo
└────────┬────────┘
         │ ✅ pasa
         ▼
┌─────────────────┐
│ 4. Resumen      │  Muestra estado final del pipeline
│    del Pipeline │
└─────────────────┘
```

### Métricas de calidad del modelo (GATE)
| Métrica | Valor obtenido | Mínimo requerido |
|---------|---------------|-----------------|
| R² Score | ~0.95 | 0.85 |
| MAE | ~$1,200 | — |

---

## 🚀 Instalación local

```bash
# 1. Clonar el repositorio
git clone https://github.com/TU_USUARIO/autopriceai.git
cd autopriceai

# 2. Crear entorno virtual
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Instalar dependencias
pip install -r requirements.txt
pip install pytest httpx   # para los tests

# 4. Entrenar el modelo
python train_and_save_model.py

# 5. Ejecutar la API
uvicorn app:app --reload
```

Abre tu navegador en: **http://localhost:8000**

---

## 🧪 Ejecutar tests localmente

```bash
pytest test_app.py -v
```

Verás algo como:
```
test_app.py::TestModeloML::test_datos_train_existen          PASSED
test_app.py::TestModeloML::test_columnas_correctas           PASSED
test_app.py::TestPipelineEntrenamiento::test_r2_minimo       PASSED
test_app.py::TestAPIEndpoints::test_predict_api_retorna_precio PASSED
...
14 passed in 12.3s
```

---

## 📡 Uso de la API

### Endpoint web (interfaz gráfica)
```
GET  http://localhost:8000/       → Formulario web
POST http://localhost:8000/predict_web → Resultado en pantalla
```

### Endpoint REST (JSON)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"marca": "Toyota", "anio": 2020, "kilometraje": 60000, "choques": 0}'
```

Respuesta:
```json
{
  "precio_estimado": 18450.75,
  "r2_modelo": 0.9512
}
```

### Documentación interactiva (Swagger)
```
http://localhost:8000/docs
```

---

## 🤖 Modelo de Machine Learning

- **Algoritmo:** Random Forest Regressor (500 estimadores)
- **Variables de entrada:** marca, año, kilometraje, choques
- **Variable de salida:** precio estimado en USD
- **Preprocesamiento:** OneHotEncoder para marca + passthrough para numéricas
- **Serialización:** joblib
- **R² ≈ 0.95** — Alta capacidad predictiva

---

## 👨‍💻 Autor

**Carlos Eugenio Vilcatoma Ocaña**  
Ingeniero de Sistemas | IT Manager | AI & Cloud Expert  
[LinkedIn](https://www.linkedin.com/in/carlos-eugenio-vilcatoma-ocaña-81b89550)

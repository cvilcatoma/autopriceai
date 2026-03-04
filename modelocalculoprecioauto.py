# 2. Preparar el modelo en Python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

#3. Cargar los datos
df = pd.read_csv("autos_usados.csv")

X = df.drop("precio", axis=1)
y = df["precio"]

#4. División entrenamiento / prueba
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

#5. Preprocesamiento + modelo (Pipeline)

categorical_features = ["marca"]
numeric_features = ["anio", "kilometraje", "choques"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

# 6. Entrenamento
pipeline.fit(X_train, y_train)

#7. Evaluación del modelo

y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Error absoluto medio (MAE):", mae)
print("R2 Score:", r2)

# 8. Predicción de un auto nuevo

nuevo_auto = pd.DataFrame({
    "marca": ["Toyota"],
    "anio": [2019],
    "kilometraje": [45000],
    "choques": [0]
})

precio_estimado = pipeline.predict(nuevo_auto)
print("Precio estimado:", precio_estimado[0])

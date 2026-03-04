import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

train_df = pd.read_csv("autos_usados_train.csv")
test_df  = pd.read_csv("autos_usados_test.csv")

X_train = train_df.drop(columns=["precio"])
y_train = train_df["precio"]

X_test = test_df.drop(columns=["precio"])
y_test = test_df["precio"]

# columnas
categorical_features = ["marca"]
numeric_features = ["anio", "kilometraje", "choques"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features)
    ]
)

model = RandomForestRegressor(
    n_estimators=500,
    random_state=42
)

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", model)
])

pipeline.fit(X_train, y_train)

y_pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MAE:", round(mae, 2))
print("R2:", round(r2, 4))

# ver algunas predicciones vs reales
comparacion = test_df[["precio"]].copy()
comparacion["predicho"] = y_pred.round(0).astype(int)
comparacion["error"] = comparacion["precio"] - comparacion["predicho"]
print(comparacion.head(10))


nuevo = pd.DataFrame([{
    "id": 9999,
    "marca": "Toyota",
    "anio": 2020,
    "kilometraje": 60000,
    "choques": 0
}])

print("Precio estimado:", pipeline.predict(nuevo)[0])

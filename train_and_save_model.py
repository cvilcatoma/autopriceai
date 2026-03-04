import pandas as pd
import joblib

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

def main():
    train_df = pd.read_csv("autos_usados_train.csv")

    X_train = train_df.drop(columns=["precio"])
    y_train = train_df["precio"]

    categorical_features = ["marca"]
    numeric_features = ["anio", "kilometraje", "choques"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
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

    joblib.dump(pipeline, "modelo_precio_auto.joblib")
    print("✅ Modelo guardado como: modelo_precio_auto.joblib")

if __name__ == "__main__":
    main()

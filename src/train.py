import yaml
import joblib
import numpy as np

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.preprocessing import load_data, preprocess_data
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("RetailSales_Experiment")

mlflow.sklearn.autolog()
# --------------------------------------------------
# 1. Load configuration
# --------------------------------------------------

with open("config/config.yaml", "r") as file:
    config = yaml.safe_load(file)

raw_path = config["data"]["raw_path"]
target_column = config["data"]["target_column"]

test_size = config["training"]["test_size"]
random_state = config["training"]["random_state"]
algorithm = config["training"]["algorithm"]

model_path = config["model"]["save_path"]

# --------------------------------------------------
# 2. Load and split dataset
# --------------------------------------------------

df = load_data(raw_path)

X_train, X_test, y_train, y_test = preprocess_data(
    df, target_column, test_size, random_state
)

# --------------------------------------------------
# 3. Identify feature columns
# --------------------------------------------------

numeric_features = X_train.select_dtypes(include=np.number).columns.tolist()
categorical_features = X_train.select_dtypes(include=["object", "str"]).columns.tolist()

# --------------------------------------------------
# 4. Build preprocessing pipeline
# --------------------------------------------------

numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# --------------------------------------------------
# 5. Select algorithm and build ML pipeline
# --------------------------------------------------

if algorithm == "LinearRegression":
    regressor = LinearRegression()
else:
    raise ValueError("Unsupported algorithm")

model = Pipeline(steps=[("preprocessor", preprocessor), ("regressor", regressor)])

# --------------------------------------------------
# 6. Train model
# --------------------------------------------------

model.fit(X_train, y_train)

print("\nModel training completed")

# --------------------------------------------------
# 7. Evaluate model
# --------------------------------------------------

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# --------------------------------------------------
# 8. Save model locally
# --------------------------------------------------

Path(model_path).parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, model_path)

# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nModel Evaluation Results")
print("------------------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2:", round(r2, 4))
print("\nLocal Model Saved:", model_path)

# model_io.py
import json
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from typing import Tuple, Dict, Any

def cargar_artefactos(
    booster_path: str,
    meta_path: str,
    imputer_path: str,
) -> Tuple[xgb.Booster, Dict[str, Any], Any]:
    """Carga booster nativo de XGBoost (.json), metadatos y el imputer."""
    with open(meta_path, "r") as f:
        meta = json.load(f)
    booster = xgb.Booster()
    booster.load_model(booster_path)
    imputer = joblib.load(imputer_path)
    return booster, meta, imputer

def validar_y_ordenar(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Valida columnas requeridas y reordena/selecciona al orden de entrenamiento."""
    faltan = [c for c in features if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas necesarias: {faltan}")
    # Extra: descartar columnas sobrantes y reordenar
    X = df[features].copy()
    return X

def preprocesar_imputar(X: pd.DataFrame, imputer) -> pd.DataFrame:
    """Aplica el mismo imputador que en entrenamiento y castea a float32."""
    X_imp = imputer.transform(X)
    X_imp = pd.DataFrame(X_imp, columns=X.columns, index=X.index)
    return X_imp.astype(np.float32)

def predecir_proba(
    booster: xgb.Booster,
    X: pd.DataFrame,
    best_iteration: int | None
) -> np.ndarray:
    """Obtiene probabilidades de clase positiva usando iteration_range hasta la mejor iteración."""
    dmat = xgb.DMatrix(X, feature_names=list(X.columns))
    if best_iteration is None:
        # Fallback: usar todo el modelo
        proba = booster.predict(dmat)
    else:
        # Usar el rango hasta la mejor iteración (inclusive)
        proba = booster.predict(dmat, iteration_range=(0, int(best_iteration) + 1))
    return proba

def predecir(
    booster: xgb.Booster,
    meta: Dict[str, Any],
    imputer,
    df_in: pd.DataFrame
) -> tuple[pd.Series, pd.Series, float]:
    """Pipeline de inferencia: validar->imputar->predecir proba->aplicar umbral."""
    features = meta["features"]
    thr = float(meta.get("threshold", 0.5))
    best_it = meta.get("best_iteration", None)

    X = validar_y_ordenar(df_in, features)
    X = preprocesar_imputar(X, imputer)
    proba = predecir_proba(booster, X, best_it)
    pred = (proba >= thr).astype(int)
    return pd.Series(pred, index=X.index, name="pred"), pd.Series(proba, index=X.index, name="proba_confirmed"), thr

def plantilla_features(meta: Dict[str, Any]) -> pd.DataFrame:
    """Crea un DataFrame en blanco con todas las columnas de features para facilitar la carga."""
    cols = meta["features"]
    return pd.DataFrame(columns=cols)

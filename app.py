# app.py
import io
import json
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report
)
from model_io import cargar_artefactos, predecir, plantilla_features

st.set_page_config(page_title="KOI Classifier (XGBoost) — Métricas completas", layout="wide")

st.title("Clasificador KOI (XGBoost)")
st.caption("Sube un CSV con **todas** las columnas de features. Si el CSV incluye el target `koi_disposition`, se calcularán métricas completas.")

# --- Rutas de artefactos ---
MODEL_PATH   = "models/xgb_koi.json"
META_PATH    = "models/xgb_koi_meta.json"
IMPUTER_PATH = "models/xgb_koi_imputer.joblib"

@st.cache_resource
def _load():
    booster, meta, imputer = cargar_artefactos(MODEL_PATH, META_PATH, IMPUTER_PATH)
    return booster, meta, imputer

# ---------- Utils ----------
def _coerce_target_to_binary(df: pd.DataFrame, target_col: str = "koi_disposition") -> pd.DataFrame:
    """Convierte CONFIRMED/FALSE POSITIVE -> 1/0. Descarta filas fuera del binario."""
    if target_col not in df.columns:
        return df, None, 0
    s = df[target_col]
    discarded = 0
    if s.dtype.name in ("object", "category", "string"):
        s2 = s.astype(str).str.upper().str.strip()
        keep = s2.isin(["CONFIRMED", "FALSE POSITIVE"])
        discarded = int((~keep).sum())
        df = df.loc[keep].copy()
        df[target_col] = s2.loc[keep].map({"FALSE POSITIVE": 0, "CONFIRMED": 1}).astype(int)
        return df, target_col, discarded
    if s.dtype.kind in "ifb":
        uniq = set(pd.unique(s.dropna()))
        if uniq <= {0, 1}:
            df[target_col] = s.astype(int)
            return df, target_col, discarded
        # valores no binarios -> no usamos target
        return df.drop(columns=[target_col]), None, 0
    return df.drop(columns=[target_col]), None, 0

def _safe_auc(y_true: pd.Series, y_score: np.ndarray, kind: str):
    """AUC con manejo de errores cuando falta alguna clase."""
    try:
        if kind == "roc":
            return roc_auc_score(y_true, y_score)
        if kind == "pr":
            return average_precision_score(y_true, y_score)
    except Exception:
        return None

def _confusion_df(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(cm, index=["True 0", "True 1"], columns=["Pred 0", "Pred 1"])

def _per_row_labels(y_true: pd.Series, y_pred: np.ndarray) -> pd.Series:
    lab = []
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1: lab.append("TP")
        elif yt == 0 and yp == 0: lab.append("TN")
        elif yt == 0 and yp == 1: lab.append("FP")
        elif yt == 1 and yp == 0: lab.append("FN")
        else: lab.append("NA")
    return pd.Series(lab, index=y_true.index, name="label_row")

# ---------- Carga de artefactos ----------
try:
    booster, meta, imputer = _load()
except Exception as e:
    st.error(f"No se pudieron cargar los artefactos: {e}")
    st.stop()

with st.sidebar:
    st.subheader("Artefactos cargados")
    st.write(f"**Modelo:** {MODEL_PATH}")
    st.write(f"**Metadatos:** {META_PATH}")
    st.write(f"**Imputer:** {IMPUTER_PATH}")
    st.divider()
    st.subheader("Metadatos de entrenamiento")
    st.write(f"- Features: {len(meta.get('features', []))}")
    st.write(f"- Umbral: {meta.get('threshold', 0.5):.3f}")
    st.write(f"- best_iteration: {meta.get('best_iteration', None)}")
    st.write(f"- tree_method: {meta.get('tree_method', 'hist')}")
    m = meta.get("metrics", {})
    if m:
        st.write(f"- ROC-AUC (val): {m.get('roc_auc', None)}")
        st.write(f"- PR-AUC  (val): {m.get('pr_auc', None)}")
    st.divider()
    # Plantilla de columnas
    tpl = plantilla_features(meta)
    st.download_button("Descargar plantilla de features (CSV)", data=tpl.to_csv(index=False).encode("utf-8"),
                       file_name="plantilla_features.csv", mime="text/csv")

st.markdown("### 1) Sube un CSV con TODAS las columnas de **features**. (Opcional) Incluye `koi_disposition` para métricas.")
uploaded = st.file_uploader("Archivo CSV", type=["csv"])

if uploaded is not None:
    df_in = pd.read_csv(uploaded)
    st.write("Vista previa del archivo subido:")
    st.dataframe(df_in.head(20), use_container_width=True)

    # Si trae target, normalizarlo a 0/1 y avisar descartes
    df_proc, target_col, dropped = _coerce_target_to_binary(df_in.copy(), "koi_disposition")
    if dropped:
        st.warning(f"Se descartaron {dropped} filas fuera del binario ['CONFIRMED','FALSE POSITIVE'].")

    # Predicción (usa sólo features esperadas)
    try:
        pred, proba, thr = predecir(booster, meta, imputer, df_proc)
    except Exception as e:
        st.error(f"No se pudo predecir. Revisa que el CSV tenga TODAS las columnas de features.\n\nDetalle: {e}")
        st.stop()

    # Armar salida
    out = df_proc.copy()
    out["proba_confirmed"] = proba
    out["pred"] = pred

    st.success(f"Predicciones generadas (umbral = {thr:.3f}).")
    st.dataframe(out.head(50), use_container_width=True)

    # ----- ESTADÍSTICA SI HAY VERDAD-TERRENO -----
    st.markdown("### 2) Métricas")
    if target_col is not None and target_col in out.columns:
        y_true = out[target_col].astype(int)
        y_pred = out["pred"].astype(int)
        y_score = out["proba_confirmed"].values

        # Métricas principales
        acc = accuracy_score(y_true, y_pred)
        f1  = f1_score(y_true, y_pred, zero_division=0)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        roc = _safe_auc(y_true, y_score, kind="roc")
        prauc = _safe_auc(y_true, y_score, kind="pr")

        # Confusion matrix y reporte
        cm_df = _confusion_df(y_true, y_pred)
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        rep_df = pd.DataFrame(report).T

        # Etiqueta por fila (TP/FP/TN/FN)
        out["label_row"] = _per_row_labels(y_true, y_pred)

        # Resumen en 4 métricas clave
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{acc:.4f}")
        c2.metric("F1-score", f"{f1:.4f}")
        c3.metric("Precision", f"{prec:.4f}")
        c4.metric("Recall", f"{rec:.4f}")

        # Mostrar AUROC y AUPRC si son computables
        c5, c6 = st.columns(2)
        c5.metric("ROC-AUC", f"{roc:.4f}" if roc is not None else "N/A")
        c6.metric("PR-AUC", f"{prauc:.4f}" if prauc is not None else "N/A")

        st.subheader("Matriz de confusión")
        st.dataframe(cm_df, use_container_width=False)

        st.subheader("Reporte de clasificación")
        st.dataframe(rep_df, use_container_width=True)

        # Distribución de clases y predicciones
        st.subheader("Distribución")
        dist1, dist2 = st.columns(2)
        dist1.write("Clases reales")
        dist1.dataframe(y_true.value_counts().rename(index={0:"Clase 0 (FP)", 1:"Clase 1 (CONFIRMED)"}))
        dist2.write("Predicción binaria")
        dist2.dataframe(y_pred.value_counts().rename(index={0:"Pred 0", 1:"Pred 1"}))

    else:
        st.info("El CSV no contiene la columna de verdad-terreno `koi_disposition`. Se muestran solo estadísticas de probabilidad.")
        # Resumen de probabilidades
        stats = out["proba_confirmed"].describe().to_frame("proba_confirmed")
        st.dataframe(stats)

    # ----- Descarga de resultados -----
    st.markdown("### 3) Descargar resultados")
    out_csv = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Descargar predicciones (CSV)",
        data=out_csv,
        file_name="predicciones.csv",
        mime="text/csv"
    )

    # Mostrar primeras importancias si las tienes guardadas en meta
    fi_csv = meta.get("feature_importances_csv", None)
    if fi_csv and Path(fi_csv).exists():
        st.markdown("### 4) Importancias de variables (entrenamiento)")
        try:
            fi_df = pd.read_csv(fi_csv, header=None, names=["feature", "importance"])
            st.dataframe(fi_df.head(30), use_container_width=True)
            dl = fi_df.to_csv(index=False).encode("utf-8")
            st.download_button("Descargar importancias (CSV)", data=dl, file_name="feature_importances.csv", mime="text/csv")
        except Exception:
            pass

st.markdown("---")
st.markdown(
    "**Notas:**\n"
    "- Las métricas se calculan **solo si** el archivo subido incluye `koi_disposition` con etiquetas binarizables.\n"
    "- Las probabilidades (`proba_confirmed`) corresponden a la clase positiva **CONFIRMED**.\n"
    "- El umbral mostrado proviene de validación durante el entrenamiento y se usa para la columna `pred`."
)

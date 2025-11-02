# ============================================
# app.py - Interfaz Web para Regresión Logística
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score
from matplotlib.colors import ListedColormap

# ============================================
# TÍTULO
# ============================================
st.title("🧠 Clasificación con Regresión Logística")
st.write("Sube un archivo `UserData.csv` para visualizar las gráficas del modelo.")

# ============================================
# CARGA DEL DATASET
# ============================================
archivo = st.file_uploader("📂 Sube tu archivo CSV (UserData.csv)", type=["csv"])

if archivo is not None:
    df = pd.read_csv(archivo)
    st.subheader("Vista previa del dataset")
    st.dataframe(df.head())

    try:
        # ============================================
        # SEPARACIÓN DE VARIABLES
        # ============================================
        X = df.iloc[:, [2, 3]].values  # Edad y Salario estimado
        y = df.iloc[:, 4].values       # Columna de Compras

        # División de datos
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

        # Escalado
        st_x = StandardScaler()
        X_train = st_x.fit_transform(X_train)
        X_test = st_x.transform(X_test)

        # ============================================
        # ENTRENAMIENTO DEL MODELO
        # ============================================
        clf = LogisticRegression()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        # ============================================
        # MATRIZ DE CONFUSIÓN
        # ============================================
        cm = confusion_matrix(y_test, y_pred)
        st.subheader("📊 Matriz de Confusión")

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Compra', 'Compra'],
                    yticklabels=['No Compra', 'Compra'])
        plt.title('Matriz de Confusión')
        plt.ylabel('Predicción')
        plt.xlabel('Real')
        st.pyplot(plt)

        tn, fp, fn, tp = cm.ravel()
        st.text(f"Verdaderos Negativos (TN): {tn}")
        st.text(f"Falsos Positivos (FP): {fp}")
        st.text(f"Falsos Negativos (FN): {fn}")
        st.text(f"Verdaderos Positivos (TP): {tp}")

        # ============================================
        # CURVA ROC
        # ============================================
        y_pred_proba = clf.predict_proba(X_test)[:, 1]
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        auc_score = roc_auc_score(y_test, y_pred_proba)

        st.subheader("📈 Curva ROC")
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {auc_score:.4f}')
        plt.plot([0, 1], [0, 1], color='red', lw=1, linestyle='--')
        plt.xlabel('Tasa de Falsos Positivos (FPR)')
        plt.ylabel('Tasa de Verdaderos Positivos (TPR)')
        plt.title('Curva ROC - Regresión Logística')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        st.pyplot(plt)

        # ============================================
        # REGIONES DE DECISIÓN
        # ============================================
        st.subheader("🌀 Regiones de Decisión")

        def plot_decision_regions(X, y, classifier, resolution=0.02):
            markers = ('s', 'x', 'o', '^', 'v')
            colors = ('red', 'blue', 'lightgreen', 'gray', 'cyan')
            cmap = ListedColormap(colors[:len(np.unique(y))])

            x1_min, x1_max = X[:, 0].min() - 1, X[:, 0].max() + 1
            x2_min, x2_max = X[:, 1].min() - 1, X[:, 1].max() + 1
            xx1, xx2 = np.meshgrid(np.arange(x1_min, x1_max, resolution),
                                   np.arange(x2_min, x2_max, resolution))
            Z = classifier.predict(np.array([xx1.ravel(), xx2.ravel()]).T)
            Z = Z.reshape(xx1.shape)

            plt.contourf(xx1, xx2, Z, alpha=0.4, cmap=cmap)
            plt.xlim(xx1.min(), xx1.max())
            plt.ylim(xx2.min(), xx2.max())

            for idx, cl in enumerate(np.unique(y)):
                plt.scatter(x=X[y == cl, 0],
                            y=X[y == cl, 1],
                            alpha=0.8,
                            c=cmap(idx),
                            marker=markers[idx],
                            label=cl)

        plt.figure(figsize=(10, 8))
        plot_decision_regions(X_train, y_train, classifier=clf)
        plt.xlabel('Edad (escalada)')
        plt.ylabel('Salario Estimado (escalado)')
        plt.legend(loc='upper left')
        plt.title('Regiones de Decisión - Regresión Logística')
        st.pyplot(plt)

    except Exception as e:
        st.error(f"Error al procesar el archivo: {e}")
else:
    st.info("👆 Esperando que subas el archivo `UserData.csv`.")

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Cargar los datos del CSV
# IMPORTANTE: Ajusta la ruta según donde tengas guardado el archivo
partida = pd.read_csv("dataset_partida.csv")

# Preparar datos (convertir a numpy array)
X = partida[['x1', 'x2']].to_numpy()
y = partida['resultado'].to_numpy()

# Split y escalado
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Crear figura con 4 subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 13))
fig.suptitle('Visualización de Datos y Modelos SVM', fontsize=18, fontweight='bold', y=0.995)

# 1. Visualización de datos originales
ax = axes[0, 0]
scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black', 
                    s=60, alpha=0.8, linewidths=0.5)
ax.set_xlabel('x1', fontsize=13, fontweight='bold')
ax.set_ylabel('x2', fontsize=13, fontweight='bold')
ax.set_title('Datos Originales\n(400 puntos, 2 clases)', fontsize=14, fontweight='bold', pad=10)
ax.grid(True, alpha=0.3, linestyle='--')
cbar = plt.colorbar(scatter, ax=ax)
cbar.set_label('Clase', fontsize=11, fontweight='bold')

# Función para plotear fronteras de decisión
def plot_decision_boundary(model, X, y, ax, title, accuracy, scaler):
    """
    Plotea la frontera de decisión de un modelo SVM
    
    Parameters:
    -----------
    model : objeto SVM entrenado
    X : array de features
    y : array de labels
    ax : matplotlib axis
    title : título del gráfico
    accuracy : accuracy del modelo
    scaler : StandardScaler usado para escalar los datos
    """
    # Crear grid más denso para mejor visualización
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                         np.linspace(y_min, y_max, 300))
    
    # Predecir en el grid (escalado)
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    grid_points_scaled = scaler.transform(grid_points)
    Z = model.predict(grid_points_scaled)
    Z = Z.reshape(xx.shape)
    
    # Plotear con colores suaves
    ax.contourf(xx, yy, Z, alpha=0.25, cmap='RdYlBu', levels=[-0.5, 0.5, 1.5])
    ax.contour(xx, yy, Z, colors='black', linewidths=2, levels=[0.5], alpha=0.4)
    
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', 
                        edgecolors='black', s=60, alpha=0.8, linewidths=0.5)
    
    ax.set_xlabel('x1', fontsize=13, fontweight='bold')
    ax.set_ylabel('x2', fontsize=13, fontweight='bold')
    ax.set_title(f'{title}\n(Accuracy: {accuracy:.2f})', fontsize=14, fontweight='bold', pad=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

# 2. SVM Lineal
print("=== Entrenando SVM LINEAL ===")
svm_lineal = SVC(kernel='linear', gamma='scale', C=1)
svm_lineal.fit(X_train_scaled, y_train)
pred_lineal = svm_lineal.predict(X_test_scaled)
acc_lineal = accuracy_score(y_test, pred_lineal)

print(f"Accuracy: {acc_lineal:.2f}")
print("Matriz de Confusión:")
print(confusion_matrix(y_test, pred_lineal))
print("Reporte de Clasificación:")
print(classification_report(y_test, pred_lineal))

plot_decision_boundary(svm_lineal, X_train, y_train, axes[0, 1], 
                      'SVM Lineal', acc_lineal, scaler)

# 3. SVM RBF (Gaussiano)
print("\n=== Entrenando SVM RBF ===")
svm_rbf = SVC(kernel='rbf', gamma=0.2, C=1)
svm_rbf.fit(X_train_scaled, y_train)
pred_rbf = svm_rbf.predict(X_test_scaled)
acc_rbf = accuracy_score(y_test, pred_rbf)

print(f"Accuracy: {acc_rbf:.2f}")
print("Matriz de Confusión:")
print(confusion_matrix(y_test, pred_rbf))
print("Reporte de Clasificación:")
print(classification_report(y_test, pred_rbf))

plot_decision_boundary(svm_rbf, X_train, y_train, axes[1, 0], 
                      'SVM RBF (Gaussiano)', acc_rbf, scaler)

# 4. SVM Polinómico
print("\n=== Entrenando SVM POLINÓMICO ===")
svm_poly = SVC(kernel='poly', coef0=2, gamma=0.2, C=1, degree=3)
svm_poly.fit(X_train_scaled, y_train)
pred_poly = svm_poly.predict(X_test_scaled)
acc_poly = accuracy_score(y_test, pred_poly)

print(f"Accuracy: {acc_poly:.2f}")
print("Matriz de Confusión:")
print(confusion_matrix(y_test, pred_poly))
print("Reporte de Clasificación:")
print(classification_report(y_test, pred_poly))

plot_decision_boundary(svm_poly, X_train, y_train, axes[1, 1], 
                      'SVM Polinómico', acc_poly, scaler)

# Ajustar layout y guardar
plt.tight_layout()
plt.savefig('visualizacion_modelos_svm.png', dpi=300, bbox_inches='tight')
print("\n✓ Gráfica guardada como 'visualizacion_modelos_svm.png'")

# Mostrar gráfica
plt.show()

# Resumen final
print("\n" + "="*50)
print("RESUMEN DE RESULTADOS")
print("="*50)
print(f"SVM Lineal:      Accuracy = {acc_lineal:.2%}")
print(f"SVM RBF:         Accuracy = {acc_rbf:.2%}")
print(f"SVM Polinómico:  Accuracy = {acc_poly:.2%}")
print("="*50)

# treino.py
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# cria pastas se não existirem
os.makedirs("reports/figures", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("="*60)
print(" ANÁLISE EXPLORATÓRIA E TREINO DO MODELO")
print("="*60)
#Load data
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target, name="MedHouseVal")

print("\nDIMENSÃO DOS DADOS:", X.shape)
print("\nPRIMEIRAS LINHAS:")
print(X.head())

# estatísticas descritivas
print("\nESTATÍSTICAS DESCRITIVAS:")
print(X.describe())

# verificar valores ausentes
print("\nVALORES AUSENTES POR COLUNA:")
print(X.isnull().sum())

# matriz de correlação com a variável alvo
corr_matrix = X.corrwith(y).sort_values(ascending=False)
print("\nCORRELAÇÃO COM O PREÇO (MedHouseVal):")
print(corr_matrix)

# gráficos EDA 

# distribuição das features
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for i, col in enumerate(X.columns):
    sns.histplot(X[col], kde=True, ax=axes[i], color='steelblue')
    axes[i].set_title(f'Distribuição de {col}')
plt.tight_layout()
plt.savefig('reports/figures/feature_distributions.png', dpi=100)
plt.close()
print("Gráfico: distribuições das features salvo.")

# relação com a variável alvo
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()
for i, col in enumerate(X.columns):
    axes[i].scatter(X[col], y, alpha=0.3, s=10, color='darkred')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('MedHouseVal')
plt.tight_layout()
plt.savefig('reports/figures/feature_vs_target.png', dpi=100)
plt.close()
print("Gráfico: relação features vs target salvo.")

# matriz de correlação completa
plt.figure(figsize=(10, 8))
corr_full = pd.concat([X, y], axis=1).corr()
sns.heatmap(corr_full, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Matriz de Correlação Completa')
plt.tight_layout()
plt.savefig('reports/figures/correlation_matrix.png', dpi=100)
plt.close()
print("Gráfico: matriz de correlação salvo.")

# - Para features com distribuição assimétrica (ex: AveRooms, AveBedrms, Population, AveOccup), uso o PowerTransformer (Yeo-Johnson)
# - Para as demais, apenas padronização (StandardScaler)

skewed_cols = ['AveRooms', 'AveBedrms', 'Population', 'AveOccup']

preprocessor = ColumnTransformer([
    ('scaler', StandardScaler(), ['MedInc', 'HouseAge', 'Latitude', 'Longitude']),
    ('power', PowerTransformer(method='yeo-johnson'), skewed_cols)
], remainder='passthrough')  # se houver outras colunas, mantém

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42, n_jobs=-1))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n- TREINANDO MODELO BASE...")
pipeline.fit(X_train, y_train)

# avaliação base
y_pred = pipeline.predict(X_test)
r2_base = r2_score(y_test, y_pred)
rmse_base = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"R² (base): {r2_base:.4f}")
print(f"RMSE (base): ${rmse_base*100000:.2f}")

# validação cruzada
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='r2')
print(f"\n-VALIDAÇÃO CRUZADA (5-fold):")
print(f"   R² médio: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

print("\n🔎 OTIMIZANDO HIPERPARÂMETROS (GridSearch)...")
param_grid = {
    'regressor__n_estimators': [50, 100, 150],
    'regressor__max_depth': [10, 20, None],
    'regressor__min_samples_split': [2, 5],
    'regressor__min_samples_leaf': [1, 2]
}
grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train, y_train)

print(f"\nMELHORES PARÂMETROS: {grid_search.best_params_}")
print(f"MELHOR R² (CV): {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
r2_best = r2_score(y_test, y_pred_best)
rmse_best = np.sqrt(mean_squared_error(y_test, y_pred_best))
print(f"\n📈 MODELO OTIMIZADO:")
print(f"   R² no teste: {r2_best:.4f}")
print(f"   RMSE no teste: ${rmse_best*100000:.2f}")

# importância das features
importances = best_model.named_steps['regressor'].feature_importances_
feature_names_after = (
    ['MedInc', 'HouseAge', 'Latitude', 'Longitude'] +  # colunas do scaler
    skewed_cols +  # colunas do power
    ['MedInc', 'HouseAge', 'Latitude', 'Longitude']  
)
preprocessor_names = []
for name, trans, cols in preprocessor.transformers_:
    if name != 'remainder':
        preprocessor_names.extend(cols)
    else:
        pass

feature_names_after = []
for name, trans, cols in preprocessor.transformers_:
    if name != 'remainder':
        feature_names_after.extend(cols)
# ['MedInc','HouseAge','Latitude','Longitude', 'AveRooms','AveBedrms','Population','AveOccup']

# Plotar importância
plt.figure(figsize=(8, 5))
indices = np.argsort(importances)[::-1]
plt.barh(range(len(importances)), importances[indices], color='teal')
plt.yticks(range(len(importances)), [feature_names_after[i] for i in indices])
plt.xlabel('Importância')
plt.title('Importância das Features (Random Forest)')
plt.tight_layout()
plt.savefig('reports/figures/feature_importance.png', dpi=100)
plt.close()
print("Gráfico: importância das features salvo.")

# salvar o modelo final
final_model = best_model
joblib.dump(final_model, 'models/housing_model.pkl')
print("\nMODELO SALVO em 'models/housing_model.pkl'")
print("="*60)
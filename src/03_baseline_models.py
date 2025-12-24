"""
Used Cars Regression - Baseline Models
Test de modèles simples sur subset pour établir une baseline
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Paths
PROCESSED_PATH = Path("data/processed")
MODELS_PATH = Path("models")
REPORTS_PATH = Path("reports/figures")
MODELS_PATH.mkdir(parents=True, exist_ok=True)

print("="*70)
print("📊 BASELINE MODELS - REGRESSION")
print("="*70)
print(f"⏰ Début: {time.strftime('%H:%M:%S')}\n")

# ============================================
# 1. LOAD DATA (SAMPLE)
# ============================================
print("📦 Chargement du sample (50k lignes)...")
start = time.time()
df = pd.read_csv(PROCESSED_PATH / "vehicles_sample.csv")
elapsed = time.time() - start

print(f"✅ Chargé en {elapsed:.2f}s")
print(f"📊 Shape: {df.shape}")

# ============================================
# 2. PREPARE DATA
# ============================================
print("\n" + "="*70)
print("🎯 PRÉPARATION TRAIN/TEST")
print("="*70)

X = df.drop('price', axis=1)
y = df['price']

print(f"\n📊 Features: {len(X.columns)}")
print(f"📊 Target: price")

# Split 80/20
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✅ Train: {len(X_train):,} lignes")
print(f"✅ Test: {len(X_test):,} lignes")

# ============================================
# 3. EVALUATION FUNCTION
# ============================================

def evaluate_model(y_true, y_pred, model_name):
    """Calcule et affiche les métriques"""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    
    return {
        'model': model_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }

# ============================================
# 4. BASELINE MODELS
# ============================================
print("\n" + "="*70)
print("📈 BASELINE MODELS")
print("="*70)

results = []

# 1. Mean Baseline
print("\n🔹 Mean Baseline...")
start = time.time()
y_pred_mean = np.full(len(y_test), y_train.mean())
elapsed = time.time() - start

result = evaluate_model(y_test, y_pred_mean, 'Mean Baseline')
result['time'] = elapsed
results.append(result)

print(f"   RMSE: ${result['rmse']:,.2f}")
print(f"   MAE: ${result['mae']:,.2f}")
print(f"   R²: {result['r2']:.4f}")
print(f"   MAPE: {result['mape']:.2f}%")
print(f"   ⏱️  Time: {elapsed:.4f}s")

# 2. Median Baseline
print("\n🔹 Median Baseline...")
start = time.time()
y_pred_median = np.full(len(y_test), y_train.median())
elapsed = time.time() - start

result = evaluate_model(y_test, y_pred_median, 'Median Baseline')
result['time'] = elapsed
results.append(result)

print(f"   RMSE: ${result['rmse']:,.2f}")
print(f"   MAE: ${result['mae']:,.2f}")
print(f"   R²: {result['r2']:.4f}")
print(f"   MAPE: {result['mape']:.2f}%")
print(f"   ⏱️  Time: {elapsed:.4f}s")

# 3. Linear Regression
print("\n🔹 Linear Regression...")
start = time.time()
lr = LinearRegression(n_jobs=-1)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
elapsed = time.time() - start

result = evaluate_model(y_test, y_pred_lr, 'Linear Regression')
result['time'] = elapsed
results.append(result)

print(f"   RMSE: ${result['rmse']:,.2f}")
print(f"   MAE: ${result['mae']:,.2f}")
print(f"   R²: {result['r2']:.4f}")
print(f"   MAPE: {result['mape']:.2f}%")
print(f"   ⏱️  Time: {elapsed:.2f}s")

# 4. Ridge Regression
print("\n🔹 Ridge Regression (L2)...")
start = time.time()
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_pred_ridge = ridge.predict(X_test)
elapsed = time.time() - start

result = evaluate_model(y_test, y_pred_ridge, 'Ridge Regression')
result['time'] = elapsed
results.append(result)

print(f"   RMSE: ${result['rmse']:,.2f}")
print(f"   MAE: ${result['mae']:,.2f}")
print(f"   R²: {result['r2']:.4f}")
print(f"   MAPE: {result['mape']:.2f}%")
print(f"   ⏱️  Time: {elapsed:.2f}s")

# 5. Lasso Regression
print("\n🔹 Lasso Regression (L1)...")
start = time.time()
lasso = Lasso(alpha=1.0, max_iter=2000)
lasso.fit(X_train, y_train)
y_pred_lasso = lasso.predict(X_test)
elapsed = time.time() - start

result = evaluate_model(y_test, y_pred_lasso, 'Lasso Regression')
result['time'] = elapsed
results.append(result)

print(f"   RMSE: ${result['rmse']:,.2f}")
print(f"   MAE: ${result['mae']:,.2f}")
print(f"   R²: {result['r2']:.4f}")
print(f"   MAPE: {result['mape']:.2f}%")
print(f"   ⏱️  Time: {elapsed:.2f}s")

# ============================================
# 5. VISUALIZATIONS
# ============================================
print("\n" + "="*70)
print("�� VISUALISATIONS")
print("="*70)

results_df = pd.DataFrame(results)

# 1. Comparaison RMSE
print("\n📊 Comparaison des modèles...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# RMSE
axes[0].barh(results_df['model'], results_df['rmse'], color='steelblue', edgecolor='black')
axes[0].set_xlabel('RMSE ($)')
axes[0].set_title('Root Mean Square Error', fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(alpha=0.3, axis='x')

# MAE
axes[1].barh(results_df['model'], results_df['mae'], color='coral', edgecolor='black')
axes[1].set_xlabel('MAE ($)')
axes[1].set_title('Mean Absolute Error', fontweight='bold')
axes[1].invert_yaxis()
axes[1].grid(alpha=0.3, axis='x')

# MAPE
axes[2].barh(results_df['model'], results_df['mape'], color='green', edgecolor='black')
axes[2].set_xlabel('MAPE (%)')
axes[2].set_title('Mean Absolute Percentage Error', fontweight='bold')
axes[2].invert_yaxis()
axes[2].grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(REPORTS_PATH / '10_baseline_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ 10_baseline_comparison.png")

# 2. Predictions vs Actual (meilleur modèle)
best_model_idx = results_df['mape'].idxmin()
best_model_name = results_df.loc[best_model_idx, 'model']

print(f"\n📊 Prédictions du meilleur modèle ({best_model_name})...")

# Récupérer les prédictions du meilleur modèle
if best_model_name == 'Linear Regression':
    y_pred_best = y_pred_lr
elif best_model_name == 'Ridge Regression':
    y_pred_best = y_pred_ridge
elif best_model_name == 'Lasso Regression':
    y_pred_best = y_pred_lasso
elif best_model_name == 'Mean Baseline':
    y_pred_best = y_pred_mean
else:
    y_pred_best = y_pred_median

# Sample 1000 points pour la visualisation
sample_idx = np.random.choice(len(y_test), size=min(1000, len(y_test)), replace=False)
y_test_sample = y_test.iloc[sample_idx]
y_pred_sample = y_pred_best[sample_idx]

fig, ax = plt.subplots(figsize=(10, 10))
ax.scatter(y_test_sample, y_pred_sample, alpha=0.5, s=20)
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
        'r--', linewidth=2, label='Perfect Prediction')
ax.set_xlabel('Prix Réel ($)')
ax.set_ylabel('Prix Prédit ($)')
ax.set_title(f'Prédictions vs Réalité - {best_model_name}', fontweight='bold', fontsize=14)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(REPORTS_PATH / '11_predictions_vs_actual.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ 11_predictions_vs_actual.png")

# ============================================
# 6. SAVE RESULTS
# ============================================
print("\n" + "="*70)
print("💾 SAUVEGARDE DES RÉSULTATS")
print("="*70)

results_df.to_csv(MODELS_PATH / 'baseline_results.csv', index=False)
print(f"✅ baseline_results.csv sauvegardé")

# ============================================
# 7. SUMMARY
# ============================================
print("\n" + "="*70)
print("📊 RÉSUMÉ BASELINES")
print("="*70)

print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name}")
print(f"   RMSE: ${results_df.loc[best_model_idx, 'rmse']:,.2f}")
print(f"   MAE: ${results_df.loc[best_model_idx, 'mae']:,.2f}")
print(f"   R²: {results_df.loc[best_model_idx, 'r2']:.4f}")
print(f"   MAPE: {results_df.loc[best_model_idx, 'mape']:.2f}%")

print(f"\n📊 Tous les modèles:")
print(results_df[['model', 'rmse', 'mae', 'mape', 'time']].to_string(index=False))

print("\n" + "="*70)
print("✅ BASELINE MODELS TERMINÉ !")
print(f"⏰ Fin: {time.strftime('%H:%M:%S')}")
print("="*70)
print("\n🚀 Prochaine étape: python src/04_advanced_models.py")

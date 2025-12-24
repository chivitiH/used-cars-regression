"""
Used Cars Regression - Advanced Models
XGBoost, LightGBM, RandomForest avec optimisations Intel
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Activer Intel optimizations pour sklearn
from sklearnex import patch_sklearn
patch_sklearn()

# Paths
PROCESSED_PATH = Path("data/processed")
MODELS_PATH = Path("models")
REPORTS_PATH = Path("reports/figures")

print("="*70)
print("🚀 ADVANCED MODELS - GRADIENT BOOSTING & RF")
print("="*70)
print(f"⏰ Début: {time.strftime('%H:%M:%S')}\n")

# Load sample
print("📦 Chargement du sample (50k lignes)...")
df = pd.read_csv(PROCESSED_PATH / "vehicles_sample.csv")
print(f"✅ Shape: {df.shape}")

# Prepare data
X = df.drop('price', axis=1)
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"✅ Train: {len(X_train):,} | Test: {len(X_test):,}")

# Evaluation function
def evaluate_model(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    
    return {
        'model': model_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'mape': mape
    }

results = []

# ============================================
# 1. XGBOOST
# ============================================
print("\n" + "="*70)
print("1️⃣ XGBOOST")
print("="*70)

try:
    import xgboost as xgb
    
    print("\n⏳ Training XGBoost...")
    start = time.time()
    
    xgb_model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    )
    
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    y_pred_xgb = np.maximum(y_pred_xgb, 0)
    
    elapsed = time.time() - start
    
    result = evaluate_model(y_test, y_pred_xgb, 'XGBoost')
    result['time'] = elapsed
    results.append(result)
    
    print(f"   RMSE: ${result['rmse']:,.2f}")
    print(f"   MAE: ${result['mae']:,.2f}")
    print(f"   R²: {result['r2']:.4f}")
    print(f"   MAPE: {result['mape']:.2f}%")
    print(f"   ⏱️  Time: {elapsed:.2f}s")
    
    xgb_success = True
    
except Exception as e:
    print(f"❌ Erreur XGBoost: {e}")
    xgb_success = False

# ============================================
# 2. LIGHTGBM
# ============================================
print("\n" + "="*70)
print("2️⃣ LIGHTGBM")
print("="*70)

try:
    import lightgbm as lgb
    
    print("\n⏳ Training LightGBM...")
    start = time.time()
    
    lgb_model = lgb.LGBMRegressor(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    
    lgb_model.fit(X_train, y_train)
    y_pred_lgb = lgb_model.predict(X_test)
    y_pred_lgb = np.maximum(y_pred_lgb, 0)
    
    elapsed = time.time() - start
    
    result = evaluate_model(y_test, y_pred_lgb, 'LightGBM')
    result['time'] = elapsed
    results.append(result)
    
    print(f"   RMSE: ${result['rmse']:,.2f}")
    print(f"   MAE: ${result['mae']:,.2f}")
    print(f"   R²: {result['r2']:.4f}")
    print(f"   MAPE: {result['mape']:.2f}%")
    print(f"   ⏱️  Time: {elapsed:.2f}s")
    
    lgb_success = True
    
except Exception as e:
    print(f"❌ Erreur LightGBM: {e}")
    lgb_success = False

# ============================================
# 3. RANDOM FOREST (Intel Optimized)
# ============================================
print("\n" + "="*70)
print("3️⃣ RANDOM FOREST (Intel Optimized)")
print("="*70)

try:
    print("\n⏳ Training RandomForest (Intel oneAPI)...")
    start = time.time()
    
    rf_model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    rf_model.fit(X_train, y_train)
    y_pred_rf = rf_model.predict(X_test)
    y_pred_rf = np.maximum(y_pred_rf, 0)
    
    elapsed = time.time() - start
    
    result = evaluate_model(y_test, y_pred_rf, 'RandomForest (Intel)')
    result['time'] = elapsed
    results.append(result)
    
    print(f"   RMSE: ${result['rmse']:,.2f}")
    print(f"   MAE: ${result['mae']:,.2f}")
    print(f"   R²: {result['r2']:.4f}")
    print(f"   MAPE: {result['mape']:.2f}%")
    print(f"   ⏱️  Time: {elapsed:.2f}s")
    print(f"   🚀 Intel optimizations activées !")
    
    rf_success = True
    
except Exception as e:
    print(f"❌ Erreur RandomForest: {e}")
    rf_success = False

# ============================================
# 4. ENSEMBLE
# ============================================
print("\n" + "="*70)
print("4️⃣ ENSEMBLE (XGBoost + LightGBM)")
print("="*70)

if xgb_success and lgb_success:
    print("\n⏳ Création de l'ensemble...")
    y_pred_ensemble = (y_pred_xgb + y_pred_lgb) / 2
    y_pred_ensemble = np.maximum(y_pred_ensemble, 0)
    
    result = evaluate_model(y_test, y_pred_ensemble, 'Ensemble')
    result['time'] = 0
    results.append(result)
    
    print(f"   RMSE: ${result['rmse']:,.2f}")
    print(f"   MAE: ${result['mae']:,.2f}")
    print(f"   R²: {result['r2']:.4f}")
    print(f"   MAPE: {result['mape']:.2f}%")
    print(f"   🎯 Moyenne de XGBoost + LightGBM")

# ============================================
# 5. VISUALIZATIONS
# ============================================
print("\n" + "="*70)
print("📈 VISUALISATIONS")
print("="*70)

results_df = pd.DataFrame(results)

# 1. Comparaison des modèles
print("\n📊 Comparaison des modèles avancés...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].barh(results_df['model'], results_df['rmse'], color='steelblue', edgecolor='black')
axes[0].set_xlabel('RMSE ($)')
axes[0].set_title('Root Mean Square Error', fontweight='bold')
axes[0].invert_yaxis()
axes[0].grid(alpha=0.3, axis='x')

axes[1].barh(results_df['model'], results_df['mae'], color='coral', edgecolor='black')
axes[1].set_xlabel('MAE ($)')
axes[1].set_title('Mean Absolute Error', fontweight='bold')
axes[1].invert_yaxis()
axes[1].grid(alpha=0.3, axis='x')

axes[2].barh(results_df['model'], results_df['mape'], color='green', edgecolor='black')
axes[2].set_xlabel('MAPE (%)')
axes[2].set_title('Mean Absolute Percentage Error', fontweight='bold')
axes[2].invert_yaxis()
axes[2].grid(alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(REPORTS_PATH / '12_advanced_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ 12_advanced_comparison.png")

# 2. Comparaison TOUS les modèles (baseline + advanced)
print("\n📊 Comparaison globale (baselines + advanced)...")
baseline_df = pd.read_csv(MODELS_PATH / 'baseline_results.csv')
all_models = pd.concat([baseline_df, results_df], ignore_index=True)

fig, ax = plt.subplots(figsize=(12, 8))
all_models_sorted = all_models.sort_values('mape')
colors = ['red' if 'Baseline' in m else 'green' for m in all_models_sorted['model']]

ax.barh(all_models_sorted['model'], all_models_sorted['mape'], color=colors, edgecolor='black', alpha=0.7)
ax.set_xlabel('MAPE (%)')
ax.set_title('Tous les Modèles - Comparaison MAPE', fontweight='bold', fontsize=14)
ax.invert_yaxis()
ax.grid(alpha=0.3, axis='x')
ax.axvline(x=30, color='blue', linestyle='--', linewidth=2, label='Objectif 30%')
ax.legend()

plt.tight_layout()
plt.savefig(REPORTS_PATH / '13_all_models_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ 13_all_models_comparison.png")

# ============================================
# 6. SAVE RESULTS
# ============================================
print("\n" + "="*70)
print("💾 SAUVEGARDE")
print("="*70)

results_df.to_csv(MODELS_PATH / 'advanced_results.csv', index=False)
print("✅ advanced_results.csv")

all_models.to_csv(MODELS_PATH / 'all_models_results.csv', index=False)
print("✅ all_models_results.csv")

# Save best models
if xgb_success:
    import joblib
    joblib.dump(xgb_model, MODELS_PATH / 'xgboost_model.pkl')
    print("✅ xgboost_model.pkl")

if lgb_success:
    import joblib
    joblib.dump(lgb_model, MODELS_PATH / 'lightgbm_model.pkl')
    print("✅ lightgbm_model.pkl")

# ============================================
# 7. SUMMARY
# ============================================
print("\n" + "="*70)
print("📊 RÉSUMÉ ADVANCED MODELS")
print("="*70)

best_idx = results_df['mape'].idxmin()
best_model = results_df.loc[best_idx]

print(f"\n🏆 MEILLEUR MODÈLE: {best_model['model']}")
print(f"   RMSE: ${best_model['rmse']:,.2f}")
print(f"   MAE: ${best_model['mae']:,.2f}")
print(f"   R²: {best_model['r2']:.4f}")
print(f"   MAPE: {best_model['mape']:.2f}%")

baseline_best = baseline_df.loc[baseline_df['mape'].idxmin()]
improvement = ((baseline_best['mape'] - best_model['mape']) / baseline_best['mape']) * 100

print(f"\n📈 AMÉLIORATION vs BASELINE:")
print(f"   Baseline best: {baseline_best['mape']:.2f}% MAPE")
print(f"   Advanced best: {best_model['mape']:.2f}% MAPE")
print(f"   Amélioration: {improvement:.1f}%")

print(f"\n📊 Tous les modèles avancés:")
print(results_df[['model', 'rmse', 'mae', 'r2', 'mape', 'time']].to_string(index=False))

print("\n" + "="*70)
print("✅ ADVANCED MODELS TERMINÉ !")
print(f"⏰ Fin: {time.strftime('%H:%M:%S')}")
print("="*70)
print("\n🚀 Prochaine étape: python src/05_full_dataset_training.py")

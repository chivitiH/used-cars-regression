"""
Used Cars Regression - Full Dataset Training
Training sur l'ensemble du dataset (345k lignes)
"""

import pandas as pd
import numpy as np
import time
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Intel optimizations
from sklearnex import patch_sklearn
patch_sklearn()

# Paths
PROCESSED_PATH = Path("data/processed")
MODELS_PATH = Path("models")

print("="*70)
print("🚀 FULL DATASET TRAINING (345k lignes)")
print("="*70)
print(f"⏰ Début: {time.strftime('%H:%M:%S')}\n")

# Load FULL dataset
print("📦 Chargement du dataset complet...")
start = time.time()
df = pd.read_csv(PROCESSED_PATH / "vehicles_processed.csv")
elapsed = time.time() - start

print(f"✅ Chargé en {elapsed:.2f}s")
print(f"📊 Shape: {df.shape}")

# Prepare data
X = df.drop('price', axis=1)
y = df['price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n✅ Train: {len(X_train):,} lignes")
print(f"✅ Test: {len(X_test):,} lignes")

# Evaluation
def evaluate_model(y_true, y_pred, model_name):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100
    
    print(f"\n{model_name}:")
    print(f"   RMSE: ${rmse:,.2f}")
    print(f"   MAE: ${mae:,.2f}")
    print(f"   R²: {r2:.6f}")
    print(f"   MAPE: {mape:.4f}%")
    
    return {'model': model_name, 'rmse': rmse, 'mae': mae, 'r2': r2, 'mape': mape}

results = []

# ============================================
# 1. LIGHTGBM (Le plus rapide)
# ============================================
print("\n" + "="*70)
print("1️⃣ LIGHTGBM (CHAMPION VITESSE)")
print("="*70)

try:
    import lightgbm as lgb
    
    print("\n⏳ Training LightGBM sur 345k lignes...")
    start = time.time()
    
    lgb_model = lgb.LGBMRegressor(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    
    lgb_model.fit(X_train, y_train)
    y_pred_lgb = np.maximum(lgb_model.predict(X_test), 0)
    
    elapsed = time.time() - start
    print(f"⏱️  Training time: {elapsed:.2f}s")
    print(f"📊 Throughput: {len(X_train)/elapsed:,.0f} samples/sec")
    
    result = evaluate_model(y_test, y_pred_lgb, 'LightGBM')
    result['time'] = elapsed
    results.append(result)
    
    # Save
    import joblib
    joblib.dump(lgb_model, MODELS_PATH / 'lightgbm_full_model.pkl')
    print("💾 Modèle sauvegardé: lightgbm_full_model.pkl")
    
    lgb_success = True
    
except Exception as e:
    print(f"❌ Erreur: {e}")
    lgb_success = False

# ============================================
# 2. XGBOOST
# ============================================
print("\n" + "="*70)
print("2️⃣ XGBOOST")
print("="*70)

try:
    import xgboost as xgb
    
    print("\n⏳ Training XGBoost sur 345k lignes...")
    start = time.time()
    
    xgb_model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=10,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        tree_method='hist'
    )
    
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = np.maximum(xgb_model.predict(X_test), 0)
    
    elapsed = time.time() - start
    print(f"⏱️  Training time: {elapsed:.2f}s")
    print(f"📊 Throughput: {len(X_train)/elapsed:,.0f} samples/sec")
    
    result = evaluate_model(y_test, y_pred_xgb, 'XGBoost')
    result['time'] = elapsed
    results.append(result)
    
    # Save
    import joblib
    joblib.dump(xgb_model, MODELS_PATH / 'xgboost_full_model.pkl')
    print("💾 Modèle sauvegardé: xgboost_full_model.pkl")
    
    xgb_success = True
    
except Exception as e:
    print(f"❌ Erreur: {e}")
    xgb_success = False

# ============================================
# 3. RANDOM FOREST (Intel)
# ============================================
print("\n" + "="*70)
print("3️⃣ RANDOM FOREST (Intel optimizations)")
print("="*70)

try:
    from sklearn.ensemble import RandomForestRegressor
    
    print("\n⏳ Training RandomForest sur 345k lignes...")
    print("   🚀 Intel oneAPI activé")
    start = time.time()
    
    rf_model = RandomForestRegressor(
        n_estimators=200,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    rf_model.fit(X_train, y_train)
    y_pred_rf = np.maximum(rf_model.predict(X_test), 0)
    
    elapsed = time.time() - start
    print(f"⏱️  Training time: {elapsed:.2f}s")
    print(f"📊 Throughput: {len(X_train)/elapsed:,.0f} samples/sec")
    
    result = evaluate_model(y_test, y_pred_rf, 'RandomForest (Intel)')
    result['time'] = elapsed
    results.append(result)
    
    # Save
    import joblib
    joblib.dump(rf_model, MODELS_PATH / 'randomforest_full_model.pkl')
    print("💾 Modèle sauvegardé: randomforest_full_model.pkl")
    
    rf_success = True
    
except Exception as e:
    print(f"❌ Erreur: {e}")
    rf_success = False

# ============================================
# 4. ENSEMBLE
# ============================================
if lgb_success and xgb_success:
    print("\n" + "="*70)
    print("4️⃣ ENSEMBLE (LightGBM + XGBoost)")
    print("="*70)
    
    y_pred_ensemble = (y_pred_lgb + y_pred_xgb) / 2
    
    result = evaluate_model(y_test, y_pred_ensemble, 'Ensemble')
    result['time'] = 0
    results.append(result)

# ============================================
# 5. SUMMARY
# ============================================
print("\n" + "="*70)
print("📊 RÉSUMÉ FULL DATASET")
print("="*70)

results_df = pd.DataFrame(results)

print(f"\n🏆 Classement par MAPE:")
results_sorted = results_df.sort_values('mape')
for idx, row in results_sorted.iterrows():
    print(f"   {row['model']:25s} MAPE: {row['mape']:6.4f}% | R²: {row['r2']:.6f} | Time: {row['time']:.2f}s")

best = results_sorted.iloc[0]
print(f"\n🥇 MEILLEUR MODÈLE: {best['model']}")
print(f"   MAPE: {best['mape']:.4f}%")
print(f"   R²: {best['r2']:.6f}")
print(f"   RMSE: ${best['rmse']:,.2f}")
print(f"   MAE: ${best['mae']:,.2f}")

# Save results
results_df.to_csv(MODELS_PATH / 'full_dataset_results.csv', index=False)
print(f"\n💾 Résultats sauvegardés: full_dataset_results.csv")

print("\n" + "="*70)
print("✅ FULL DATASET TRAINING TERMINÉ !")
print(f"⏰ Fin: {time.strftime('%H:%M:%S')}")
print("="*70)
print("\n🎉 PROJET TERMINÉ - Tous les modèles entraînés !")
print("📊 Meilleur résultat: {:.4f}% MAPE".format(best['mape']))

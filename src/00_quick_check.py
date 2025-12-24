"""
Quick Check - Used Cars Dataset
Vérification rapide du dataset avant de commencer
"""

import pandas as pd
import time
from pathlib import Path

print("="*70)
print("🚗 USED CARS DATASET - QUICK CHECK")
print("="*70)

# Paths
DATA_PATH = Path("data/raw")

# Trouver le CSV
csv_files = list(DATA_PATH.glob("*.csv"))

if not csv_files:
    print("❌ Aucun fichier CSV trouvé dans data/raw/")
    print("📥 Télécharge le dataset depuis Kaggle et place-le dans data/raw/")
    exit()

csv_file = csv_files[0]
print(f"\n📂 Fichier trouvé: {csv_file.name}")

# Charger le dataset
print("\n⏳ Chargement du dataset...")
start = time.time()
df = pd.read_csv(csv_file)
elapsed = time.time() - start

print(f"✅ Chargé en {elapsed:.2f}s")

# Informations
print("\n" + "="*70)
print("📊 INFORMATIONS GÉNÉRALES")
print("="*70)
print(f"Lignes: {len(df):,}")
print(f"Colonnes: {len(df.columns)}")
print(f"Taille mémoire: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("\n📋 Colonnes:")
for col in df.columns:
    print(f"   - {col}")

print("\n🎯 Target potentiel: 'price'")
if 'price' in df.columns:
    print(f"   Min: ${df['price'].min():,.0f}")
    print(f"   Max: ${df['price'].max():,.0f}")
    print(f"   Mean: ${df['price'].mean():,.2f}")
    print(f"   Median: ${df['price'].median():,.2f}")

print("\n📊 Premiers aperçus:")
print(df.head())

print("\n📉 Valeurs manquantes:")
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
if len(missing) > 0:
    for col, count in missing.items():
        pct = (count / len(df)) * 100
        print(f"   {col}: {count:,} ({pct:.1f}%)")
else:
    print("   ✅ Aucune valeur manquante!")

print("\n📊 Types de données:")
print(df.dtypes.value_counts())

print("\n" + "="*70)
print("✅ QUICK CHECK TERMINÉ !")
print("="*70)
print("\n🚀 Prochaine étape: python src/01_eda.py")

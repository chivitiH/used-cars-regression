"""
Used Cars Regression - Preprocessing FIXED
Version corrigée sans valeurs infinies
"""

import pandas as pd
import numpy as np
import time
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# Paths
PROCESSED_PATH = Path("data/processed")

print("="*70)
print("🔧 PREPROCESSING & FEATURE ENGINEERING (FIXED)")
print("="*70)
print(f"⏰ Début: {time.strftime('%H:%M:%S')}\n")

# Load
print("📦 Chargement des données nettoyées...")
start = time.time()
df = pd.read_csv(PROCESSED_PATH / "vehicles_cleaned.csv")
elapsed = time.time() - start
print(f"✅ Chargé en {elapsed:.2f}s")
print(f"📊 Shape: {df.shape}")

# Feature Engineering
print("\n" + "="*70)
print("🛠️ FEATURE ENGINEERING")
print("="*70)

current_year = 2021
df['age'] = current_year - df['year']
print(f"✅ age = {current_year} - year")

# FIX: Remplacer les valeurs infinies
df['price_per_year'] = df['price'] / (df['age'] + 1)
df['price_per_year'] = df['price_per_year'].replace([np.inf, -np.inf], 0)
print(f"✅ price_per_year (inf remplacés par 0)")

df['odometer_per_year'] = df['odometer'] / (df['age'] + 1)
df['odometer_per_year'] = df['odometer_per_year'].replace([np.inf, -np.inf], 0)
print(f"✅ odometer_per_year (inf remplacés par 0)")

luxury_brands = ['porsche', 'bmw', 'mercedes-benz', 'audi', 'lexus', 
                 'tesla', 'jaguar', 'land rover', 'cadillac', 'acura']
df['is_luxury'] = df['manufacturer'].str.lower().isin(luxury_brands).astype(int)
print(f"✅ is_luxury")

truck_types = ['truck', 'SUV', 'pickup']
df['is_truck_suv'] = df['type'].isin(truck_types).astype(int)
print(f"✅ is_truck_suv")

# Handle Missing Values
print("\n" + "="*70)
print("📉 GESTION DES VALEURS MANQUANTES")
print("="*70)

if 'size' in df.columns:
    df = df.drop(columns=['size'])
    print("✅ Colonne 'size' supprimée")

critical_cols = ['year', 'manufacturer', 'model', 'odometer', 'fuel', 'transmission']
before = len(df)
df = df.dropna(subset=critical_cols)
print(f"✅ Lignes avec NaN critiques supprimées: {before - len(df):,}")

# Imputation intelligente
for col in ['cylinders', 'condition', 'drive', 'type', 'title_status']:
    if col in df.columns and df[col].isnull().any():
        df[col] = df[col].fillna(df[col].mode()[0])
        print(f"✅ {col}: mode")

if 'paint_color' in df.columns:
    df['paint_color'] = df['paint_color'].fillna('unknown')
    print(f"✅ paint_color: 'unknown'")

if 'lat' in df.columns:
    df['lat'] = df['lat'].fillna(df['lat'].median())
    df['long'] = df['long'].fillna(df['long'].median())
    print(f"✅ lat/long: median")

print(f"\n📊 Dataset après imputation: {df.shape}")

# Encode Categorical
print("\n" + "="*70)
print("🔤 ENCODAGE DES VARIABLES CATÉGORIELLES")
print("="*70)

categorical_cols = ['manufacturer', 'model', 'condition', 'cylinders', 
                    'fuel', 'title_status', 'transmission', 'drive', 
                    'type', 'paint_color', 'state', 'region']

encoders = {}
for col in categorical_cols:
    if col in df.columns and df[col].dtype == 'object':
        if col in ['model', 'region']:
            top_values = df[col].value_counts().head(50).index
            df[col] = df[col].apply(lambda x: x if x in top_values else 'other')
        
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"   ✅ {col}: {len(le.classes_)} catégories")

# Select Features
print("\n" + "="*70)
print("🎯 SÉLECTION DES FEATURES")
print("="*70)

numeric_features = ['year', 'odometer', 'age', 'price_per_year', 
                    'odometer_per_year', 'lat', 'long']
encoded_features = [f'{col}_encoded' for col in categorical_cols 
                   if f'{col}_encoded' in df.columns]
binary_features = ['is_luxury', 'is_truck_suv']

all_features = numeric_features + encoded_features + binary_features
all_features = [f for f in all_features if f in df.columns]

df_final = df[all_features + ['price']].copy()

# FIX CRITICAL: Remplacer toutes les valeurs NaN/inf restantes
print("\n🔧 Nettoyage final des valeurs infinies/NaN...")
df_final = df_final.replace([np.inf, -np.inf], np.nan)
df_final = df_final.fillna(df_final.median())
print("✅ Toutes les inf/NaN remplacées")

# Vérification
print(f"\n🔍 Vérification finale:")
print(f"   NaN restants: {df_final.isnull().sum().sum()}")
print(f"   Inf restants: {np.isinf(df_final.select_dtypes(include=[np.number])).sum().sum()}")

print(f"\n📊 Features: {len(all_features)}")
print(f"📊 Dataset final: {df_final.shape}")

# Save
print("\n" + "="*70)
print("💾 SAUVEGARDE")
print("="*70)

df_final.to_csv(PROCESSED_PATH / "vehicles_processed.csv", index=False)
print(f"✅ vehicles_processed.csv")

df_sample = df_final.sample(n=50000, random_state=42)
df_sample.to_csv(PROCESSED_PATH / "vehicles_sample.csv", index=False)
print(f"✅ vehicles_sample.csv (50k lignes)")

import joblib
joblib.dump(encoders, PROCESSED_PATH / "label_encoders.pkl")
print(f"✅ label_encoders.pkl")

print("\n" + "="*70)
print("✅ PREPROCESSING TERMINÉ !")
print(f"⏰ Fin: {time.strftime('%H:%M:%S')}")
print("="*70)
print("\n🚀 Prochaine étape: python src/03_baseline_models.py")

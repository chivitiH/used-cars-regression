"""
Used Cars Regression - Preprocessing & Feature Engineering
Préparation des données pour le machine learning
"""

import pandas as pd
import numpy as np
import time
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

# Paths
PROCESSED_PATH = Path("data/processed")

print("="*70)
print("🔧 PREPROCESSING & FEATURE ENGINEERING")
print("="*70)
print(f"⏰ Début: {time.strftime('%H:%M:%S')}\n")

# ============================================
# 1. LOAD CLEANED DATA
# ============================================
print("📦 Chargement des données nettoyées...")
start = time.time()
df = pd.read_csv(PROCESSED_PATH / "vehicles_cleaned.csv")
elapsed = time.time() - start

print(f"✅ Chargé en {elapsed:.2f}s")
print(f"📊 Shape: {df.shape}")

# ============================================
# 2. FEATURE ENGINEERING
# ============================================
print("\n" + "="*70)
print("🛠️ FEATURE ENGINEERING")
print("="*70)

# 1. Age (current year - vehicle year)
print("\n📊 Création feature 'age'...")
current_year = 2021  # Dataset est de 2021
df['age'] = current_year - df['year']
print(f"   ✅ age = {current_year} - year")

# 2. Price per year (prix divisé par âge)
print("\n📊 Création feature 'price_per_year'...")
df['price_per_year'] = df['price'] / (df['age'] + 1)  # +1 pour éviter division par 0
print(f"   ✅ price_per_year = price / (age + 1)")

# 3. Odometer per year
print("\n📊 Création feature 'odometer_per_year'...")
df['odometer_per_year'] = df['odometer'] / (df['age'] + 1)
print(f"   ✅ odometer_per_year = odometer / (age + 1)")

# 4. Is luxury brand
print("\n�� Création feature 'is_luxury'...")
luxury_brands = ['porsche', 'bmw', 'mercedes-benz', 'audi', 'lexus', 
                 'tesla', 'jaguar', 'land rover', 'cadillac', 'acura']
df['is_luxury'] = df['manufacturer'].str.lower().isin(luxury_brands).astype(int)
print(f"   ✅ is_luxury (10 marques de luxe)")

# 5. Is truck/SUV
print("\n📊 Création feature 'is_truck_suv'...")
truck_types = ['truck', 'SUV', 'pickup']
df['is_truck_suv'] = df['type'].isin(truck_types).astype(int)
print(f"   ✅ is_truck_suv")

print(f"\n✅ Total features créées: 5")

# ============================================
# 3. HANDLE MISSING VALUES
# ============================================
print("\n" + "="*70)
print("📉 GESTION DES VALEURS MANQUANTES")
print("="*70)

# Drop 'size' (72% NaN, peu utile)
if 'size' in df.columns:
    df = df.drop(columns=['size'])
    print("✅ Colonne 'size' supprimée (72% NaN)")

# Drop rows with missing critical values
critical_cols = ['year', 'manufacturer', 'model', 'odometer', 'fuel', 'transmission']
before = len(df)
df = df.dropna(subset=critical_cols)
print(f"✅ Lignes avec NaN sur features critiques supprimées: {before - len(df):,}")

# Fill remaining NaN with mode/median
print("\n📊 Imputation des NaN restants...")

# Cylinders: mode
if 'cylinders' in df.columns and df['cylinders'].isnull().any():
    mode_cyl = df['cylinders'].mode()[0]
    df['cylinders'].fillna(mode_cyl, inplace=True)
    print(f"   ✅ cylinders: mode = {mode_cyl}")

# Condition: mode
if 'condition' in df.columns and df['condition'].isnull().any():
    mode_cond = df['condition'].mode()[0]
    df['condition'].fillna(mode_cond, inplace=True)
    print(f"   ✅ condition: mode = {mode_cond}")

# Drive: mode
if 'drive' in df.columns and df['drive'].isnull().any():
    mode_drive = df['drive'].mode()[0]
    df['drive'].fillna(mode_drive, inplace=True)
    print(f"   ✅ drive: mode = {mode_drive}")

# Paint color: 'unknown'
if 'paint_color' in df.columns and df['paint_color'].isnull().any():
    df['paint_color'].fillna('unknown', inplace=True)
    print(f"   ✅ paint_color: 'unknown'")

# Type: mode
if 'type' in df.columns and df['type'].isnull().any():
    mode_type = df['type'].mode()[0]
    df['type'].fillna(mode_type, inplace=True)
    print(f"   ✅ type: mode = {mode_type}")

# Title status: mode
if 'title_status' in df.columns and df['title_status'].isnull().any():
    mode_title = df['title_status'].mode()[0]
    df['title_status'].fillna(mode_title, inplace=True)
    print(f"   ✅ title_status: mode = {mode_title}")

# Lat/Long: median
if 'lat' in df.columns and df['lat'].isnull().any():
    df['lat'].fillna(df['lat'].median(), inplace=True)
    df['long'].fillna(df['long'].median(), inplace=True)
    print(f"   ✅ lat/long: median")

print(f"\n✅ Toutes les valeurs manquantes traitées")
print(f"📊 Dataset après imputation: {df.shape}")

# ============================================
# 4. ENCODE CATEGORICAL VARIABLES
# ============================================
print("\n" + "="*70)
print("🔤 ENCODAGE DES VARIABLES CATÉGORIELLES")
print("="*70)

categorical_cols = ['manufacturer', 'model', 'condition', 'cylinders', 
                    'fuel', 'title_status', 'transmission', 'drive', 
                    'type', 'paint_color', 'state', 'region']

encoders = {}
encoded_count = 0

for col in categorical_cols:
    if col in df.columns and df[col].dtype == 'object':
        # Limiter le nombre de catégories pour 'model' et 'region'
        if col in ['model', 'region']:
            # Garder top 50, autres = 'other'
            top_values = df[col].value_counts().head(50).index
            df[col] = df[col].apply(lambda x: x if x in top_values else 'other')
        
        le = LabelEncoder()
        df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        encoded_count += 1
        print(f"   ✅ {col}: {len(le.classes_)} catégories")

print(f"\n✅ Total colonnes encodées: {encoded_count}")

# ============================================
# 5. SELECT FINAL FEATURES
# ============================================
print("\n" + "="*70)
print("🎯 SÉLECTION DES FEATURES FINALES")
print("="*70)

# Features numériques
numeric_features = ['year', 'odometer', 'age', 'price_per_year', 
                    'odometer_per_year', 'lat', 'long']

# Features encodées
encoded_features = [f'{col}_encoded' for col in categorical_cols 
                   if col in df.columns and f'{col}_encoded' in df.columns]

# Features binaires
binary_features = ['is_luxury', 'is_truck_suv']

# Toutes les features
all_features = numeric_features + encoded_features + binary_features
all_features = [f for f in all_features if f in df.columns]

print(f"\n📊 Features finales:")
print(f"   Numériques: {len([f for f in numeric_features if f in df.columns])}")
print(f"   Encodées: {len(encoded_features)}")
print(f"   Binaires: {len(binary_features)}")
print(f"   TOTAL: {len(all_features)}")

# Créer le dataset final
df_final = df[all_features + ['price']].copy()

print(f"\n📊 Dataset final shape: {df_final.shape}")

# ============================================
# 6. SAVE PROCESSED DATA
# ============================================
print("\n" + "="*70)
print("💾 SAUVEGARDE DES DONNÉES PREPROCESSÉES")
print("="*70)

# Sauvegarder le dataset complet
df_final.to_csv(PROCESSED_PATH / "vehicles_processed.csv", index=False)
print(f"✅ Sauvegardé: data/processed/vehicles_processed.csv")

# Créer un sample pour tests rapides (50k lignes)
df_sample = df_final.sample(n=50000, random_state=42)
df_sample.to_csv(PROCESSED_PATH / "vehicles_sample.csv", index=False)
print(f"✅ Sample créé: data/processed/vehicles_sample.csv (50k lignes)")

# Sauvegarder les encoders
import joblib
joblib.dump(encoders, PROCESSED_PATH / "label_encoders.pkl")
print(f"✅ Encoders sauvegardés: data/processed/label_encoders.pkl")

# ============================================
# 7. SUMMARY
# ============================================
print("\n" + "="*70)
print("📊 RÉSUMÉ PREPROCESSING")
print("="*70)

print(f"\n📈 Dataset:")
print(f"   Lignes après cleaning: {len(df_final):,}")
print(f"   Features: {len(all_features)}")
print(f"   Target: price")

print(f"\n🛠️ Features engineering:")
print(f"   - age (current_year - year)")
print(f"   - price_per_year")
print(f"   - odometer_per_year")
print(f"   - is_luxury (10 brands)")
print(f"   - is_truck_suv")

print(f"\n🔤 Encoding:")
print(f"   - {encoded_count} variables catégorielles encodées")
print(f"   - Label Encoding utilisé")

print(f"\n💾 Fichiers générés:")
print(f"   - vehicles_processed.csv ({len(df_final):,} lignes)")
print(f"   - vehicles_sample.csv (50k lignes)")
print(f"   - label_encoders.pkl")

print("\n" + "="*70)
print("✅ PREPROCESSING TERMINÉ !")
print(f"⏰ Fin: {time.strftime('%H:%M:%S')}")
print("="*70)
print("\n🚀 Prochaine étape: python src/03_baseline_models.py")

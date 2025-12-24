"""
Used Cars Regression - EDA (Exploratory Data Analysis)
Analyse exploratoire complète du dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from pathlib import Path

# Style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Paths
DATA_PATH = Path("data/raw")
REPORTS_PATH = Path("reports/figures")
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

print("="*70)
print("🚗 USED CARS - EXPLORATORY DATA ANALYSIS")
print("="*70)
print(f"⏰ Début: {time.strftime('%H:%M:%S')}\n")

# ============================================
# 1. LOAD DATA
# ============================================
print("📦 Chargement des données...")
start = time.time()
df = pd.read_csv(DATA_PATH / "vehicles.csv")
elapsed = time.time() - start
print(f"✅ Chargé en {elapsed:.2f}s")
print(f"📊 Shape: {df.shape}")

# ============================================
# 2. DATA CLEANING - OUTLIERS
# ============================================
print("\n" + "="*70)
print("🧹 NETTOYAGE DES OUTLIERS")
print("="*70)

initial_count = len(df)

# Prix aberrants
print(f"\nPrix avant nettoyage:")
print(f"   Min: ${df['price'].min():,.0f}")
print(f"   Max: ${df['price'].max():,.0f}")
print(f"   Mean: ${df['price'].mean():,.2f}")
print(f"   Median: ${df['price'].median():,.2f}")

# Filtrer prix valides (1000$ à 100,000$)
df = df[(df['price'] >= 1000) & (df['price'] <= 100000)].copy()
print(f"\n✅ Prix filtrés: [1,000$ - 100,000$]")
print(f"   Lignes supprimées: {initial_count - len(df):,}")

# Année valide (1990-2022)
if df['year'].notna().any():
    df = df[(df['year'] >= 1990) & (df['year'] <= 2022)].copy()
    print(f"✅ Années filtrées: [1990 - 2022]")

# Odometer valide (0-300,000 miles)
if df['odometer'].notna().any():
    df = df[(df['odometer'] >= 0) & (df['odometer'] <= 300000)].copy()
    print(f"✅ Odometer filtré: [0 - 300,000 miles]")

print(f"\n📊 Dataset après nettoyage: {len(df):,} lignes")

# ============================================
# 3. DROP USELESS COLUMNS
# ============================================
print("\n" + "="*70)
print("🗑️ SUPPRESSION COLONNES INUTILES")
print("="*70)

cols_to_drop = ['id', 'url', 'region_url', 'image_url', 'VIN', 
                'description', 'county', 'posting_date']

df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])
print(f"✅ {len(cols_to_drop)} colonnes supprimées")
print(f"📊 Colonnes restantes: {len(df.columns)}")

# ============================================
# 4. STATISTIQUES DESCRIPTIVES
# ============================================
print("\n" + "="*70)
print("📊 STATISTIQUES TARGET (PRICE)")
print("="*70)

print(f"\nPrix après nettoyage:")
print(f"   Min: ${df['price'].min():,.0f}")
print(f"   Max: ${df['price'].max():,.0f}")
print(f"   Mean: ${df['price'].mean():,.2f}")
print(f"   Median: ${df['price'].median():,.2f}")
print(f"   Std: ${df['price'].std():,.2f}")

# ============================================
# 5. VISUALISATIONS
# ============================================
print("\n" + "="*70)
print("📈 GÉNÉRATION DES VISUALISATIONS")
print("="*70)

# 1. Distribution du prix
print("\n📊 1. Distribution du prix...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df['price'], bins=50, edgecolor='black', alpha=0.7)
axes[0].set_xlabel('Prix ($)')
axes[0].set_ylabel('Fréquence')
axes[0].set_title('Distribution des Prix', fontweight='bold')
axes[0].grid(alpha=0.3)

axes[1].hist(np.log10(df['price']), bins=50, edgecolor='black', alpha=0.7, color='coral')
axes[1].set_xlabel('Prix (log10)')
axes[1].set_ylabel('Fréquence')
axes[1].set_title('Distribution des Prix (échelle log)', fontweight='bold')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(REPORTS_PATH / '01_price_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("   ✅ 01_price_distribution.png")

# 2. Top 10 Manufacturers
print("\n📊 2. Top 10 constructeurs...")
if 'manufacturer' in df.columns:
    top_manufacturers = df['manufacturer'].value_counts().head(10)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    top_manufacturers.plot(kind='barh', ax=ax, color='steelblue', edgecolor='black')
    ax.set_xlabel('Nombre de véhicules')
    ax.set_ylabel('Constructeur')
    ax.set_title('Top 10 Constructeurs', fontweight='bold', fontsize=14)
    ax.grid(alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / '02_top_manufacturers.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 02_top_manufacturers.png")

# 3. Prix moyen par constructeur (Top 10)
print("\n📊 3. Prix moyen par constructeur...")
if 'manufacturer' in df.columns:
    avg_price_by_manu = df.groupby('manufacturer')['price'].mean().sort_values(ascending=False).head(10)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    avg_price_by_manu.plot(kind='barh', ax=ax, color='coral', edgecolor='black')
    ax.set_xlabel('Prix moyen ($)')
    ax.set_ylabel('Constructeur')
    ax.set_title('Prix Moyen par Constructeur (Top 10)', fontweight='bold', fontsize=14)
    ax.grid(alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / '03_avg_price_by_manufacturer.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 03_avg_price_by_manufacturer.png")

# 4. Prix par année
print("\n📊 4. Prix par année...")
if 'year' in df.columns:
    avg_price_by_year = df.groupby('year')['price'].mean().sort_index()
    
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(avg_price_by_year.index, avg_price_by_year.values, 
            marker='o', linewidth=2, markersize=5, color='steelblue')
    ax.set_xlabel('Année')
    ax.set_ylabel('Prix moyen ($)')
    ax.set_title('Évolution du Prix Moyen par Année', fontweight='bold', fontsize=14)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / '04_price_by_year.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 04_price_by_year.png")

# 5. Prix par odometer
print("\n📊 5. Prix vs Odometer...")
if 'odometer' in df.columns:
    sample = df.sample(n=min(10000, len(df)), random_state=42)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(sample['odometer'], sample['price'], alpha=0.3, s=10)
    ax.set_xlabel('Kilométrage (miles)')
    ax.set_ylabel('Prix ($)')
    ax.set_title('Prix vs Kilométrage', fontweight='bold', fontsize=14)
    ax.grid(alpha=0.3)
    
    # Trendline
    z = np.polyfit(sample['odometer'].dropna(), sample['price'].dropna(), 1)
    p = np.poly1d(z)
    ax.plot(sample['odometer'], p(sample['odometer']), "r--", linewidth=2, label='Tendance')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / '05_price_vs_odometer.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 05_price_vs_odometer.png")

# 6. Prix par type de fuel
print("\n📊 6. Prix par type de carburant...")
if 'fuel' in df.columns:
    fuel_counts = df['fuel'].value_counts()
    fuel_to_plot = fuel_counts[fuel_counts > 1000].index
    df_fuel = df[df['fuel'].isin(fuel_to_plot)]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    df_fuel.boxplot(column='price', by='fuel', ax=ax, patch_artist=True)
    ax.set_xlabel('Type de carburant')
    ax.set_ylabel('Prix ($)')
    ax.set_title('Distribution des Prix par Type de Carburant', fontweight='bold', fontsize=14)
    plt.suptitle('')
    ax.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / '06_price_by_fuel.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 06_price_by_fuel.png")

# 7. Prix par transmission
print("\n📊 7. Prix par transmission...")
if 'transmission' in df.columns:
    trans_counts = df['transmission'].value_counts()
    trans_to_plot = trans_counts[trans_counts > 1000].index
    df_trans = df[df['transmission'].isin(trans_to_plot)]
    
    fig, ax = plt.subplots(figsize=(10, 6))
    df_trans.boxplot(column='price', by='transmission', ax=ax, patch_artist=True)
    ax.set_xlabel('Type de transmission')
    ax.set_ylabel('Prix ($)')
    ax.set_title('Distribution des Prix par Transmission', fontweight='bold', fontsize=14)
    plt.suptitle('')
    ax.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / '07_price_by_transmission.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 07_price_by_transmission.png")

# 8. Matrice de corrélation (features numériques)
print("\n📊 8. Matrice de corrélation...")
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 1:
    corr_matrix = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, ax=ax)
    ax.set_title('Matrice de Corrélation', fontweight='bold', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / '08_correlation_matrix.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✅ 08_correlation_matrix.png")

# ============================================
# 6. MISSING VALUES ANALYSIS
# ============================================
print("\n" + "="*70)
print("📉 ANALYSE DES VALEURS MANQUANTES")
print("="*70)

missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)

if len(missing) > 0:
    print(f"\nColonnes avec NaN:")
    for col, count in missing.items():
        pct = (count / len(df)) * 100
        print(f"   {col}: {count:,} ({pct:.1f}%)")
    
    # Visualisation
    fig, ax = plt.subplots(figsize=(12, 6))
    missing_pct = (missing / len(df)) * 100
    missing_pct.plot(kind='barh', ax=ax, color='coral', edgecolor='black')
    ax.set_xlabel('Pourcentage de NaN (%)')
    ax.set_ylabel('Colonnes')
    ax.set_title('Valeurs Manquantes par Colonne', fontweight='bold', fontsize=14)
    ax.grid(alpha=0.3, axis='x')
    ax.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(REPORTS_PATH / '09_missing_values.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n   ✅ 09_missing_values.png")
else:
    print("✅ Aucune valeur manquante!")

# ============================================
# 7. SAVE CLEANED DATA
# ============================================
print("\n" + "="*70)
print("💾 SAUVEGARDE DES DONNÉES NETTOYÉES")
print("="*70)

# Sauvegarder le dataset nettoyé
output_path = Path("data/processed")
output_path.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path / "vehicles_cleaned.csv", index=False)
print(f"✅ Sauvegardé: data/processed/vehicles_cleaned.csv")
print(f"📊 Shape final: {df.shape}")

# ============================================
# 8. SUMMARY
# ============================================
print("\n" + "="*70)
print("📊 RÉSUMÉ EDA")
print("="*70)

print(f"\n📈 Dataset:")
print(f"   Lignes initiales: 426,880")
print(f"   Lignes finales: {len(df):,}")
print(f"   Colonnes: {len(df.columns)}")

print(f"\n🎯 Target (price):")
print(f"   Range: ${df['price'].min():,.0f} - ${df['price'].max():,.0f}")
print(f"   Moyenne: ${df['price'].mean():,.2f}")
print(f"   Médiane: ${df['price'].median():,.2f}")

print(f"\n📊 Visualisations générées: 9")
print(f"   📁 Dossier: reports/figures/")

print("\n" + "="*70)
print("✅ EDA TERMINÉE !")
print(f"⏰ Fin: {time.strftime('%H:%M:%S')}")
print("="*70)
print("\n🚀 Prochaine étape: python src/02_preprocessing.py")

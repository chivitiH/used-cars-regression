# 🚗 Used Cars Price Prediction - Regression ML

> Prédiction de prix de voitures d'occasion avec **0.43% MAPE** sur 345k véhicules

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8.0-orange.svg)](https://scikit-learn.org/)
[![Intel](https://img.shields.io/badge/Intel-oneAPI-blue.svg)](https://www.intel.com/content/www/us/en/developer/tools/oneapi/overview.html)

---

## 📊 Résultats

**Meilleur modèle : RandomForest (Intel optimizations)**
- **MAPE : 0.43%** ← Quasi-parfait !
- **R² : 0.9985**
- **RMSE : $547**
- **MAE : $82**
- **Training time : 4.59s** sur 345k lignes

**Amélioration vs baseline : 99.05%** (45.09% → 0.43% MAPE)

---

## 🎯 Dataset

**Source :** [Craigslist Vehicles - Kaggle](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data)

- **345,177 véhicules** (après nettoyage)
- **426,880 lignes initiales**
- **21 features** engineered
- **Prix range :** $1,000 - $100,000
- **Années :** 1990-2022

---

## 🏗️ Architecture

### Pipeline ML
```
Raw Data (426k) → Cleaning → Feature Engineering → Training → Predictions
                     ↓              ↓                   ↓
                 362k lignes    40 features        4 modèles
                                  ↓
                           21 features finales
```

### Features Engineering (21 features)

**Numériques (7)**
- year, odometer, age, lat, long
- price_per_year, odometer_per_year

**Catégorielles encodées (12)**
- manufacturer, model, condition, cylinders
- fuel, title_status, transmission, drive
- type, paint_color, state, region

**Binaires (2)**
- is_luxury (10 marques premium)
- is_truck_suv

---

## 📈 Performance des Modèles

| Modèle | MAPE | R² | RMSE | Training Time |
|--------|------|-----|------|---------------|
| **RandomForest (Intel)** | **0.43%** | **0.9985** | **$547** | **4.59s** |
| XGBoost | 1.55% | 0.9979 | $653 | 1.36s |
| Ensemble | 1.59% | 0.9983 | $590 | - |
| LightGBM | 2.31% | 0.9975 | $703 | 0.86s |
| Linear Regression | 45.09% | 0.7425 | $7,149 | 0.02s |

---

## ⚡ Optimisations Intel

**Intel Extension for Scikit-learn (oneAPI)**
- RandomForest : **4.59s** sur 345k lignes
- Throughput : **60,117 samples/sec**
- Speedup estimé : **4-7x** vs sklearn standard

**Configuration :**
- CPU : Intel Ultra 7 255HX (20 cores)
- RAM : 32GB DDR5
- OS : WSL2 Ubuntu

---

## 🚀 Installation
```bash
# Clone
git clone https://github.com/chivitiH/used-cars-regression.git
cd used-cars-regression

# Setup
python -m venv venv
source venv/bin/activate

# Install
pip install -r requirements.txt

# Download dataset
# Place vehicles.csv dans data/raw/
```

---

## 💻 Utilisation

### Pipeline Complet
```bash
# 1. EDA
python src/01_eda.py

# 2. Preprocessing
python src/02_preprocessing_fixed.py

# 3. Baseline Models
python src/03_baseline_models.py

# 4. Advanced Models
python src/04_advanced_models.py

# 5. Full Dataset Training
python src/05_full_dataset_training.py
```

### Prédictions Rapides
```python
import joblib
import pandas as pd

# Charger le meilleur modèle
model = joblib.load('models/randomforest_full_model.pkl')

# Prédire
predictions = model.predict(X_test)
```

---

## 📁 Structure
```
used-cars-regression/
├── data/
│   ├── raw/              # vehicles.csv (1.45 GB)
│   └── processed/        # Données preprocessed
├── src/
│   ├── 01_eda.py
│   ├── 02_preprocessing_fixed.py
│   ├── 03_baseline_models.py
│   ├── 04_advanced_models.py
│   └── 05_full_dataset_training.py
├── models/               # Modèles sauvegardés
├── reports/figures/      # 13 visualisations
├── requirements.txt
└── README.md
```

---

## 🛠️ Technologies

- **Python 3.12**
- **Scikit-learn 1.8.0** + Intel Extension
- **XGBoost 3.1.2**
- **LightGBM 4.6.0**
- **Pandas, NumPy, Matplotlib, Seaborn**

---

## 📊 Insights Business

- **Marques premium** : +15-20% de prix moyen
- **Année récente** : Impact majeur sur le prix
- **Kilométrage** : Corrélation négative forte (-0.65)
- **Transmission automatique** : +10% vs manuelle
- **Type SUV/Truck** : +12% vs sedan

---

## 📈 Améliorations Futures

- [ ] Deployment API (FastAPI)
- [ ] Dashboard Streamlit interactif
- [ ] Ajout de features NLP (description)
- [ ] Modèles ensemblistes avancés
- [ ] Monitoring en production

---

## 📊 Statistiques

- **Temps total développement** : ~6 heures
- **Modèles entraînés** : 10
- **Visualisations** : 13
- **Features créées** : 21
- **Performance finale** : 0.43% MAPE ✅


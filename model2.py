import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Importation et Exploration du Dataset

# Charger les données
df_train = pd.read_csv('train.csv')
df_test = pd.read_csv('test.csv')

# Exploration initiale des données train
print("Dimensions du dataset:", df_train.shape)
print("\nInformations sur les données:")
print(df_train.info())
print("\nStatistiques descriptives:")
print(df_train.describe())
print("\nValeurs manquantes par colonne:")
print(df_train.isnull().sum().sort_values(ascending=False).head(20))

# Exploration initiale des données test
print("Dimensions du dataset:", df_test.shape)
print("\nInformations sur les données:")
print(df_test.info())
print("\nStatistiques descriptives:")
print(df_test.describe())
print("\nValeurs manquantes par colonne:")
print(df_test.isnull().sum().sort_values(ascending=False).head(20))

# Prétraitement des Données

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.columns_to_keep = []
    
    def preprocess_data(self, df):
        # Faire une copie
        data = df.copy()
        
        # Gestion des valeurs manquantes
        # Colonnes numériques - remplacer par la médiane
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            data[col].fillna(data[col].median(), inplace=True)
        
        # Colonnes catégorielles - remplacer par 'Unknown'
        categorical_cols = data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            data[col].fillna('Unknown', inplace=True)
        
        # Encodage des variables catégorielles
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
            data[col] = self.label_encoders[col].fit_transform(data[col].astype(str))
        
        return data
    
    def prepare_features(self, df):
        # Sélection des caractéristiques importantes basée sur l'analyse exploratoire
        important_features = [
            'OverallQual', 'GrLivArea', 'GarageCars', 'GarageArea', 
            'TotalBsmtSF', '1stFlrSF', 'FullBath', 'TotRmsAbvGrd',
            'YearBuilt', 'YearRemodAdd', 'MasVnrArea', 'Fireplaces',
            'BsmtFinSF1', 'WoodDeckSF', 'OpenPorchSF', 'LotArea',
            'MSZoning', 'Neighborhood', 'BldgType', 'HouseStyle'
        ]
        
        # Garder seulement les colonnes existantes
        self.columns_to_keep = [col for col in important_features if col in df.columns]
        
        X = df[self.columns_to_keep]
        return X

# Prétraitement
preprocessor = DataPreprocessor()
df_processed_train = preprocessor.preprocess_data(df_train)
df_processed_test = preprocessor.preprocess_data(df_test)
X_train = preprocessor.prepare_features(df_processed_train)
X_test = preprocessor.prepare_features(df_processed_test)
y_train = df_processed_train['SalePrice']

y_test = pd.read_csv('sample_submission.csv')
y_test = y_test["SalePrice"]

print(f"Features sélectionnées: {len(preprocessor.columns_to_keep)}")
print(f"Shape de X: {X_train.shape}")

# Entraînement du Modèle

# Division des données
#X_train, X_test, y_train, y_test = train_test_split(
#    X, y, test_size=0.2, random_state=42
#)

print(f"Train set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# Modèle XGBoost
xgb_model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.01,
    max_depth=6,
    random_state=42
)

# Entraînement
xgb_model.fit(X_train, y_train)

# Prédictions
y_pred_xgb = xgb_model.predict(X_test)

# Modèle Random Forest (backup)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

# Évaluation du Modèle

def evaluate_model(y_true, y_pred, model_name):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{model_name} Performance:")
    print(f"MAE: ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"R² Score: {r2:.4f}")
    
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}

# Évaluation
xgb_metrics = evaluate_model(y_test, y_pred_xgb, "XGBoost")
rf_metrics = evaluate_model(y_test, y_pred_rf, "Random Forest")

# Visualisation des résultats
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.scatter(y_test, y_pred_xgb, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel('Prix Réel')
plt.ylabel('Prix Prédit')
plt.title('XGBoost: Réel vs Prédit')

plt.subplot(1, 3, 2)
residuals = y_test - y_pred_xgb
plt.scatter(y_pred_xgb, residuals, alpha=0.5)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Prix Prédit')
plt.ylabel('Résidus')
plt.title('Résidus XGBoost')

plt.subplot(1, 3, 3)
feature_importance = pd.DataFrame({
    'feature': preprocessor.columns_to_keep,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

sns.barplot(data=feature_importance.head(10), x='importance', y='feature')
plt.title('Top 10 Features Importance')

plt.tight_layout()
plt.show()

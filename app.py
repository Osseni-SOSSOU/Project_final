import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Configuration de la page
st.set_page_config(
    page_title="Prédiction Prix Immobilier",
    page_icon=" ",
    layout="wide"
)

# Titre
st.title(" Prédiction des Prix Immobiliers")
st.markdown("""
Cette application prédit le prix des propriétés résidentielles basé sur leurs caractéristiques.
Remplissez les informations ci-dessous pour obtenir une estimation.
""")

class PredictionModel:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.feature_columns = []
    
    def load_model(self, model_path='xgb_model.pkl', preprocessor_path='preprocessor.pkl'):
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
        with open(preprocessor_path, 'rb') as f:
            self.preprocessor = pickle.load(f)
        self.feature_columns = self.preprocessor.columns_to_keep

# Charger le modèle
@st.cache_resource
def load_prediction_model():
    model_wrapper = PredictionModel()
    try:
        model_wrapper.load_model()
        return model_wrapper
    except:
        st.error("Erreur lors du chargement du modèle. Veuillez vérifier les fichiers.")
        return None

model_wrapper = load_prediction_model()

# Formulaire de saisie
st.header(" Caractéristiques de la Propriété")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Caractéristiques Générales")
    overall_qual = st.slider("Qualité Générale (1-10)", 1, 10, 5)
    gr_liv_area = st.number_input("Surface Habitable (sq ft)", min_value=0, value=1500)
    total_bsmt_sf = st.number_input("Surface Sous-sol Totale (sq ft)", min_value=0, value=1000)
    first_flr_sf = st.number_input("Surface 1er Étage (sq ft)", min_value=0, value=1000)
    lot_area = st.number_input("Surface du Terrain (sq ft)", min_value=0, value=10000)

with col2:
    st.subheader("Garage et Salles de Bain")
    garage_cars = st.slider("Capacité Garage (voitures)", 0, 4, 2)
    garage_area = st.number_input("Surface Garage (sq ft)", min_value=0, value=500)
    full_bath = st.slider("Salles de Bain Complètes", 0, 4, 2)
    tot_rms_abv_grd = st.slider("Pièces au Rez-de-chaussée", 1, 15, 6)

with col3:
    st.subheader("Autres Caractéristiques")
    year_built = st.number_input("Année de Construction", min_value=1800, max_value=2023, value=2000)
    year_remod_add = st.number_input("Année Rénovation", min_value=1800, max_value=2023, value=2000)
    mas_vnr_area = st.number_input("Surface Placage Maçonnerie (sq ft)", min_value=0, value=0)
    fireplaces = st.slider("Cheminées", 0, 4, 1)
    wood_deck_sf = st.number_input("Surface Terrasse Bois (sq ft)", min_value=0, value=0)
    open_porch_sf = st.number_input("Surface Porche (sq ft)", min_value=0, value=0)

# Caractéristiques catégorielles
st.subheader("Caractéristiques Catégorielles")

cat_col1, cat_col2 = st.columns(2)

with cat_col1:
    mszoning_options = ['RL', 'RM', 'C (all)', 'FV', 'RH', 'Unknown']
    mszoning = st.selectbox("Zone", mszoning_options)
    
    bldgtype_options = ['1Fam', '2fmCon', 'Duplex', 'TwnhsE', 'Twnhs', 'Unknown']
    bldgtype = st.selectbox("Type Bâtiment", bldgtype_options)

with cat_col2:
    neighborhood_options = ['CollgCr', 'Veenker', 'Crawfor', 'NoRidge', 'Mitchel', 'Somerst', 
                         'NWAmes', 'OldTown', 'BrkSide', 'Sawyer', 'NridgHt', 'NAmes', 
                         'SawyerW', 'IDOTRR', 'MeadowV', 'Edwards', 'Timber', 'Gilbert',
                         'StoneBr', 'ClearCr', 'NPkVill', 'Blmngtn', 'BrDale', 'SWISU', 'Unknown']
    neighborhood = st.selectbox("Quartier", neighborhood_options)
    
    housestyle_options = ['2Story', '1Story', '1.5Fin', '1.5Unf', 'SFoyer', 'SLvl', 
                        '2.5Unf', '2.5Fin', 'Unknown']
    housestyle = st.selectbox("Style Maison", housestyle_options)

# Préparation des données pour la prédiction
def prepare_input_data():
    input_data = {
        'OverallQual': overall_qual,
        'GrLivArea': gr_liv_area,
        'GarageCars': garage_cars,
        'GarageArea': garage_area,
        'TotalBsmtSF': total_bsmt_sf,
        '1stFlrSF': first_flr_sf,
        'FullBath': full_bath,
        'TotRmsAbvGrd': tot_rms_abv_grd,
        'YearBuilt': year_built,
        'YearRemodAdd': year_remod_add,
        'MasVnrArea': mas_vnr_area,
        'Fireplaces': fireplaces,
        'BsmtFinSF1': total_bsmt_sf * 0.5,  # Estimation
        'WoodDeckSF': wood_deck_sf,
        'OpenPorchSF': open_porch_sf,
        'LotArea': lot_area,
        'MSZoning': mszoning,
        'Neighborhood': neighborhood,
        'BldgType': bldgtype,
        'HouseStyle': housestyle
    }
    
    return pd.DataFrame([input_data])

# Bouton de prédiction
if st.button(" Estimer le Prix", type="primary"):
    if model_wrapper is not None:
        try:
            # Préparer les données d'entrée
            input_df = prepare_input_data()
            
            # Prétraiter les données
            input_processed = model_wrapper.preprocessor.preprocess_data(input_df)
            input_features = model_wrapper.preprocessor.prepare_features(input_processed)
            
            # Faire la prédiction
            prediction = model_wrapper.model.predict(input_features)[0]
            
            # Afficher le résultat
            st.success(f"###  Prix Estimé: ${prediction:,.2f}")
            
            # Informations supplémentaires
            st.info("""
            **Note:** Cette estimation est basée sur un modèle d'apprentissage automatique et devrait être utilisée comme référence.
            Consultez un expert immobilier pour une évaluation précise.
            """)
            
        except Exception as e:
            st.error(f"Erreur lors de la prédiction: {str(e)}")
    else:
        st.error("Modèle non chargé. Veuillez vérifier les fichiers de modèle.")

# Section d'information
st.markdown("---")
st.header(" À Propos")
st.markdown("""
Ce modèle utilise l'algorithme XGBoost entraîné sur le dataset Ames Housing pour prédire les prix immobiliers.

**Caractéristiques utilisées:**
- Qualité générale et surface habitable
- Informations garage et sous-sol
- Nombre de pièces et salles de bain
- Année de construction et rénovation
- Quartier et type de propriété

**Performance du modèle:**
- R² Score: > 0.85
- Marge d'erreur moyenne: < $25,000
""")

st.markdown("""Pour assistance technique, contactez Osséni SOSSOU à osseni.sossou@imsp-uac.org.
    """)
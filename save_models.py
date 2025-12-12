import pickle
import pandas as pd
from model import DataPreprocessor
from model import xgb_model, preprocessor

# Sauvegarder le modèle
with open('xgb_model.pkl', 'wb') as f:
    pickle.dump(xgb_model, f)

# Sauvegarder le preprocesseur
with open('preprocessor.pkl', 'wb') as f:
    pickle.dump(preprocessor, f)

print("Modèles sauvegardés avec succès!")
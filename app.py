# app.py
# -----------------------------
# Importation des librairies nécessaires
# -----------------------------
import streamlit as st
import pandas as pd
import joblib
import numpy as np

# -----------------------------
# Chargement du modèle XGBoost et des encodeurs sauvegardés
# -----------------------------
# Le modèle a été entraîné et sauvegardé au préalable
model = joblib.load("xgboost_financial_inclusion.pkl")
# Les encodeurs LabelEncoder pour chaque variable catégorielle
encoders = joblib.load("label_encoders.pkl")

# Définition du seuil optimal pour la prédiction binaire
threshold = 0.7  # Tout individu avec probabilité >= 0.7 sera classé "Oui"

# -----------------------------
# Interface utilisateur avec Streamlit
# -----------------------------
st.title("Prédiction de l'inclusion financière en Afrique")
st.write("Cette application prédit la probabilité qu'une personne possède un compte bancaire.")

# -----------------------------
# Champs de saisie pour les caractéristiques
# -----------------------------
# Pour chaque variable catégorielle, on utilise les classes de l'encodeur
country = st.selectbox("Pays", encoders['country'].classes_)
location_type = st.selectbox("Type de localisation", encoders['location_type'].classes_)
cellphone_access = st.selectbox("Accès au téléphone", encoders['cellphone_access'].classes_)
household_size = st.number_input("Taille du ménage", min_value=1, max_value=20, value=3)
age_of_respondent = st.number_input("Âge du répondant", min_value=16, max_value=100, value=35)
gender_of_respondent = st.selectbox("Genre", encoders['gender_of_respondent'].classes_)
relationship_with_head = st.selectbox("Relation avec le chef de ménage", encoders['relationship_with_head'].classes_)
marital_status = st.selectbox("Statut marital", encoders['marital_status'].classes_)
education_level = st.selectbox("Niveau d'éducation", encoders['education_level'].classes_)
job_type = st.selectbox("Type d'emploi", encoders['job_type'].classes_)

# -----------------------------
# Bouton de prédiction
# -----------------------------
if st.button("Prédire"):

    # Création d'un DataFrame avec les valeurs saisies
    input_df = pd.DataFrame({
        'country': [country],
        'location_type': [location_type],
        'cellphone_access': [cellphone_access],
        'household_size': [household_size],
        'age_of_respondent': [age_of_respondent],
        'gender_of_respondent': [gender_of_respondent],
        'relationship_with_head': [relationship_with_head],
        'marital_status': [marital_status],
        'education_level': [education_level],
        'job_type': [job_type]
    })

    # -----------------------------
    # Encodage des colonnes catégorielles
    # -----------------------------
    # On transforme les valeurs textuelles en valeurs numériques grâce aux LabelEncoders
    for col in encoders.keys():
        input_df[col] = encoders[col].transform(input_df[col].astype(str))

    # -----------------------------
    # Prédiction avec le modèle
    # -----------------------------
    y_prob = model.predict_proba(input_df)[:,1]  # Probabilité d'avoir un compte bancaire

    # Application du seuil pour obtenir la prédiction binaire
    y_pred = (y_prob >= threshold).astype(int)

    # -----------------------------
    # Affichage des résultats
    # -----------------------------
    st.write(f"Probabilité d'avoir un compte bancaire : {y_prob[0]*100:.1f}%")
    st.write(f"Prédiction finale : {'Oui' if y_pred[0]==1 else 'Non'} (Seuil utilisé = {threshold})")

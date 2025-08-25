Prédiction de l'Inclusion Financière en Afrique

Cette application interactive permet de prédire si une personne possède un compte bancaire en Afrique à partir de données socio-démographiques. Elle utilise un modèle XGBoost entraîné sur un dataset africain d’inclusion financière et a été développée avec Streamlit.

Fonctionnalités :
- Prédiction de la probabilité de posséder un compte bancaire.
- Interface simple et intuitive avec des champs de saisie pour les caractéristiques socio-démographiques.
- Application d’un seuil optimal pour maximiser le F1-score.

Technologies utilisées :
- Python
- Streamlit
- XGBoost
- Pandas, NumPy
- Scikit-learn

Liens utiles :
- Application en ligne : https://app-financial-inclusion-abtlv8ahtjnrsgvx67jxmu.streamlit.app/
- Notebook Colab : https://colab.research.google.com/drive/1bocuuWYF06ujq5N8zH6ZvEP-iVUlTRix?usp=sharing

Instructions pour exécuter localement :
1. Cloner ce dépôt :
   git clone <URL_DU_REPO>
2. Installer les dépendances :
   pip install -r requirements.txt
3. Lancer l’application :
   streamlit run app.py

# Textes LinkedIn (projets)

Les chiffres viennent de reports/metrics.json du projet. Remplacez [lien] par l'adresse du dépôt GitHub.

## Loyalytics | Analyse de l'attrition client

Conception et développement d'un outil de prédiction du départ de clients télécom, avec explication de chaque score et actions de rétention suggérées.

• Nettoyage et validation du jeu IBM Telco (7 043 clients), analyse exploratoire, pipeline scikit-learn sans fuite de données, comparaison de trois modèles (régression logistique, Random Forest, gradient boosting) par validation croisée.
• Modèle retenu : ROC-AUC de 0,845 sur 1 409 clients de test, 75 % des clients qui partent identifiés (rappel) pour 56 % de précision. Taux de départ observé de 5 % / 23 % / 57 % dans les niveaux de risque faible / moyen / élevé.
• Application web Streamlit avec analyse des segments, simulation d'un profil client, facteurs explicatifs et actions de rétention. 39 tests automatisés, Docker, intégration continue GitHub Actions.
• Interface web réalisée avec l'aide de l'IA.

GitHub : [lien]
Compétences : Python, scikit-learn, pandas, Streamlit

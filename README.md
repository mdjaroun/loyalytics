# Loyalytics

Loyalytics aide une équipe de fidélisation à choisir quels abonnés contacter en priorité. L’application Streamlit permet d’explorer les résiliations d’un opérateur télécom fictif, de saisir un profil client et d’examiner les facteurs qui contribuent à son score.

**Sur les 1 409 clients du jeu de test, le modèle repère 281 des 374 résiliations.** Il signale aussi 224 clients qui sont restés abonnés. Ce compromis correspond à un rappel de 75,1 % et à une précision de 55,6 % au seuil de 0,56.

[Rapport d’analyse (PDF)](docs/Loyalytics_Rapport.pdf) · [Analyse exploratoire](notebooks/01_eda.ipynb) · [Comparaison des modèles](reports/model_comparison.csv)

## Ce que montre le score

| Niveau de risque | Clients dans le jeu de test | Résiliations observées |
|---|---:|---:|
| Faible · score inférieur à 0,30 | 618 | 5,3 % |
| Intermédiaire · de 0,30 à moins de 0,60 | 325 | 23,4 % |
| Élevé · à partir de 0,60 | 466 | 56,9 % |

Le groupe à risque élevé représente un tiers du jeu de test. Le contrat et l’ancienneté sont les deux variables dont la permutation dégrade le plus le classement. L’application permet d’examiner ces facteurs pour un abonné et propose des actions de fidélisation par règles. Leur effet sur les résiliations reste à mesurer en campagne.

![Taux de résiliation observés selon le contrat, les services et le mode de paiement](reports/figures/eda_churn_by_categories.png)

## Données et évaluation

Le jeu **IBM Telco Customer Churn** décrit 7 043 clients, dont 1 869 ont résilié. L’identifiant et le genre sont exclus des variables prédictives. La préparation des données et l’encodage sont intégrés au pipeline scikit-learn. La sélection utilise cinq plis stratifiés sur 5 634 clients. Le seuil maximise le score F1 sur les prédictions d’entraînement hors pli.

| Modèle | ROC-AUC en validation croisée | ROC-AUC sur le test |
|---|---:|---:|
| Forêt aléatoire retenue | 0,847 | 0,845 |
| Gradient boosting par histogrammes | 0,849 | 0,844 |
| Régression logistique pondérée | 0,846 | 0,841 |

L’écart entre les modèles est faible. La règle de sélection privilégie le modèle le plus simple dans une marge de 0,002 par rapport à la meilleure ROC-AUC de validation. Les scores servent à classer les profils. Une validation temporelle et une vérification de la calibration sur des données récentes seraient nécessaires avant tout usage opérationnel.

## Lancer l’application

Le dépôt contient les données et le modèle entraîné. Depuis un terminal, avec Python 3.12 installé :

```bash
git clone https://github.com/mdjaroun/loyalytics.git
cd loyalytics
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

Ouvrir l’adresse locale affichée par Streamlit. Sous Windows PowerShell, activer l’environnement avec `.venv\Scripts\Activate.ps1`.

## Reproduire l’analyse

Depuis la racine du dépôt, dans l’environnement activé :

```bash
python -m pytest -q
PYTHONPATH=src python -m churn.train
```

Le réentraînement actualise le modèle et les résultats. Les fichiers de référence correspondent à une comparaison réalisée sans XGBoost.

| Ressource | Contenu |
|---|---|
| [Code du modèle](src/churn/) | Préparation des variables, entraînement, évaluation et prédiction |
| [Application](app/streamlit_app.py) | Interface Streamlit |
| [Résultats](reports/) | Métriques, tableaux et figures |
| [Données](data/README.md) | Source, attribution et empreinte du fichier |

Code sous [licence MIT](LICENSE).

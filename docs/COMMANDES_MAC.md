# Commandes exactes (MacBook Air M1)

## 1. Prérequis
```bash
git --version || xcode-select --install     # vérifier / installer Git
brew install python@3.12                     # Python 3.12 recommandé (3.14 : compatibilité xgboost/shap non vérifiée)
brew install --cask docker                   # optionnel, seulement pour Docker
```

## 2. Lancer le projet
```bash
unzip loyalytics.zip && cd loyalytics
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

python -m pytest -q                          # 39 tests
PYTHONPATH=src python -m churn.train         # réentraîne (ajoute XGBoost + SHAP), ~5 min
streamlit run app/streamlit_app.py           # http://localhost:8501
```
Si le modèle fourni refuse de se charger (version de scikit-learn différente), `python -m churn.train` le recrée.
Après réentraînement, mettez à jour le tableau de résultats du README avec `reports/model_comparison.csv`
et `reports/metrics.json`, et ajoutez vos captures d'écran de l'app (dossier `docs/`).

## 3. Publier sur GitHub
Créez d'abord un dépôt vide `loyalytics` sur github.com (sans README ni licence), puis :
```bash
cd loyalytics
git init -b main
git config user.name "Votre Nom"          # si pas déjà configuré
git config user.email "vous@exemple.com"
git add .
git commit -m "Add Loyalytics: customer churn prediction project"
git remote add origin https://github.com/VOTRE_PSEUDO/loyalytics.git
git push -u origin main
```
Pensez à remplacer le nom dans `LICENSE` ("Loyalytics Project Authors") par le vôtre.

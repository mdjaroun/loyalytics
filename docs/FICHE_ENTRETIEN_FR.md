# Fiche d'entretien - Loyalytics (prédiction du churn client)

## Pitch (30 secondes)
J'ai construit Loyalytics, un projet complet de prédiction de churn sur le dataset public IBM Telco (7 043 clients, 26,5 % de départs).
Un pipeline scikit-learn sans fuite de données compare Régression Logistique, Random Forest et Gradient Boosting. Le modèle
retenu atteint un ROC-AUC de 0,845 sur un jeu de test jamais utilisé pendant le développement, avec 75 % de rappel et 56 % de
précision. Une application Streamlit permet de scorer un client, de voir les facteurs de risque et d'obtenir des actions de
rétention. Le projet est testé (39 tests pytest), dockerisé et relié à une CI GitHub Actions.

## Le problème business
Retenir un client coûte moins cher qu'en acquérir un nouveau. L'équipe rétention a un budget limité : il faut **classer** les
clients par risque, comprendre **pourquoi** ils partent et décider **quelle action** proposer.

## Les données
* IBM Telco Customer Churn (Apache-2.0), 7 043 clients, 21 colonnes, cible `Churn` (26,5 % de oui).
* Qualité : 11 `TotalCharges` vides, tous des clients à `tenure = 0` (pas encore facturés) -> mis à 0, pas supprimés. Pas de doublons.
* `gender` exclue du modèle : aucun effet (V de Cramér = 0,009) et attribut protégé.

## Ce que révèle l'analyse exploratoire (chiffres réels)
* Contrat mensuel : 42,7 % de churn, contre 2,8 % pour 2 ans.
* Fibre optique 41,9 %, chèque électronique 45,3 %, sans support technique 41,6 %.
* Les clients partants sont plus récents (tenure médiane 10 mois contre 38) et paient plus (74 $ contre 61 $).
* Corrélation n'est pas causalité : contrat, ancienneté et services sont liés entre eux.

## Choix techniques à savoir justifier
| Question probable | Réponse |
|---|---|
| Comment évitez-vous le data leakage ? | Tout le preprocessing et le feature engineering sont dans un `Pipeline` sklearn : ils sont refit sur chaque fold d'entraînement. Le test n'est utilisé qu'une fois. Un test unitaire vérifie que le scaler est calculé sur le train uniquement. |
| Pourquoi ROC-AUC ? | Mesure la qualité du classement indépendamment du seuil, adaptée au déséquilibre 27/73. On ajoute précision/rappel/F1 au seuil choisi. |
| Comment gérez-vous le déséquilibre ? | Class weights dans les modèles (pas de SMOTE : inutile ici et risqué en CV si mal placé). J'ai comparé avec/sans poids : l'AUC ne bouge pas, le rappel à 0,5 passe de 0,51 à 0,79 pour la régression logistique, mais la calibration se dégrade (Brier 0,167 contre 0,138). |
| Comment choisissez-vous le seuil ? | Sur les prédictions out-of-fold du train (maximisation du F1), jamais sur le test. Il existe aussi une version basée sur le coût avec des hypothèses **illustratives** (config.py). |
| Pourquoi Random Forest ? | Règle documentée : meilleur AUC en validation croisée, et à moins de 0,002 près on prend le modèle le plus simple. Honnêtement les trois modèles sont à égalité (AUC test 0,841-0,845) : l'écart est dans le bruit statistique. |
| Quelle est la variable la plus importante ? | `Contract` (baisse d'AUC de 0,10 quand on la mélange), puis `tenure` (0,037) et `InternetService` (0,017). |
| Vos niveaux de risque sont-ils fiables ? | Vérifié sur le test : churn observé 5 % (Low), 23 % (Medium), 57 % (High). |
| Comment expliquez-vous une prédiction individuelle ? | Pour chaque attribut, je le remplace par les valeurs d'un échantillon de clients d'entraînement et je compare la probabilité moyenne : effet = p(client) - p moyenne. Un premier essai avec un client « type » donnait des effets nuls sur le contrat (car le mode est « mensuel ») : je l'ai remplacé. SHAP est branché automatiquement s'il est installé. |
| Limites ? | Dataset unique et statique (pas de validation temporelle), pas de causalité, probabilités non calibrées, `SeniorCitizen` est sensible, gains business basés sur des hypothèses. |

## Résultats à citer
Jeu de test de 1 409 clients, modèle Random Forest, seuil 0,56 : **ROC-AUC 0,845, accuracy 77,5 %, précision 55,6 %, rappel 75,1 %,
F1 0,639**. Matrice de confusion : 811 VN, 224 FP, 93 FN, 281 VP.

## Points de transparence à connaître avant l'entretien
* XGBoost et SHAP n'ont pas pu être exécutés dans l'environnement de développement : le code est présent et s'active si les
  paquets sont installés, mais **les résultats du README viennent d'un run sans XGBoost**. Relancez `python -m churn.train` sur
  votre Mac : le tableau sera régénéré (les chiffres peuvent légèrement changer) et il faudra alors mettre à jour le README.
* L'application Streamlit a été validée par un test de fumée avec un module streamlit simulé, pas dans un navigateur. Faites
  une vraie passe visuelle et ajoutez vos captures d'écran dans `docs/`.
* Le Dockerfile n'a pas été construit.

## Questions à anticiper
1. « Que feriez-vous avec plus de temps ? » -> calibration, uplift modelling, analyse de survie, API FastAPI + MLflow, monitoring de dérive.
2. « Comment déployer ? » -> scoring batch hebdomadaire + API, suivi des métriques, réentraînement planifié.
3. « Et si le coût d'un faux négatif change ? » -> on recalcule le seuil avec la fonction `cost_based_threshold` et de nouvelles hypothèses.

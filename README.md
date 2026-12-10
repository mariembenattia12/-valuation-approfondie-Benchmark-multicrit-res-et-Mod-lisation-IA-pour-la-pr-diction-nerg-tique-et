# Projet 2 — Prédiction énergétique et estimation de la facturation

Projet d'analyse des données énergétiques de SUP'COM, de comparaison de modèles de prédiction, d'estimation tarifaire et de visualisation dans un tableau de bord Streamlit.

## Démarrage

1. Les fichiers SINERT sont à conserver dans `data/raw/SINERT_DATA_CONCENTRATOR/`, organisés par mois.
2. Installer les dépendances :

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

3. Commencer par `notebooks/01_exploration.ipynb`.
4. Exécuter `notebooks/02_pretraitement.ipynb` pour produire `data/processed/sinert_features.csv` avec les trous courts interpolés et les retards temporels.
5. Exécuter `notebooks/03_visualisation.ipynb` pour produire les graphiques dans `results/`.
6. Exécuter `notebooks/04_parametres_consommation.ipynb` pour extraire les totaux, pics, creux et indicateurs de comportement.
7. Exécuter `notebooks/05_structuration_fenetres.ipynb` pour créer les fenêtres de 672 pas et les 11 variables caractéristiques.
8. Exécuter `notebooks/06_benchmark_complet.ipynb` pour entraîner et comparer les 14 modèles sur les quatre sorties `AEa`, `AEr`, `Pmax` et `Smax`.
   Le fichier `notebooks/06_benchmark.ipynb` est conservé comme ancien benchmark simplifié. Pour l'exécution Kaggle, le notebook complet d'origine reste disponible dans `notebooks/phase2_kaggle_benchmark.ipynb`.
9. Pour entraîner les 14 modèles sur Colab/Kaggle, suivre `notebooks/PHASE2_REMOTE_EXECUTION_GUIDE.md` et exécuter `notebooks/PHASE2_BENCHMARK_14_MODELS.ipynb`. Ne pas lancer le benchmark complet sur un environnement local sans GPU.
10. Après avoir placé l'export complet dans `phase2_benchmark_results/`, exécuter `python -m src.phase3_billing_native` pour calculer les factures réelles/prédites, les écarts TND/% et le rapprochement avec la facture de référence.
    Le calcul respecte le tarif uniforme de la facture; les résultats sont explicitement signalés comme partiels lorsque la période contient des trous de données.
11. Exécuter `notebooks/08_evaluation_multicriteres.ipynb` pour produire le classement multi-critères de la Phase 4.
12. Exécuter `notebooks/09_validation_corrections.ipynb` pour vérifier automatiquement l’interpolation historique et l’intégration des ressources dans le classement.
13. Consulter `RAPPORT_FINAL.md` pour le bilan par rapport à l’énoncé, les résultats, les limites et les recommandations.
14. Lancer le tableau de bord quand les données préparées et les résultats existent :

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
   ```

### Tableau de bord SCADA — Phase 5

- **Analyse historique** : sélectionner la période et le paramètre pour consulter le profil journalier, la série temporelle, le pic et le creux.
- **Benchmark IA** : superposer les prédictions Phase 2 aux mesures réelles, puis comparer les métriques par modèle et par cible.
- **Module financier** : comparer les factures Phase 3, consulter leur décomposition mensuelle et ventiler le coût énergétique par plage horaire.
- **Alertes** : surveiller la puissance demandée par rapport à la puissance souscrite, ainsi que le facteur de puissance historique et prédit.

Le tableau de bord privilégie l'export natif à 15 minutes des 14 modèles dans `phase2_benchmark_results/`, puis cherche dans `results/resultats_phase2/`. Les modules de facturation et d'évaluation utilisent les résultats de `results/resultats_phase3/` et `results/resultats_phase4/`. Les exports générés par les phases doivent donc être présents localement. L'export SINERT actuel ne fournit pas d'identifiant distinct de compteur : l'analyse historique porte sur le compteur présent dans cet export. Les plages horaires servent à ventiler l'énergie; la facture de référence utilisée ici applique un tarif uniforme.

## Organisation

- `data/raw/` : fichiers originaux, jamais modifiés. Les exports SINERT observés sont des CSV séparés par `;` et des fichiers Excel.
- `data/processed/` : données nettoyées et fenêtres temporelles.
- `notebooks/` : exploration et expérimentations.
- `src/` : code réutilisable du projet.
- `app/` : interface Streamlit.
- `results/` : prédictions, métriques et graphiques exportés.

## Règles importantes

- Les séparations entraînement/validation/test doivent respecter l'ordre temporel.
- Les transformations apprises, comme la normalisation, doivent être ajustées uniquement sur l'entraînement.
- Les tarifs doivent être configurés dans `config/tariff.example.json`, puis adaptés avec la grille tarifaire validée.

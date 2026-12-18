# Projet 15 : Détection d'anomalies dans le trafic réseau par autoencodeur

Projet de ML en Python. Un autoencodeur est entraîné sur le trafic **normal** de NSL-KDD ;
une erreur de reconstruction élevée signale une anomalie. Comparaison avec Isolation Forest,
puis améliorations (autoencodeur débruitant, seuil optimisé, Random Search).

## Équipe
| Étudiant | Rôle | Notebook |
|---|---|---|
| P1 | Données et prétraitement | `notebooks/01_data_preprocessing.ipynb` |
| P2 | Baseline + Isolation Forest | `notebooks/02_baseline_and_isolation_forest.ipynb` |
| P3 | Améliorations | `notebooks/03_improvements.ipynb` |
| P4 | Évaluation finale + article | `notebooks/04_final_evaluation.ipynb` |

## Structure
- `data/raw/` : fichiers NSL-KDD d'origine (non versionnés)
- `data/processed/` : tableaux `.npy` et scaler
- `src/` : code réutilisable (`data.py`, `metrics.py`, `models.py`)
- `notebooks/` : un notebook par étudiant, à exécuter dans l'ordre 01 → 04
- `models/`, `results/`, `figures/` : sorties
- `paper/` : article IEEE
- `docs/handover_notes.md` : notes de passation

## Installation
```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Données
Télécharger `KDDTrain+.txt` et `KDDTest+.txt` (NSL-KDD) et les placer dans `data/raw/`.

## Reproductibilité
`SEED = 42` partout. Exécuter les notebooks dans l'ordre 01 → 04.

## Workflow Git
Branches : `main`, `p1-data`, `p2-baseline`, `p3-improvements`, `p4-evaluation`.
Chaque étudiant fait une pull request vers `main` à la fin de sa partie.

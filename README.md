# Adaptive Transformer Budgeted Selection

Ce répertoire centralise l'implémentation de **l'attention adaptative** proposée pour réduire le coût d'inférence des Transformers tout en limitant la chute de performance.

## Structure du projet

- `models.py` : Entités du modèle (Baseline et Modèle Adaptatif).
- `main.py` : Script CLI principal pour lancer l'entraînement sur cluster.
- `dataset.py` : Fonctions pour importer les données (SNLI, IMDB, etc.).
- `metrics.py` : Calcul des métriques d'évaluation (F1, AUC, Acc).

## Lancer l'entraînement sur cluster (Script CLI)

La version python native (`main.py`) implémente la nouvelle stratégie de régularisation via pondération $\alpha$ et une pénalité normalisée sur la perte Baseline.

### Commandes usuelles :

**1. Entraîner une Baseline**
```bash
python main.py --model_type baseline \
               --dataset snli \
               --epochs 10 \
               --batch_size 32 \
               --learning_rate 5e-5 \
               --save_dir ./checkpoints
```

**2. Entraîner le Modèle Adaptatif (Cas 2 : Intervalle $[0.2, 0.8]$) — Nouvelle Formule Normalisée**
Une fois la Baseline finalisée, relevez sa perte de validation moyenne (ex : `1.25`) pour étalonner la pénalité. L'hyperparamètre `--alpha` devient purement un poids entre $0$ (pas de budget) et $1$ (focus complet sur le budget) :
```bash
python main.py --model_type adaptive \
               --use_normalized \
               --baseline_loss 1.25 \
               --s_min 0.2 \
               --s_max 0.8 \
               --alpha 0.5 \
               --dataset snli \
               --epochs 10 \
               --save_dir ./checkpoints
```

**3. Ancienne formulation mathématique (Auto-calibrée)**
Pour utiliser l'addition scalaire originale sans interpolation convexe, ne précisez pas `--use_normalized` :
```bash
python main.py --model_type adaptive \
               --s_min 0.2 \
               --s_max 0.8 \
               --alpha 0.0125 \
               --dataset snli \
               --epochs 10
```

### Options Supplémentaires
* `--delay_adaptive` : Force $100\%$ des têtes sur les 5 premières epochs sans appliquer la pénalité adaptative (utile comme étape de *warmup* de classification).
* `--s_target` : (Cas 1) Fige une cible de budget unique (ex: `--s_target 0.8`). À utiliser à la place de `s_min` et `s_max`.
* `--entropy_weight` : Force une distribution de probabilité variée sur le choix des têtes.

# Détection de toits sur images aériennes – focus prétraitement

Projet « Analyse et restitution » – Sujet 2 (proposé par Ikram Chourib). Soutenance le 15/03/2027.

## Problématique

À **modèle fixé** (YOLO11-seg, 30 époques, graine fixe), quels prétraitements rendent les images
homogènes et améliorent la détection de toits, en particulier **quand on change de zone ou de capteur** ?
La contribution est une **preuve chiffrée** (ablation + écart source/cible + étude de résolution),
pas un modèle de plus.

## Cadrage

| Élément | Choix |
|---|---|
| Niveau | **Segmentation d'instances** (contours et surfaces) ; la détection (boîtes) est dérivée des masques |
| Jeu principal (source) | Jeu fourni : 364 tuiles RGB 1024×1024, centre de **Toulouse** (tuiles XYZ zoom 20, ≈ 0,3 km²) |
| Cibles (hors domaine) | (1) même zone, **autre capteur** : IGN BD ORTHO (Licence Ouverte) ; (2) **autre ville française** IGN + bâtiments BD TOPO ; (3) **INRIA Aerial** (Austin, Chicago, Vienne, 30 cm) |
| Découpage | **Par zone géographique** (blocs de tuiles + bande tampon), jamais par tuile aléatoire |
| Modèle d'ablation | YOLO11s-seg (Ultralytics) ; comparaison : Mask R-CNN, RT-DETR/DETR, SAM 3 |
| Métriques | mAP@0.5, mAP@0.5:0.95, P/R/F1, IoU/Dice pixel, erreur relative de surface, écart source/cible, temps/km² |

Plan détaillé : **[PLAN.md](PLAN.md)**.

## Rôles

| Membre A – Données et prétraitement | Membre B – Modèles et évaluation |
|---|---|
| Téléchargement, découpage par zone, conversion des annotations, pipeline de prétraitement, tuilage/reconstitution, SAM 3, surface, carte, démo | Contrôle visuel, stats de tailles, augmentation, YOLO, Mask R-CNN, DETR, mAP/IoU, écart source/cible, graines, tableaux/figures |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download.py            # remplit data/ (aucune image dans git)
python scripts/make_splits.py         # data/splits/splits_v1.csv
python scripts/convert_annotations.py # instances -> YOLO-seg + COCO
```

## Reproduire les tableaux

| Tableau | Commande |
|---|---|
| Référence | `python scripts/train.py --config configs/ablation/A00_reference.yaml --seed 0` |
| Ablation | `python scripts/run_ablation.py --configs configs/ablation --seeds 0` puis `--top 3 --seeds 0 1 2` |
| Domaine | `python scripts/run_domain.py --config configs/domain/toulouse_to_ign_sameplace.yaml` |
| Résolution | `python scripts/run_resolution.py --config configs/resolution/gsd_sweep.yaml` |
| Modèles | `python scripts/train.py --config configs/models/compare.yaml` |
| Carte + surface | `python scripts/predict_zone.py --zone test` |
| Tableaux finaux | `python scripts/make_tables.py` |

Toutes les expériences sont journalisées dans `results/experiences.csv`.

## Structure

```
├── configs/      une configuration YAML par expérience (héritage de base.yaml)
├── data/         vide sur GitHub, rempli par scripts/download.py
├── scripts/      téléchargement, découpage, conversion, entraînement, évaluation
├── src/
│   ├── data/          tuiles XYZ, E/S, splits spatiaux
│   ├── preprocessing/ tuilage, couleurs, contraste, histogrammes, résolution, augmentation
│   ├── models/        YOLO, Mask R-CNN, DETR, SAM 3
│   ├── evaluation/    mAP, IoU/Dice, surface, statistiques
│   ├── geo/           fusion des tuiles, vectorisation, carte
│   └── utils/         config, graines, journalisation
├── notebooks/    exploration et figures
├── results/      experiences.csv, tableaux, figures, cartes
├── app/          démonstration Gradio
├── tests/        tests unitaires
└── docs/         rapport, présentation, journal
```

## Données et licences

Les images ne sont pas versionnées. IGN BD ORTHO / BD TOPO : Licence Ouverte Etalab 2.0 (« Source : IGN »).
INRIA Aerial Image Labeling : usage académique avec citation. **La provenance du jeu fourni reste à
confirmer** avec l'enseignante, car les captures Google Earth sont exclues.

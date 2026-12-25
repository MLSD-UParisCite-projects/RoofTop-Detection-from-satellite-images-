# Suivi des Contributions du Binôme (`CONTRIBUTIONS.md`)

> **Règle du cahier des charges :** Ce fichier liste **qui a fait quoi**, est mis à jour **à chaque séance** et à **chaque Pull Request fusionnée**.  
> Les deux membres ont un périmètre principal mais **doivent savoir expliquer tout le projet** le jour de la soutenance (15/03/2027).

---

## 1. Identification des membres et périmètres (selon le CDC)

| Rôle | Prénom & Nom | Pseudo GitHub | Périmètre principal |
| :--- | :--- | :--- | :--- |
| **Membre A** — *Données et prétraitement* | Oussama KHALDI | [@RobotTopDZ](https://github.com/RobotTopDZ) | Téléchargement, découpage par zone, conversion des annotations, pipeline paramétrable (YAML), figures avant/après, tuilage et reconstitution, **SAM 3**, erreur de surface, carte finale, démonstration (Streamlit/Gradio) |
| **Membre B** — *Modèles et évaluation* | Monsef BOUDALIA | [@monci2004](https://github.com/monci2004) | Contrôle visuel, statistiques sur la taille des bâtiments, augmentation de données (Albumentations), **YOLO (modèle d'ablation)**, **Mask R-CNN**, **DETR / RT-DETR**, mAP, IoU, écart source/cible, graines multiples, tableaux et figures de résultats |
| **En commun** | Oussama KHALDI & Monsef BOUDALIA | — | Étude d'ablation, interprétation, relecture croisée des PR, rapport technique (15–20 pages), présentation PowerPoint (6–10 diapos), soutenance |

---

## 2. Synthèse d'avancement par Sprint

| Sprint | Période | Tâches Membre A | Tâches Membre B | Tâches Commun | Statut |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Séance 1 — Lancement** | 10/11/2026 | — | — | 1 / 1 | ✅ Fait |
| **Sprint 1 — Données, Split & YOLO Référence (Séance 2)** | 24/12 – 05/01/2027 | 0 / 4 | 2 / 5 | 0 / 1 | 🚧 En cours |
| **Sprint 2 — Pipeline YAML, Augment & Métriques** | 06/01 – 18/01/2027 | 0 / 5 | 0 / 4 | 0 / 1 | ⏳ À faire |
| **Sprint 3 — Ablation & 3 Graines** | 19/01 – 02/02/2027 | 0 / 2 | 0 / 3 | 0 / 1 | ⏳ À faire |
| **Sprint 4 — Domaine & Résolution** | 03/02 – 15/02/2027 | 0 / 2 | 0 / 2 | 0 / 1 | ⏳ À faire |
| **Sprint 5 — Modèles, Carte, Surface & Démo (Séance 3)** | 16/02 – 28/02/2027 | 0 / 4 | 0 / 3 | 0 / 1 | ⏳ À faire |
| **Sprint 6 — Rapport, Slides, Vidéo & `v1.0`** | 01/03 – 15/03/2027 | 0 / 3 | 0 / 2 | 0 / 4 | ⏳ À faire |

---

## 3. Journal des contributions (mis à jour à chaque séance / PR)

**Statuts :** `⏳ À faire` · `🚧 En cours` · `👀 En revue (PR)` · `✅ Fait`

| Date | Séance / Sprint | Membre | Tâche réalisée | Branche / PR | Relecteur PR | Livrable / Commit | Statut |
| :--- | :---: | :---: | :--- | :--- | :---: | :--- | :---: |
| 2026-11-10 | Séance 1 | A + B | Cadrage, création du dépôt GitHub, structure, `README.md` | `main` | A + B | `7e69fa1`, `87a768d` | ✅ Fait |
| 2026-12-24 | Sprint 1 | B | `ROOF-05` : validation env + socle `src/utils/` (`config`, `seed`, `device`, `logging`) + tests unitaires | `monsef-sprint1` | A *(à relire)* | `94b760e` | ✅ Fait |
| 2026-12-25 | Sprint 1 | B | `ROOF-06` : contrôle d'intégrité, planches visuelles et note sur la qualité des labels | `monsef-sprint1` | A *(à relire)* | `scripts/check_labels.py`, `label_quality_note.md` | ✅ Fait |

---

## 4. Suivi des points hebdomadaires (30 min pendant le travail autonome)

| Date | Présents | Fait cette semaine | Blocages / Points à vérifier | Prochaines actions |
| :--- | :---: | :--- | :--- | :--- |
| 2026-11-10 | A + B | Cadrage sujet, dépôt GitHub créé | Vérifier provenance/résolution exacte des images fournies | Lancer Sprint 1 (split par zone + baseline YOLO) |
| *AAAA-MM-JJ* | *A + B* | | | |

---

## 5. Matrice finale « Qui a fait quoi ? » (préparation soutenance)

| Volet du projet | Responsable principal | Relecture / Validation |
| :--- | :---: | :---: |
| Téléchargement, découpage par zone, conversion YOLO & COCO | Membre A | Membre B |
| Contrôle visuel & statistiques tailles de bâtiments | Membre B | Membre A |
| Pipeline YAML, figures avant/après, tuilage & reconstitution | Membre A | Membre B |
| Augmentation de données (Albumentations) | Membre B | Membre A |
| YOLO (référence & ablation), Mask R-CNN, DETR / RT-DETR | Membre B | Membre A |
| SAM 3 (invite texte `"roof"` / boîtes YOLO → masques) | Membre A | Membre B |
| Métriques (mAP, IoU, Dice, écart source/cible, 3 graines) & tableaux/figures | Membre B | Membre A |
| Erreur de surface, carte finale & démonstration (Streamlit/Gradio) | Membre A | Membre B |
| Ablation, interprétation, rapport (15–20 p.) & présentation (6–10 slides) | A + B | A + B |

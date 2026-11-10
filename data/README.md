# data/

Vide sur GitHub. Rempli par `python scripts/download.py` (voir PLAN.md §4).

| Dossier | Contenu |
|---|---|
| `raw/toulouse_xyz20/` | Jeu fourni par l'enseignante : 364 tuiles 1024×1024 RGB, labels YOLO-seg (classe 0 = roof). Noms = indices de tuile XYZ (Web Mercator, zoom 20) `x_y.jpg`. |
| `external/` | Domaines cibles : IGN BD ORTHO (même zone / autre ville), INRIA Aerial (Austin, Chicago, Vienne…). |
| `interim/` | Mosaïque, masques globaux, instances, COCO, GeoPackage. |
| `processed/<config_hash>/` | Jeux matérialisés après prétraitement (un par configuration d'ablation). |
| `splits/` | `splits_v1.csv` : tuile → split (découpage **par zone**, versionné dans git). |

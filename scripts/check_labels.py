"""Contrôle d'intégrité et contrôle visuel des labels YOLO-seg (ROOF-06).

Vérifie la correspondance 1-pour-1 images/labels, la validité géométrique des
polygones, détecte les cas atypiques (tuiles denses/mitoyennes, toits coupés en
bord de tuile, tuiles peu ou non annotées), génère les planches de contrôle dans
``results/figures/`` et produit ``docs/journal/label_quality_note.md``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SPLITS = ("train", "val", "test")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

# Palette RGB très contrastée pour distinguer visuellement les instances voisines
INSTANCE_COLORS_RGB: tuple[tuple[int, int, int], ...] = (
    (0, 255, 255),    # cyan
    (57, 255, 20),    # vert fluo
    (255, 230, 0),    # jaune
    (255, 64, 160),   # magenta
    (255, 140, 0),    # orange
    (80, 180, 255),   # bleu clair
    (255, 80, 80),    # rouge clair
    (190, 120, 255),  # violet clair
)


@dataclass
class PolygonInfo:
    class_id: int
    points_norm: np.ndarray  # shape (N, 2), float64
    area_norm: float
    touches_border: bool


@dataclass
class TileReport:
    split: str
    stem: str
    image_path: Path
    label_path: Path | None
    width: int = 0
    height: int = 0
    image_readable: bool = True
    missing_label: bool = False
    empty_label: bool = False
    polygons: list[PolygonInfo] = field(default_factory=list)
    malformed_lines: int = 0
    invalid_polygons: int = 0
    zero_area_polygons: int = 0
    oob_coords: int = 0
    unexpected_classes: set[int] = field(default_factory=set)
    coverage_ratio: float = 0.0
    max_poly_area_ratio: float = 0.0
    border_poly_count: int = 0


@dataclass
class SplitSummary:
    split: str
    n_images: int
    n_labels: int
    missing_labels: list[str]
    orphan_labels: list[str]
    unreadable_images: list[str]
    image_sizes: set[tuple[int, int]]
    tiles: list[TileReport]

    @property
    def n_empty_labels(self) -> int:
        return sum(1 for t in self.tiles if t.empty_label)

    @property
    def n_polygons(self) -> int:
        return sum(len(t.polygons) for t in self.tiles)

    @property
    def n_malformed_lines(self) -> int:
        return sum(t.malformed_lines for t in self.tiles)

    @property
    def n_invalid_polygons(self) -> int:
        return sum(t.invalid_polygons for t in self.tiles)

    @property
    def n_zero_area_polygons(self) -> int:
        return sum(t.zero_area_polygons for t in self.tiles)

    @property
    def n_oob_coords(self) -> int:
        return sum(t.oob_coords for t in self.tiles)

    @property
    def unexpected_classes(self) -> set[int]:
        out: set[int] = set()
        for t in self.tiles:
            out.update(t.unexpected_classes)
        return out

    @property
    def n_border_polygons(self) -> int:
        return sum(t.border_poly_count for t in self.tiles)


def _polygon_area_norm(pts: np.ndarray) -> float:
    """Aire d'un polygone en coordonnées normalisées (formule du lacet)."""
    x = pts[:, 0]
    y = pts[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _compute_coverage_ratio(
    polygons: list[PolygonInfo], grid_size: int = 256
) -> float:
    """Fraction de la tuile couverte par l'union des polygones (masque raster)."""
    if not polygons:
        return 0.0
    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for poly in polygons:
        pts_px = np.round(poly.points_norm * (grid_size - 1)).astype(np.int32)
        pts_px = np.clip(pts_px, 0, grid_size - 1)
        cv2.fillPoly(mask, [pts_px], 1)
    return float(mask.mean())


def _parse_label_file(
    label_path: Path, border_eps: float, expected_class: int = 0
) -> tuple[list[PolygonInfo], int, int, int, int, set[int]]:
    """Parse un fichier label YOLO-seg et retourne polygones + compteurs d'anomalies."""
    polygons: list[PolygonInfo] = []
    malformed_lines = 0
    invalid_polygons = 0
    zero_area_polygons = 0
    oob_coords = 0
    unexpected_classes: set[int] = set()

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return (
            polygons,
            malformed_lines,
            invalid_polygons,
            zero_area_polygons,
            oob_coords,
            unexpected_classes,
        )

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            malformed_lines += 1
            continue
        try:
            class_id = int(parts[0])
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            malformed_lines += 1
            continue

        if class_id != expected_class:
            unexpected_classes.add(class_id)

        if len(coords) % 2 != 0:
            malformed_lines += 1
            continue

        n_pts = len(coords) // 2
        if n_pts < 3:
            invalid_polygons += 1
            continue

        pts = np.asarray(coords, dtype=np.float64).reshape(n_pts, 2)
        oob_mask = (pts < 0.0) | (pts > 1.0) | ~np.isfinite(pts)
        oob_coords += int(np.count_nonzero(oob_mask))

        area = _polygon_area_norm(pts)
        if area <= 1e-10:
            zero_area_polygons += 1

        touches_border = bool(
            np.any(
                (pts[:, 0] <= border_eps)
                | (pts[:, 0] >= 1.0 - border_eps)
                | (pts[:, 1] <= border_eps)
                | (pts[:, 1] >= 1.0 - border_eps)
            )
        )
        polygons.append(
            PolygonInfo(
                class_id=class_id,
                points_norm=pts,
                area_norm=area,
                touches_border=touches_border,
            )
        )

    return (
        polygons,
        malformed_lines,
        invalid_polygons,
        zero_area_polygons,
        oob_coords,
        unexpected_classes,
    )


def _read_image_size(image_path: Path) -> tuple[int, int] | None:
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    h, w = img.shape[:2]
    return (w, h)


def inspect_split(
    dataset_dir: Path, split: str, border_eps: float
) -> SplitSummary:
    """Audit complet d'un split (images/{split} et labels/{split})."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    if not img_dir.is_dir():
        raise FileNotFoundError(f"Dossier d'images introuvable : {img_dir}")
    if not lbl_dir.is_dir():
        raise FileNotFoundError(f"Dossier de labels introuvable : {lbl_dir}")

    img_map = {
        p.stem: p
        for p in sorted(img_dir.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }
    lbl_map = {
        p.stem: p
        for p in sorted(lbl_dir.iterdir())
        if p.is_file() and p.suffix.lower() == ".txt"
    }

    missing_labels = sorted(set(img_map) - set(lbl_map))
    orphan_labels = sorted(set(lbl_map) - set(img_map))
    unreadable_images: list[str] = []
    image_sizes: set[tuple[int, int]] = set()
    tiles: list[TileReport] = []

    for stem, img_path in img_map.items():
        lbl_path = lbl_map.get(stem)
        tile = TileReport(
            split=split,
            stem=stem,
            image_path=img_path,
            label_path=lbl_path,
            missing_label=(lbl_path is None),
        )

        size = _read_image_size(img_path)
        if size is None:
            tile.image_readable = False
            unreadable_images.append(img_path.name)
        else:
            tile.width, tile.height = size
            image_sizes.add(size)

        if lbl_path is not None:
            (
                polygons,
                malformed,
                invalid,
                zero_area,
                oob,
                unexpected_cls,
            ) = _parse_label_file(lbl_path, border_eps=border_eps)
            tile.polygons = polygons
            tile.malformed_lines = malformed
            tile.invalid_polygons = invalid
            tile.zero_area_polygons = zero_area
            tile.oob_coords = oob
            tile.unexpected_classes = unexpected_cls
            tile.empty_label = len(polygons) == 0
            tile.coverage_ratio = _compute_coverage_ratio(polygons)
            tile.max_poly_area_ratio = (
                max((p.area_norm for p in polygons), default=0.0)
            )
            tile.border_poly_count = sum(1 for p in polygons if p.touches_border)

        tiles.append(tile)

    return SplitSummary(
        split=split,
        n_images=len(img_map),
        n_labels=len(lbl_map),
        missing_labels=missing_labels,
        orphan_labels=orphan_labels,
        unreadable_images=unreadable_images,
        image_sizes=image_sizes,
        tiles=tiles,
    )


def render_tile_overlay(tile: TileReport, out_size: int = 512) -> np.ndarray:
    """Charge l'image RGB, superpose les polygones par instance et redimensionne."""
    bgr = cv2.imread(str(tile.image_path), cv2.IMREAD_COLOR)
    if bgr is None:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != out_size or rgb.shape[1] != out_size:
        rgb = cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)

    overlay = rgb.copy()
    h, w = rgb.shape[:2]

    for idx, poly in enumerate(tile.polygons):
        color = INSTANCE_COLORS_RGB[idx % len(INSTANCE_COLORS_RGB)]
        pts = np.empty_like(poly.points_norm, dtype=np.int32)
        pts[:, 0] = np.clip(np.round(poly.points_norm[:, 0] * (w - 1)), 0, w - 1)
        pts[:, 1] = np.clip(np.round(poly.points_norm[:, 1] * (h - 1)), 0, h - 1)
        cv2.fillPoly(overlay, [pts], color)

    blended = cv2.addWeighted(overlay, 0.30, rgb, 0.70, 0.0)

    for idx, poly in enumerate(tile.polygons):
        color = INSTANCE_COLORS_RGB[idx % len(INSTANCE_COLORS_RGB)]
        pts = np.empty_like(poly.points_norm, dtype=np.int32)
        pts[:, 0] = np.clip(np.round(poly.points_norm[:, 0] * (w - 1)), 0, w - 1)
        pts[:, 1] = np.clip(np.round(poly.points_norm[:, 1] * (h - 1)), 0, h - 1)
        cv2.polylines(blended, [pts], isClosed=True, color=color, thickness=2)

    return blended


def select_representative_tiles(
    tiles: list[TileReport], count: int, seed: int
) -> list[TileReport]:
    """Sélectionne ``count`` tuiles représentatives couvrant la plage de densité."""
    readable = [t for t in tiles if t.image_readable]
    if len(readable) <= count:
        return readable

    ordered = sorted(
        readable, key=lambda t: (len(t.polygons), t.coverage_ratio, t.stem)
    )
    rng = np.random.default_rng(seed)
    # Découpage en `count` strates puis choix reproductible d'une tuile par strate
    strata = np.array_split(np.arange(len(ordered)), count)
    chosen = [ordered[int(rng.choice(s))] for s in strata if len(s) > 0]
    return chosen


def select_edge_cases(
    all_tiles: list[TileReport], per_category: int = 3
) -> list[tuple[str, TileReport]]:
    """Sélectionne les cas atypiques : denses/mitoyens, bords, peu/pas annotés."""
    readable = [t for t in all_tiles if t.image_readable]
    selected: list[tuple[str, TileReport]] = []
    used: set[tuple[str, str]] = set()

    def _pick(label: str, candidates: list[TileReport]) -> None:
        picked = 0
        for tile in candidates:
            key = (tile.split, tile.stem)
            if key in used:
                continue
            selected.append((label, tile))
            used.add(key)
            picked += 1
            if picked >= per_category:
                break

    # 1. Tuiles très denses / gros blocs mitoyens fusionnés
    dense_candidates = sorted(
        readable,
        key=lambda t: (t.coverage_ratio, t.max_poly_area_ratio, len(t.polygons)),
        reverse=True,
    )
    _pick("Dense / mitoyen", dense_candidates)

    # 2. Tuiles avec le plus de toits coupés en bord de tuile
    border_candidates = sorted(
        readable,
        key=lambda t: (t.border_poly_count, len(t.polygons), t.coverage_ratio),
        reverse=True,
    )
    _pick("Bords coupés", border_candidates)

    # 3. Tuiles avec aucune ou très peu d'annotations (risque de toits oubliés)
    sparse_candidates = sorted(
        readable,
        key=lambda t: (len(t.polygons), t.coverage_ratio, t.stem),
    )
    _pick("Peu / 0 label", sparse_candidates)

    return selected


def save_contact_sheet(
    items: list[tuple[str, TileReport]],
    out_path: Path,
    title: str,
    ncols: int = 3,
    tile_px: int = 512,
) -> None:
    """Enregistre une planche de contrôle visuel compacte en grille."""
    if not items:
        return
    nrows = int(np.ceil(len(items) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(ncols * 4.2, nrows * 4.4), squeeze=False
    )
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)

    for idx, ax in enumerate(axes.flat):
        if idx >= len(items):
            ax.axis("off")
            continue
        tag, tile = items[idx]
        img = render_tile_overlay(tile, out_size=tile_px)
        ax.imshow(img)
        prefix = f"[{tag}] " if tag else ""
        ax.set_title(
            f"{prefix}{tile.split}/{tile.stem}\n"
            f"poly={len(tile.polygons)} | couv={tile.coverage_ratio * 100:.1f}% | "
            f"bord={tile.border_poly_count}",
            fontsize=8.5,
        )
        ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_quality_note(
    summaries: list[SplitSummary],
    edge_cases: list[tuple[str, TileReport]],
    note_path: Path,
    dataset_dir: Path,
    border_eps: float,
) -> None:
    """Génère ``docs/journal/label_quality_note.md`` avec bilan chiffré et grille d'observation."""
    all_tiles = [t for s in summaries for t in s.tiles]
    total_images = sum(s.n_images for s in summaries)
    total_labels = sum(s.n_labels for s in summaries)
    total_missing = sum(len(s.missing_labels) for s in summaries)
    total_orphan = sum(len(s.orphan_labels) for s in summaries)
    total_empty = sum(s.n_empty_labels for s in summaries)
    total_polys = sum(s.n_polygons for s in summaries)
    total_invalid = sum(s.n_invalid_polygons for s in summaries)
    total_malformed = sum(s.n_malformed_lines for s in summaries)
    total_zero_area = sum(s.n_zero_area_polygons for s in summaries)
    total_oob = sum(s.n_oob_coords for s in summaries)
    total_border = sum(s.n_border_polygons for s in summaries)
    all_sizes = sorted({sz for s in summaries for sz in s.image_sizes})
    all_unexpected = sorted({c for s in summaries for c in s.unexpected_classes})

    def _stats_row(name: str, tiles: list[TileReport], n_img: int, n_lbl: int,
                   n_miss: int, n_orph: int, n_emp: int, n_poly: int,
                   n_inv: int, n_oob: int, n_bord: int) -> str:
        counts = [len(t.polygons) for t in tiles]
        covs = [t.coverage_ratio * 100.0 for t in tiles]
        mean_p = float(np.mean(counts)) if counts else 0.0
        med_p = float(np.median(counts)) if counts else 0.0
        min_p = min(counts) if counts else 0
        max_p = max(counts) if counts else 0
        mean_c = float(np.mean(covs)) if covs else 0.0
        bord_pct = (100.0 * n_bord / n_poly) if n_poly > 0 else 0.0
        return (
            f"| {name} | {n_img} | {n_lbl} | {n_miss} | {n_orph} | {n_emp} | "
            f"{n_poly} | {n_inv} | {n_oob} | {mean_p:.1f} ({med_p:.0f}; {min_p}–{max_p}) | "
            f"{mean_c:.1f} % | {n_bord} ({bord_pct:.1f} %) |"
        )

    lines: list[str] = [
        "# Note de contrôle visuel et qualité des labels (ROOF-06)",
        "",
        f"- **Date de génération** : {date.today().isoformat()}",
        f"- **Source auditée** : `{dataset_dir.as_posix()}` (format YOLO-seg, classe `0: roof`)",
        f"- **Tailles d'images détectées** : {', '.join(f'{w}×{h}' for w, h in all_sizes) or 'aucune'}",
        f"- **Tolérance bord de tuile** : `{border_eps}` (≈ {border_eps * 1024:.1f} px sur 1024 px)",
        "- **Référence officielle** : `CDC_Sujet2_Toits_images_satellitaires.pdf` (§6 *Points de challenge* : annotations imparfaites, toits mitoyens, toits en bord de tuile).",
        "",
        "## 1. Vérification automatique d'intégrité",
        "",
        "| Split | Images | Labels | Sans label | Orphelins | Labels vides | Polygones | Invalides (<3 pts) | Coords hors [0,1] | Poly/tuile moy (méd ; min–max) | Couv. moy. | Polygones au bord |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]

    for s in summaries:
        lines.append(
            _stats_row(
                s.split,
                s.tiles,
                s.n_images,
                s.n_labels,
                len(s.missing_labels),
                len(s.orphan_labels),
                s.n_empty_labels,
                s.n_polygons,
                s.n_invalid_polygons,
                s.n_oob_coords,
                s.n_border_polygons,
            )
        )

    lines.append(
        _stats_row(
            "**Total**",
            all_tiles,
            total_images,
            total_labels,
            total_missing,
            total_orphan,
            total_empty,
            total_polys,
            total_invalid,
            total_oob,
            total_border,
        )
    )

    lines.extend(
        [
            "",
            f"- Lignes mal formées : **{total_malformed}**",
            f"- Polygones d'aire nulle (`<= 1e-10`) : **{total_zero_area}**",
            f"- Classes inattendues (`!= 0`) : **{all_unexpected if all_unexpected else 'aucune'}**",
            "",
            "## 2. Planches de contrôle visuel générées",
            "",
            "- `results/figures/check_labels_train.png` (échantillon stratifié de 9 tuiles `train`)",
            "- `results/figures/check_labels_val.png` (échantillon stratifié de 9 tuiles `val`)",
            "- `results/figures/check_labels_test.png` (échantillon stratifié de 9 tuiles `test`)",
            "- `results/figures/check_labels_edge_cases.png` (9 cas atypiques : 3 denses/mitoyens, 3 bords coupés, 3 peu/pas annotés)",
            "",
            "### Cas atypiques sélectionnés (`check_labels_edge_cases.png`)",
            "",
            "| Catégorie | Split | Tuile | Nb polygones | Couverture | Plus grand polygone | Polygones au bord |",
            "|---|---|---|---:|---:|---:|---:|",
        ]
    )

    for tag, tile in edge_cases:
        lines.append(
            f"| {tag} | {tile.split} | `{tile.stem}` | {len(tile.polygons)} | "
            f"{tile.coverage_ratio * 100:.1f} % | "
            f"{tile.max_poly_area_ratio * 100:.1f} % | {tile.border_poly_count} |"
        )

    # Liste des tuiles vides ou très peu annotées (<= 2 polygones)
    very_sparse = sorted(
        [t for t in all_tiles if len(t.polygons) <= 2],
        key=lambda t: (len(t.polygons), t.coverage_ratio, t.split, t.stem),
    )
    large_blocks = sorted(
        [t for t in all_tiles if t.max_poly_area_ratio >= 0.20],
        key=lambda t: t.max_poly_area_ratio,
        reverse=True,
    )

    lines.extend(
        [
            "",
            "### Indicateurs automatiques de vigilance",
            "",
            (
                f"- **Tuiles avec 0 à 2 polygones** : **{len(very_sparse)}** / {total_images} "
                f"(dont **{total_empty}** avec 0 annotation) — à inspecter pour repérer d'éventuels toits oubliés."
            ),
            (
                f"- **Tuiles contenant un polygone couvrant ≥ 20 % de la tuile** : **{len(large_blocks)}** / {total_images} "
                "— indicateur typique de grands blocs de toits mitoyens fusionnés en une seule instance."
            ),
            (
                f"- **Polygones touchant au moins un bord de tuile** : **{total_border}** / {total_polys} "
                f"({(100.0 * total_border / total_polys) if total_polys else 0.0:.1f} %) — confirme l'enjeu des toits coupés en bordure (CDC §6)."
            ),
            "",
            "## 3. Constats visuels (à compléter après inspection des planches)",
            "",
            "### 3.1 Décalages dus aux prises de vue obliques",
            "- **Constat** : _[À compléter après inspection de `check_labels_{train,val,test}.png` : observer si les polygones sont décalés vers la base/façade des bâtiments hauts par rapport au faîtage des toits.]_",
            "- **Tuiles exemples** : _[ex. `train/...`, `val/...`]_",
            "- **Impact attendu** : _[peut pénaliser `mAP@0.5:0.95` et l'IoU pixel sur les grands bâtiments.]_",
            "",
            "### 3.2 Toits oubliés (annotations manquantes)",
            "- **Constat** : _[À compléter après inspection de `check_labels_edge_cases.png` (ligne « Peu / 0 label ») et des planches par split : repérer petites annexes, vérandas, toits sombres ou masqués par la végétation/ombres.]_",
            "- **Tuiles exemples** : _[ex. `...`]_",
            "- **Impact attendu** : _[faux positifs apparents du modèle lors de l'évaluation -> baisse artificielle de la précision.]_",
            "",
            "### 3.3 Toits mitoyens fusionnés",
            "- **Constat** : _[À compléter après inspection de `check_labels_edge_cases.png` (ligne « Dense / mitoyen ») : les polygones d'une même couleur englobent-ils plusieurs maisons/immeubles mitoyens ?]_",
            "- **Tuiles exemples** : _[ex. `...`]_",
            "- **Impact attendu** : _[conformément au CDC §6, le signaler dans le rapport et compléter le mAP instance par les métriques pixel (`IoU` et `Dice`) insensibles au découpage mitoyen.]_",
            "",
            "### 3.4 Toits coupés en bord de tuile",
            "- **Constat** : _[À compléter après inspection de `check_labels_edge_cases.png` (ligne « Bords coupés ») : présence de fragments triangulaires/étroits en bordure de tuile.]_",
            "- **Tuiles exemples** : _[ex. `...`]_",
            "- **Impact attendu** : _[justifie le tuilage avec chevauchement + fusion des détections en bordure lors de la reconstitution (CDC §4 et §6).]_",
            "",
        ]
    )

    note_path.parent.mkdir(parents=True, exist_ok=True)
    note_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Contrôle d'intégrité et contrôle visuel des labels YOLO-seg."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("../dataset"),
        help="Dossier racine du dataset contenant images/{train,val,test} et labels/{train,val,test}.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures"),
        help="Dossier de sortie des planches de contrôle PNG.",
    )
    parser.add_argument(
        "--note-path",
        type=Path,
        default=Path("docs/journal/label_quality_note.md"),
        help="Chemin du rapport Markdown de qualité des labels.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=3,
        help="Taille de grille carrée pour chaque planche de split (3 -> 3x3 = 9 tuiles).",
    )
    parser.add_argument(
        "--border-eps",
        type=float,
        default=0.005,
        help="Marge normalisée pour détecter un polygone touchant le bord d'une tuile.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Graine pour l'échantillonnage reproductible des planches.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir.resolve()
    summaries: list[SplitSummary] = []

    print(f"Audit du dataset : {dataset_dir}")
    for split in SPLITS:
        summary = inspect_split(dataset_dir, split, border_eps=args.border_eps)
        summaries.append(summary)
        bord_pct = (
            100.0 * summary.n_border_polygons / summary.n_polygons
            if summary.n_polygons
            else 0.0
        )
        print(
            f"  [{split:5s}] images={summary.n_images} | labels={summary.n_labels} | "
            f"manquants={len(summary.missing_labels)} | orphelins={len(summary.orphan_labels)} | "
            f"vides={summary.n_empty_labels} | poly={summary.n_polygons} | "
            f"invalides={summary.n_invalid_polygons} | oob={summary.n_oob_coords} | "
            f"bord={summary.n_border_polygons} ({bord_pct:.1f}%)"
        )

        chosen = select_representative_tiles(
            summary.tiles, count=args.grid_size * args.grid_size, seed=args.seed
        )
        out_png = args.figures_dir / f"check_labels_{split}.png"
        save_contact_sheet(
            [("", t) for t in chosen],
            out_png,
            title=f"Contrôle visuel des labels — split {split} ({len(chosen)} tuiles)",
            ncols=args.grid_size,
        )
        print(f"    -> Planche générée : {out_png}")

    all_tiles = [t for s in summaries for t in s.tiles]
    edge_cases = select_edge_cases(all_tiles, per_category=args.grid_size)
    edge_png = args.figures_dir / "check_labels_edge_cases.png"
    save_contact_sheet(
        edge_cases,
        edge_png,
        title="Contrôle visuel — cas atypiques (denses/mitoyens, bords coupés, peu/0 label)",
        ncols=args.grid_size,
    )
    print(f"  -> Planche cas atypiques : {edge_png}")

    write_quality_note(
        summaries=summaries,
        edge_cases=edge_cases,
        note_path=args.note_path,
        dataset_dir=args.dataset_dir,
        border_eps=args.border_eps,
    )
    print(f"  -> Note qualité labels : {args.note_path}")


if __name__ == "__main__":
    main()

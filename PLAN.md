# Roof detection on aerial images: a preprocessing-centred plan

The goal is to measure, **with the model fixed**, how much preprocessing improves roof detection and segmentation, and above all how much it helps when the imagery changes (another city, sensor, date or resolution). The outputs are:

- a configurable preprocessing pipeline;
- an ablation study;
- a domain-shift analysis;
- a resolution study;
- a georeferenced roof map with a quantified area error.

---

## Table of contents

1. [Repository structure](#1-repository-structure)
2. [State of the art](#2-state-of-the-art)
3. [Data audit](#3-data-audit)
4. [Data acquisition](#4-data-acquisition)
5. [Data preparation](#5-data-preparation)
6. [Preprocessing pipeline](#6-preprocessing-pipeline)
7. [Training protocol and reference run](#7-training-protocol-and-reference-run)
8. [Ablation study](#8-ablation-study)
9. [Domain robustness](#9-domain-robustness)
10. [Resolution study](#10-resolution-study)
11. [Evaluation, metrics and statistics](#11-evaluation-metrics-and-statistics)
12. [Reconstruction, area and map](#12-reconstruction-area-and-map)
13. [Demonstration app](#13-demonstration-app)
14. [Model comparison](#14-model-comparison)
15. [Extension: solar potential](#15-extension-solar-potential)
16. [Failure analysis](#16-failure-analysis)
17. [Engineering workflow](#17-engineering-workflow)
18. [Timeline](#18-timeline)
19. [Deliverables](#19-deliverables)
20. [Risks](#20-risks)
21. [References](#21-references)

---

## 1. Repository structure

```
RoofTop-Detection-from-satellite-images/
├── README.md
├── PLAN.md
├── requirements.txt          pinned versions
├── CONTRIBUTIONS.md
├── .gitignore                no images, no weights
├── configs/
│   ├── base.yaml             every key with its default value; every config inherits from it
│   ├── preprocessing/        one file per operation
│   ├── ablation/             A00_reference.yaml, A01_*.yaml …
│   ├── domain/               source → target experiments
│   ├── resolution/           GSD sweep
│   └── models/               model comparison
├── data/                     empty in git, filled by scripts/download.py
│   ├── raw/toulouse_xyz20/   source dataset (images/, labels/, dataset.yaml)
│   ├── external/             IGN BD ORTHO, BD TOPO, INRIA
│   ├── interim/              mosaic, global masks, instances, COCO json, GeoPackage
│   ├── processed/<hash>/     preprocessed copy for one config
│   └── splits/splits_v1.csv  tile → split (tracked in git)
├── scripts/                  download, inspect, mosaic, splits, conversion, train, evaluate, run_*
├── src/
│   ├── data/                 xyz.py, io.py, splits.py
│   ├── preprocessing/        pipeline.py, tiling.py, color.py, contrast.py, resolution.py, augment.py
│   ├── models/               yolo.py, maskrcnn.py, detr.py, sam3.py
│   ├── evaluation/           detection.py, pixel.py, area.py, stats.py
│   ├── geo/                  merge.py, vectorize.py, mapping.py
│   └── utils/                config.py, seed.py, logging.py
├── notebooks/                thin: they call src/, they never hold logic that feeds a table
├── results/
│   ├── experiences.csv       append-only experiment log
│   ├── tables/  figures/  maps/
│   └── runs/  predictions/   gitignored
├── app/app.py                Gradio demo
├── tests/
└── docs/                     report, slides, journal, figures
```

**Design rules**

* One function per preprocessing operation.
* Every experiment is a YAML file plus a seed.
* Every number in a table can be rebuilt from `results/experiences.csv` by one script.

---

## 2. State of the art

### 2.1 Benchmarks and datasets

| Dataset | Content | Why it matters here |
|---|---|---|
| **Inria Aerial Image Labeling** (Maggiori et al., 2017) | 0.3 m RGB, 10 cities, building / non-building masks. The test cities are not in the training set. | It was built to test **generalisation across cities**. The official metric is IoU. Austin, Chicago, Kitsap, Tyrol‑w and Vienna have public masks. |
| **SpaceNet 1–7** (Van Etten et al., 2018) | Satellite imagery (0.3–0.5 m) and building polygons. Instances are scored by polygon IoU ≥ 0.5. | The winning solutions show recurring failures on **small and touching buildings**. |
| **WHU Building** (Ji et al., 2019) | Aerial imagery of Christchurch at 0.075 m (also given at 0.3 m), plus a satellite subset from several cities. | Shows aerial vs satellite shift on the same task. |
| **CrowdAI Mapping Challenge** (Mohanty et al., 2020) | 300 × 300 satellite tiles with COCO instance polygons. | The standard benchmark for **polygonal** building extraction (Frame Field, PolyWorld, HiSup). |
| **IGN FLAIR #1/#2** (Garioud et al., 2023) | French aerial imagery at 0.2 m, 19 classes, with the test set taken from **other départements and dates**. | The closest public setting to ours, built explicitly for domain shift in France. |
| **LoveDA** (Wang et al., 2021) | Urban and rural domains. | A reference for urban → rural adaptation. |
| **Open building footprints** (Microsoft Global ML Building Footprints, Google Open Buildings) | Vector footprints at country scale. | Free weak labels for target cities when no masks exist. |

### 2.2 Model families

* **Semantic segmentation + post-processing.** Examples: U‑Net (Ronneberger et al., 2015), the SpaceNet winners' U‑Net ensembles, TernausNetV2 (Iglovikov et al., 2018).
  * The network predicts a building mask, often with a second **border** channel.
  * A watershed then separates buildings that touch.
  * This approach is still very strong on pixel IoU.
* **Instance segmentation.** Mask R‑CNN (He et al., 2017) gives one mask per object, which suits per-building areas but is heavier. **YOLOv8/YOLO11‑seg** (Ultralytics) is a one-stage alternative: fast, easy to train, and good for an ablation with many re-trainings.
* **Transformer detectors.**
  * **DETR** (Carion et al., 2020) needs no NMS but converges slowly and is weak on small objects.
  * **Deformable DETR** and **RT‑DETR** (Zhao et al., 2024) fix convergence and speed.
  * **Mask2Former** (Cheng et al., 2022) unifies semantic and instance segmentation.
* **Polygonal extraction.** Examples: Frame Field Learning (Girard et al., 2021), PolyWorld (Zorzi et al., 2022), HiSup (Xu et al., 2023). These methods predict building outlines directly as clean polygons, which is useful for regular roofs and cadastral-style maps.
* **Foundation models.** SAM (Kirillov et al., 2023) segments from point or box prompts. **SAM 3** (Meta, 2025) adds **text / concept prompts** ("roof"), so zero-shot segmentation becomes possible. Remote-sensing evaluations (samgeo, SegEarth‑OV‑3) show good results on isolated buildings but **merged masks on dense, attached blocks**. Prompting SAM with boxes from a trained detector is a common hybrid that combines detector recall with SAM's sharp contours.

### 2.3 Domain shift in aerial imagery and how it is handled

Survey: Tuia, Persello and Bruzzone, 2016. In order of increasing cost, the approaches are:

| Level | Method | Principle | Cost |
|---|---|---|---|
| Image statistics | Per-channel standardisation, **gray-world** white balance | Align first and second moments per channel | negligible |
| Image statistics | **Histogram matching** | Map each channel's CDF onto a reference CDF | negligible |
| Image statistics | **Reinhard colour transfer** (2001) | Match mean and std in the decorrelated Lab space | negligible |
| Image statistics | **Fourier Domain Adaptation (FDA)** (Yang & Soatto, 2020) | Swap the **low-frequency amplitude** spectrum with a target image; this transfers "style" and keeps edges and content | low |
| Augmentation | **Randomized Histogram Matching** (Yaras et al., 2021) | During training, match images to random **unlabelled** target images; competitive with GAN-based adaptation on Inria and DeepGlobe | low |
| Augmentation | Photometric jitter, D4 symmetries (Albumentations, Buslaev et al., 2020) | Make the model invariant instead of normalising the input | low |
| Model-side | **AdaBN** (Li et al., 2016) | Recompute BatchNorm statistics on target images at test time | very low, no retraining |
| Model-side | Test-time augmentation (D4) | Average predictions over flips and rotations | inference × 8 |
| Generative | CycleGAN-based adaptation (Benjdira et al., 2019), **ColorMapGAN** (Tasar et al., 2020) | Learn an image-to-image mapping from target to source | high |
| Feature-level | Adversarial adaptation, self-training | Align features or pseudo-label the target | high |

The cheap statistical methods are rarely compared head-to-head at a fixed model and budget, especially at very high resolution. This plan fills that gap.

### 2.4 Contrast and illumination

* **Histogram equalisation, AHE and CLAHE** (Pizer et al., 1987; Zuiderveld, 1994). CLAHE limits local contrast amplification and is usually applied to luminance only.
* **Retinex / Multi-Scale Retinex** (Jobson et al., 1997). It separates illumination from reflectance and helps with **cast shadows**, but can over-expose bright surfaces.
* **Gamma correction.** Fixed values, or auto-gamma that targets mid-grey luminance.
* **Denoising and deblocking** (bilateral filter, non-local means). This matters before CLAHE on JPEG imagery, because CLAHE amplifies 8 × 8 block artefacts.

### 2.5 Large images, tiling and merging

* **SAHI** (Akyon et al., 2022) slices the image, predicts each slice, then merges with NMS or **GREEDY‑NMM**. Using **IOS** (intersection over the smaller object) correctly merges a half object with the full object.
* **Weighted Boxes Fusion** (Solovyev et al., 2021) averages overlapping boxes weighted by confidence instead of discarding them.
* For masks, merge by **polygon union** in global coordinates, with an "ownership" rule per tile.

### 2.6 Resolution

* Shermeyer & Van Etten (2019) measured detection performance against GSD on satellite imagery: performance drops sharply for small objects as GSD grows, and super-resolution only partly recovers it.
* The robust conclusion is to **report results by object size**, because averages hide the collapse on small buildings.

### 2.7 Evaluation practice

* **Spatial leakage.** Validating on tiles next to training tiles inflates CNN accuracy (Kattenborn et al., 2022). Block or spatial cross-validation is the standard fix (Roberts et al., 2017). Block size matters more than block shape.
* **Run-to-run variance.** It is often as large as the improvements being claimed (Bouthillier et al., 2021). Use several seeds and confidence intervals.
* **Boundary IoU** (Cheng et al., 2021) captures contour quality better than mask IoU for large objects.
* **Area agreement** is analysed with **Bland–Altman** plots, which separate systematic **bias** from **dispersion**.

### 2.8 Rooftop applications

DeepRoof (Lee et al., 2019), Google Project Sunroof, and instance-segmentation solar studies all estimate rooftop solar potential as usable roof area × irradiation. They all note that **boxes overestimate roof area and masks do not**.

### 2.9 Positioning of this project

* **Level:** instance segmentation (contours and areas). Boxes are derived from the masks.
* **Fixed model:** YOLO11‑seg for the ablation, chosen because it is cheap to retrain many times.
* **Variable:** the preprocessing alone, from cheap statistical harmonisation (§2.3) to contrast and illumination fixes (§2.4), resolution (§2.6) and tiling (§2.5).
* **Evaluation:** in-domain **and** out-of-domain, with a spatial split, 3 seeds and bootstrap CIs.
* **Reference points:** a model-side baseline (AdaBN) and an augmentation baseline (RHM), so that the preprocessing gains can be placed against them.

---

## 3. Data audit

| Fact | Value | Consequence |
|---|---|---|
| Content | 364 RGB JPEG tiles, 1024 × 1024, one class (`roof`), YOLO‑seg polygon labels | Ready for Ultralytics; COCO and instances must be derived. |
| Provided split | train 291 / val 36 / test 37 | Must be replaced (see below). |
| File names | `x_y.jpg`, x ∈ [528479, 528494], y ∈ [382868, 382892] | **XYZ (Web Mercator) tile indices at zoom 20**, so every tile can be georeferenced exactly. |
| Location | NW corner 43.6072 N, 1.4389 E; SE corner 43.6010 N, 1.4444 E | **Central Toulouse**: a 16 × 25 grid of about 443 × 692 m ≈ **0.3 km²**, with 36 tiles missing. |
| Contiguity | Mean edge difference: 9.8 between neighbouring tiles, 55.0 between random pairs | The tiles form one **mosaic**. |
| Ground size | z20 at 43.6° gives 0.108 m/px for 256 px, so 27.7 m per tile | At 1024 px, the nominal GSD is **≈ 2.7 cm/px**. |
| Effective resolution | PSNR after downsampling and upsampling back: 44 dB at ×2, 37 dB at ×4, 28 dB at ×8 | The images were **upsampled**; real detail is ≈ 5–11 cm. A ×2 downsample is almost free and saves compute. |
| Split leakage | Val and test tiles are scattered among, and often next to, train tiles | The random split is optimistic. Re-split by zone (§5.3) and measure the inflation (§8.5). |
| Labels | 635 polygons, 1.74 per tile (max 5), 3–63 vertices, 56 % mean roof coverage (1–99 %) | Polygons are **roof blocks clipped at tile borders**, and attached buildings are merged. Instances must be rebuilt globally (§5.2). |
| Appearance | Dense red clay roofs, courtyards, narrow shadowed streets | Strong domain shift is expected towards zinc, slate or gravel roofs. |
| Provenance | Unknown | Verify the licence. The fallback is the same XYZ tiles from **IGN BD ORTHO** (open licence), see §4.2. |

**Two pitfalls**

1. **Areas in Web Mercator are wrong by ≈ 1.9×** at this latitude, because the scale factor is 1/cos φ and areas scale by cos² φ ≈ 0.524. Always reproject to **EPSG:2154 (Lambert‑93)** before computing areas.
2. **A random split with contiguous tiles means one roof block can appear in both train and test.** The test score then measures memorisation as well as generalisation.

---

## 4. Data acquisition

`scripts/download.py` must be:
* **idempotent:** it skips existing files;
* **verifiable:** it writes `MANIFEST.csv` with a sha256 per file;
* **polite to the server:** rate limit, retries, and a generic user agent.

Images never go into git.

### 4.1 Source dataset

* Check the counts (364 images, 364 labels) and that every image has a label.
* `scripts/inspect_dataset.py` produces `audit_split_map.png`, `audit_coverage_hist.png` and `audit_polys_per_tile.png`.

### 4.2 IGN BD ORTHO via the Géoplateforme WMTS (open licence)

The WMTS `PM` tile matrix set is Web Mercator, so **its tile indices are the same as ours**. That gives a "different sensor/provider, same place, same labels" target.

```python
# src/data/xyz.py
import mercantile, requests, time
WMTS = ("https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0"
        "&LAYER={layer}&STYLE=normal&TILEMATRIXSET=PM&TILEMATRIX={z}"
        "&TILEROW={y}&TILECOL={x}&FORMAT=image/jpeg")

def fetch_tile(x, y, z=20, layer="ORTHOIMAGERY.ORTHOPHOTOS", session=None):
    r = (session or requests).get(WMTS.format(layer=layer, z=z, x=x, y=y), timeout=30,
                                  headers={"User-Agent": "research-script"})
    r.raise_for_status(); time.sleep(0.1)
    return r.content
```

* **Same footprint as a source tile:** the 4 children at z21 (512 px), or the z20 tile, upsampled to 1024 with the same interpolation. Check the maximum zoom and the layer names in `GetCapabilities`.
* **Registration check:** `skimage.registration.phase_cross_correlation` per tile. Report the median shift, and correct it or record it as label noise if it is above about 1 m.
* **Temporal shift:** historical IGN layers give a date/season shift with the same labels.

### 4.3 Other cities, labelled from BD TOPO

1. Choose two target cities with **graded** shift:
   * **close:** a southern city with clay roofs (Montpellier, Albi);
   * **far:** Paris (zinc, Haussmann blocks) or Lille (slate, brick).
2. Download a fixed number of z20 tiles per city (for example 6 × 6).
3. Get the **BD TOPO `batiment`** polygons through the Géoplateforme WFS, and rasterize them per tile with the tile transform (§5.1).
4. Footprints are not roofs: overhangs and the lean of tall buildings add noise. Mitigate with a ≈ 0.3 m buffer, a visual check, and **pixel IoU** reported next to mAP.

### 4.4 INRIA Aerial (strong shift, 0.3 m)

* Use the train cities with masks: Austin, Chicago, Kitsap, Tyrol‑w, Vienna. Three 5000² tiles per city are enough.
* The GSD is about 11× coarser than the source, so **resampling to a common GSD is mandatory** before any cross-dataset comparison. Resolution harmonisation is itself a preprocessing step (§6.8).
* The dataset also allows a fully labelled cross-city experiment: train on Austin + Chicago, test on Vienna (§9.3).

---

## 5. Data preparation

### 5.1 Georeferencing XYZ tiles

```python
import mercantile
from rasterio.transform import from_bounds
def tile_transform(x, y, z=20, px=1024):
    b = mercantile.xy_bounds(x, y, z)                 # EPSG:3857 metres
    return from_bounds(b.left, b.bottom, b.right, b.top, px, px)
```

### 5.2 Global mosaic and global label layer (`scripts/build_mosaic.py`)

1. The global pixel offset of tile (x, y) is ((x − x₀)·1024, (y − y₀)·1024).
2. Shift every polygon into global coordinates and merge them with `unary_union([p.buffer(0.5) for p in polys]).buffer(-0.5)`. The ±0.5 px buffer closes the seams between tiles.
3. Missing tiles become an **ignore mask**.
4. The output is `data/interim/roofs_global.gpkg`. Report how many fragments were merged.

### 5.3 Spatial split by blocks with a buffer (`scripts/make_splits.py`)

* Divide the grid into **blocks of 4 × 5 tiles** (≈ 110 × 138 m), which gives 20 blocks. Assign them to train / val / test = 14 / 3 / 3, with a seeded shuffle stratified on roof coverage.
* **Buffer:** a train tile that 8-touches a val or test tile is excluded from training. A roof block crossing a split boundary goes to the split holding most of its area; the other part is ignored.
* Also produce 5 spatial folds (column bands), for variance estimates.
* Commit `data/splits/splits_v1.csv` (`tile_id, x, y, block, split, fold, subset`).

```python
def block_id(x, y, x0, y0, bx=4, by=5): return ((x - x0) // bx, (y - y0) // by)
def buffer_tiles(tiles, split):
    held = {t for t, s in split.items() if s in ("val", "test")}
    return {t for t in tiles if split[t] == "train"
            and any((t[0]+dx, t[1]+dy) in held for dx in (-1, 0, 1) for dy in (-1, 0, 1))}
```

### 5.4 Masks → instances → YOLO‑seg and COCO (`scripts/convert_annotations.py`)

1. Rasterize the global layer into a semantic mask per tile.
2. **Instances** come from `cv2.connectedComponentsWithStats(mask, connectivity=8)`. Drop slivers below a minimum area defined in **m²**, so the threshold stays consistent across GSDs.
3. **YOLO‑seg:** `cv2.findContours(RETR_CCOMP)`, then `approxPolyDP(≈1 px)`, then normalised coordinates. YOLO polygons cannot contain holes (courtyards). Measure the loss as the IoU between the original mask and the rasterized polygon; it should stay above 0.98.
4. **COCO:** RLE via `pycocotools.mask.encode`, which keeps the holes. Every model is evaluated against the same COCO ground truth.
5. **Splitting attached buildings (optional):** a watershed on the distance transform, seeded with **BD TOPO footprint centroids**. This gives a per-building instance set for the per-building area error.
6. **Re-tiling** (for example 512 with overlap): clip polygons with `shapely.box`. A clipped fragment that keeps less than 15 % of its roof and touches the border is marked `iscrowd` (ignored).

### 5.5 Visual control and statistics (`scripts/check_labels.py`)

* Contact sheets per split and per format (original / YOLO / COCO), to catch flipped or shifted labels.
* `label_issues.csv` with `missing_roof | offset | merged | wrong_class`.
* **Size bins fixed before any result:** < 50, 50–200, 200–1000 and > 1000 m². They are reused everywhere.

---

## 6. Preprocessing pipeline

### 6.1 Design (`src/preprocessing/pipeline.py`)

* **One function per operation:** `op(img_uint8_rgb, **params, state=None) -> img_uint8_rgb`. Photometric operations never touch the labels; geometric operations transform them.
* **Fixed order:** `denoise → resize → colour harmonisation (normalize | gray_world | reinhard | hist_match | fda) → CLAHE → gamma / retinex / shadow → tiling`. Colour is harmonised globally first, then local contrast is fixed.
* **Fit / transform:** every statistic (means, stds, reference CDF, Lab stats, FDA amplitude bank) is fitted **on the training split only**, saved in `stats.json`, and applied unchanged to val, test and targets.
* **Preprocessing vs augmentation:**
  * Preprocessing runs at train **and** inference, in the `preprocessing:` block.
  * Augmentation runs at train **only**, in the `augmentation:` block.
* **Materialisation:** `scripts/preprocess_dataset.py` writes the preprocessed copy to `data/processed/<config_hash>/` with its own `dataset.yaml`. The hash is computed from the canonical JSON of the `preprocessing:` block.
* **Output stays uint8 RGB.** "Normalisation" therefore means *mapping each image onto the training distribution*; no float z-scores are written to disk.

```python
ORDER = ["denoise", "resize", "normalize", "gray_world", "reinhard", "hist_match", "fda",
         "clahe", "gamma", "retinex", "shadow"]
def build(cfg, stats):
    ops = [(n, OPS[n], cfg[n]) for n in ORDER if cfg.get(n, {}).get("enabled")]
    def run(img):
        for name, fn, p in ops:
            img = fn(img, **{k: v for k, v in p.items() if k != "enabled"}, state=stats.get(name))
        return img
    return run
```

### 6.2 Tiling with overlap and reconstruction (`tiling.py`)

* Tile sizes of 512 and 640, with an overlap of **64 / 96 / 128 px**. The merge strategies are compared in §12.2.
* Sliding window with `stride = size − overlap`. The last window is aligned to the border, so there is no padding.
* Every prediction keeps its window offset and is moved to global coordinates before merging.
* **Data-specific risk:** at 2.7 cm/px, roof blocks are larger than a 512 tile, so tiling fragments almost every roof. Test tiling at native GSD **and** after downsampling (§10).
* The training tile size and the inference tile size must be the same.

### 6.3 Colour normalisation (`color.normalize`, `color.gray_world`)

* **Per-image:** z-score each channel, then rescale to the training mean and std. **Global:** a fixed linear map fitted on train.
* **Gray-world white balance:** scale each channel so that the channel means become equal. This is the simplest correction for illuminant colour casts.
* Risk: red clay is a strong roof cue here. Per-image normalisation can flatten it on tiles that are almost all roof.

```python
def normalize(img, mode="per_image", state=None):
    x = img.astype(np.float32)
    mu_ref, sd_ref = np.array(state["mean"]), np.array(state["std"])
    mu, sd = (x.reshape(-1, 3).mean(0), x.reshape(-1, 3).std(0) + 1e-6) if mode == "per_image" else (mu_ref, sd_ref)
    return np.clip((x - mu) / sd * sd_ref + mu_ref, 0, 255).astype(np.uint8)
```

### 6.4 Reinhard colour transfer in Lab (`color.reinhard`)

* Reference statistics: the **mean Lab stats of the training set**, which is stable, compared with a single reference tile.
* Risk: artificial colours when land-cover proportions differ a lot (for example a vegetation-heavy target).

```python
def reinhard(img, state=None):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    mu, sd = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    lab = (lab - mu) / sd * np.array(state["lab_std"]) + np.array(state["lab_mean"])
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
```

### 6.5 Histogram matching (`color.hist_match`)

* Baseline: `skimage.exposure.match_histograms(img, ref, channel_axis=-1)`.
* **Recommended:** match to the **mean CDF of the whole training set**, stored as a 256-entry lookup table per channel. It is deterministic, cheap, and removes the dependence on one reference image.
* Ablation of the reference: mean train CDF vs the train tile closest to that CDF vs a random train tile. The spread among the three measures the sensitivity to the reference choice.

```python
def fit_ref_cdf(train_imgs):
    h = np.zeros((3, 256))
    for im in train_imgs:
        for c in range(3): h[c] += np.bincount(im[..., c].ravel(), minlength=256)
    return np.cumsum(h, 1) / h.sum(1, keepdims=True)

def hist_match(img, state=None):
    ref = np.asarray(state["cdf"]); out = np.empty_like(img)
    for c in range(3):
        src = np.cumsum(np.bincount(img[..., c].ravel(), minlength=256)) / img[..., c].size
        out[..., c] = np.interp(src, ref[c], np.arange(256)).astype(np.uint8)[img[..., c]]
    return out
```

### 6.6 Histogram equalisation and CLAHE (`contrast.clahe`)

* CLAHE on **L (Lab)** only, with `clipLimit ∈ {1, 2, 3, 4}` and an 8 × 8 grid. Global `equalizeHist` on L is the naive baseline.
* Risk: noise and **JPEG block amplification**, made worse by the upsampling. Pair CLAHE with `denoise` in one variant.

```python
def clahe(img, clip_limit=2.0, grid=8, state=None):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
```

### 6.7 Gamma, Retinex and shadow handling (`contrast.py`)

* **Gamma** ∈ {0.5, 0.75, 1.5, 2} as a lookup table. **Auto-gamma:** `γ = log(0.5) / log(mean_L / 255)`.
* **Multi-Scale Retinex:** `Σσ [log I − log(Gσ * I)] / 3` with σ ∈ {15, 80, 250}, then a 1–99 % percentile stretch. Compute the large-σ blurs on a ×4 downsample for speed.
* **Shadow lift:** soft mask `m = sigmoid((t − L) / s)`, then `L' = L + m·(gamma(L) − L)`. Only the dark regions are brightened.
* Risk: over-exposure of bright roofs. Track the fraction of saturated pixels.

### 6.8 Resolution harmonisation (`resolution.resample`)

* `INTER_AREA` for downsampling and `INTER_CUBIC` for upsampling. Masks are re-rasterized from the global vector layer; this is cleaner than nearest-neighbour resizing.
* **Resample the mosaic, then re-tile.** This keeps context identical and avoids border effects.
* Target GSDs: 0.05 / 0.10 / 0.20 / 0.30 / 0.50 / 1.00 m.

### 6.9 Augmentation, train only (`augment.py`)

```python
import albumentations as A
train_aug = A.Compose([
    A.RandomRotate90(p=1.0), A.HorizontalFlip(p=0.5),       # D4: the 8 symmetries of a nadir image
    A.RandomBrightnessContrast(0.2, 0.2, p=0.5),
    A.HueSaturationValue(5, 10, 10, p=0.3),
])
```

* **Randomized Histogram Matching:** with probability p, match the training image to a random **unlabelled target** image. It uses target pixels but no target labels, so report it separately as an unsupervised domain adaptation baseline.
* **Budget:** augment online and keep the number of optimisation steps fixed.

### 6.10 Before/after figures (`scripts/make_before_after.py`)

For each operation and main parameter value, the figure shows: original | processed | per-channel histograms. The same 4 hard tiles are used every time (shadowed courtyard, all-roof tile, vegetation, bright roof), plus one target tile from each domain. Output: `results/figures/before_after/<op>_<param>.png`.

Unit tests (`tests/test_preprocessing.py`):
* output is uint8 with the same shape;
* a constant image gives no NaN;
* hist_match onto its own CDF is the identity;
* photometric operations leave the labels byte-identical;
* global normalisation on train is the identity, with a mean error below 1 grey level.

### 6.11 Additional harmonisation methods

* **Fourier Domain Adaptation (`color.fda`).** Replace the low-frequency amplitude (band β ∈ {0.005, 0.01, 0.05}) of each image with the **mean amplitude of the training set**, and keep its phase. It transfers global style and keeps structure. It is cheap and comes from published adaptation work, but is rarely evaluated as plain preprocessing.

```python
def fda(img, beta=0.01, state=None):
    f = np.fft.fftshift(np.fft.fft2(img.astype(np.float32), axes=(0, 1)), axes=(0, 1))
    amp, pha = np.abs(f), np.angle(f)
    h, w = img.shape[:2]; b = int(min(h, w) * beta); cy, cx = h // 2, w // 2
    amp[cy-b:cy+b, cx-b:cx+b] = np.asarray(state["amp"])[cy-b:cy+b, cx-b:cx+b]   # train mean amplitude
    out = np.fft.ifft2(np.fft.ifftshift(amp * np.exp(1j * pha), axes=(0, 1)), axes=(0, 1)).real
    return np.clip(out, 0, 255).astype(np.uint8)
```

* **Denoising / deblocking (`contrast.denoise`):** `cv2.bilateralFilter` or `cv2.fastNlMeansDenoisingColored` before contrast enhancement.
* **Model-side reference points, not preprocessing:**
  * **AdaBN**, which recomputes the BatchNorm statistics on target images with no gradient;
  * **D4 test-time augmentation**.
  They answer the question "is input harmonisation better or worse than adapting the model's normalisation layers?"

---

## 7. Training protocol and reference run

### 7.1 Reference run (`configs/ablation/A00_reference.yaml`)

* **Model:** `yolo11s-seg.pt` (COCO-pretrained).
* **Budget:** 30 epochs, `imgsz=1024` (or 640 after a ×2 downsample), batch 8.
* **Determinism:** `seed=0`, `deterministic=True`.
* **Preprocessing:** none, apart from the model's own resize.
* Evaluate on the source test **and** every target.

### 7.2 Freeze Ultralytics' built-in augmentations

By default, Ultralytics turns on mosaic, HSV jitter, flips, scale and translate, plus a small Albumentations set when that package is installed. HSV jitter already does part of the colour harmonisation, so it would hide the effect being measured.

* Set all of them to 0 in the ablation (`ultra_aug` in `base.yaml`).
* Add one extra ablation row with the defaults **on**, for reference.
* Check the transforms actually printed in the training log.

### 7.3 Determinism and configuration

* `src/utils/seed.py` seeds `random`, `numpy` and `torch`, with `cudnn.deterministic=True` and `benchmark=False`.
* `src/utils/config.py` handles YAML `inherit:` and deep merges. The config hash is `sha1(json.dumps(cfg, sort_keys=True))[:8]`.
* GPU training is not bit-exact, which is why the final configurations use 3 seeds.

### 7.4 Experiment log (`results/experiences.csv`)

* One row per (run, evaluation split). The file is append-only.
* Columns: `run_id, date, member, git_commit, experiment, config_file, config_hash, model, weights, seed, epochs, imgsz, train_split, eval_split, preproc_ops, map50, map50_95, precision, recall, f1, conf_thr, iou_pixel, dice_pixel, area_rel_err, area_signed_err, time_per_km2_s, notes`.
* All tables are rebuilt from this file by `scripts/make_tables.py`.

---

## 8. Ablation study

### 8.1 Rules

* Same model, budget, split and seed. Change one factor at a time.
* Every run is evaluated **in-domain and out-of-domain**. An operation that is neutral at home can matter elsewhere.
* If GPU time is short, use a fixed training subset (the `subset` column in the split file). This is valid because the budget is identical across runs.

### 8.2 Stage 1: single operations

| ID | Operation | Values |
|---|---|---|
| A00 | reference | — |
| A01–A02 | normalize | per_image, global |
| A03 | gray_world | — |
| A04–A05 | reinhard | train mean, single reference tile |
| A06–A07 | hist_match | train mean CDF, closest tile |
| A08–A09 | FDA | β = 0.01, 0.05 |
| A10–A12 | CLAHE on L | clip 1, 2, 4 |
| A13 | denoise + CLAHE 2 | — |
| A14 | gamma | auto |
| A15 | retinex (MSR) | σ = 15 / 80 / 250 |
| A16 | shadow lift | — |
| A17 | resize | 0.10 m |
| A18 | tiling | 512, overlap 96, GREEDY‑NMM / IOS |
| A19 | augmentation | D4 + brightness / contrast |
| A20 | RHM augmentation | p = 0.5 |
| A21 | Ultralytics default aug | on |
| B01 | AdaBN at test time | model-side reference |
| B02 | D4 TTA | model-side reference |

### 8.3 Stage 2: combinations

* **Greedy forward selection on the out-of-domain column.** Start from the best single operation and add the next best one. Stop when the gain falls below the seed standard deviation.
* Always test these natural pairs: `hist_match + CLAHE`, `FDA + augmentation`, `best colour op + resize`, `best colour op + AdaBN`.

### 8.4 Stage 3: robustness

The 3 best configurations plus the reference, each with **seeds 0, 1, 2**. Report mean ± std. A gain counts only if it is larger than the seed std **and** its paired bootstrap CI excludes 0.

### 8.5 Leakage experiment

* Train the reference on the **random split** and on the **spatial split**.
* The difference between the two test scores quantifies the leakage on this data.

### 8.6 Compute estimate

* One run takes roughly 15–25 min on a T4. Measure it on A00 first.
* About 30 ablation runs plus domain, resolution and model runs comes to ≈ 20–25 GPU-hours.
* Training at 640 px after a ×2 downsample makes runs about 2.5× faster.

### 8.7 Table and figure

| Config | mAP50 src | mAP50‑95 src | mAP50 tgt | mAP50‑95 tgt | IoU tgt | Δ tgt | Gap recovered |
|---|---|---|---|---|---|---|---|

Also a **heatmap** of operations × metrics, coloured by Δ vs the reference, with significant cells outlined.

---

## 9. Domain robustness

### 9.1 Targets, from mild to strong shift

| Target | Shift | Labels |
|---|---|---|
| T1: same Toulouse tiles, IGN BD ORTHO | sensor / provider | identical labels (after the registration check) |
| T2: southern city, clay roofs | zone, similar style | BD TOPO |
| T3: Paris or Lille | zone, different materials | BD TOPO |
| T4: INRIA Vienna (+ Austin / Chicago) | country + sensor + GSD | official masks |

The working hypothesis is that **the larger the shift, the more harmonisation helps**. This gradient tests it directly.

### 9.2 Protocol

1. Train on the source with the reference, then with each candidate: normalize global, gray-world, Reinhard, hist_match, FDA, RHM, AdaBN, and the best combination.
2. Evaluate on source test and all targets **at the same GSD**.
3. Compute the gap recovered for mAP@0.5, mAP@0.5:0.95 and IoU, with bootstrap CIs:

   **gap recovered = (m_target,with − m_target,without) / (m_source − m_target,without)**

4. **Where to harmonise.** Compare (a) mapping target images onto source statistics at inference, which needs no retraining, with (b) training on harmonised source images.
5. **Domain distance.** Compute a simple distance between source and each target, for example the Wasserstein distance between Lab histograms or FID on ImageNet features. Plot the gap and the gap recovered against it.

### 9.3 Fully labelled cross-city experiment (INRIA)

* Train on Austin + Chicago and test on Vienna, with and without each harmonisation, at the same budget.
* Summarise the main result in one sentence of the form: *"Histogram matching recovers X % of the Austin → Vienna gap (mAP@0.5 from a to b), with no measurable effect in-domain."*

### 9.4 Outputs

* Table: (source, target) × preprocessing → metrics.
* Bar chart of the gap recovered.
* Gap vs domain distance plot.
* 4 qualitative examples per target, with and without harmonisation.

---

## 10. Resolution study

* Resample the source mosaic to **0.05 / 0.10 / 0.20 / 0.30 / 0.50 / 1.00 m**, re-tile at 640 px, then train and test at each GSD with the same budget.
* Report **recall and mask AP per size bin** (in ground m², fixed in §5.5).
* Key figure: GSD vs recall, one line per size bin.
* Record the number of training tiles at each GSD, and state whether the tile size is fixed in pixels or in ground area.
* Find the GSD with the best accuracy/cost trade-off. It feeds the time-per-km² metric and the demo.

---

## 11. Evaluation, metrics and statistics

### 11.1 Detection and segmentation

* **Mask and box mAP@0.5 and mAP@0.5:0.95** with `pycocotools.COCOeval`. Area ranges are derived from the m² bins. Cross-check once against `ultralytics val`.
* **Precision, recall and F1** at a fixed, stated threshold (0.25). Also report the F1-optimal threshold, chosen on val and applied to test.
* **Pixel IoU and Dice** on the stitched zone, with the ignore mask applied. These are robust to merged instances.
* **Boundary IoU** for contour quality.
* **Time per km²:** preprocessing + inference + merge, measured on the full test zone and divided by its Lambert‑93 area. Always state the hardware.

**Reading the metrics**
* A gain at 0.5 only means better detections. A gain at 0.5:0.95 means better contours.
* For a building inventory, recall matters most. For area and solar estimates, contour precision matters most.

### 11.2 Area error (`area.py`)

* **Zone level:** `(S_pred − S_true) / S_true`, keeping the sign.
* **Per building:** Hungarian matching on IoU ≥ 0.5, then the signed relative error per pair, the error distribution, and a **Bland–Altman** plot.
* **Bias vs dispersion:** the mean signed error is a bias that a calibration factor fitted on val can correct. The standard deviation is dispersion, which cannot be corrected.
* All areas are computed on polygons in **EPSG:2154**.

### 11.3 Variance and confidence intervals (`stats.py`)

* 3 seeds, reported as mean ± std.
* **Block bootstrap:** resample **test blocks**, not tiles, 1000 times to get 95 % CIs. Differences between configurations use the **paired** bootstrap.
* Decision rule: a gain smaller than the seed standard deviation is not a gain.

### 11.4 Tables (`scripts/make_tables.py`)

`ablation.csv`, `domain.csv`, `resolution_by_size.csv`, `models.csv`, `area.csv`, `leakage.csv`, `failures.csv`, plus Markdown/LaTeX exports.

---

## 12. Reconstruction, area and map

### 12.1 Pipeline (`scripts/predict_zone.py`)

`zone → preprocessing (fitted stats) → tiling → model → merge across tiles → vectorise → georeference → Lambert‑93 → area → map`

### 12.2 Merge strategies (`src/geo/merge.py`), compared

1. **Global NMS** on boxes in global coordinates (`torchvision.ops.batched_nms`).
2. **WBF:** `ensemble_boxes.weighted_boxes_fusion(boxes, scores, labels, iou_thr=0.55, skip_box_thr=0.1)`, with boxes normalised over the global extent.
3. **GREEDY‑NMM with IOS:** merge instead of suppress when the intersection over the smaller object is above 0.5.
4. **Mask union with ownership:** union the polygons when IOS > 0.5. Keep a fragment only if its centroid is in the tile's central zone, unless it touches the tile border.

Quick baseline with SAHI:

```python
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
m = AutoDetectionModel.from_pretrained(model_type="ultralytics", model_path="weights/best.pt",
                                       confidence_threshold=0.25, device="cuda:0")   # "yolov8" in older SAHI
res = get_sliced_prediction("zone.tif", m, slice_height=512, slice_width=512,
                            overlap_height_ratio=0.1875, overlap_width_ratio=0.1875,
                            postprocess_type="GREEDYNMM", postprocess_match_metric="IOS",
                            postprocess_match_threshold=0.5)
```

Merge-specific metric: the **number of duplicates along tile borders** (pairs with IOS > 0.5), reported next to mAP and area error.

### 12.3 Vectorisation (`vectorize.py`)

* `rasterio.features.shapes(mask, transform=T)`, then `simplify(0.1 m)`, then `to_crs(2154)`, then `.area`.
* Outputs: `roofs_pred.gpkg` and `roofs_gt.gpkg`, with TP / FP / FN layers.

### 12.4 Map (`mapping.py`)

* A Folium map on an IGN orthophoto basemap: predictions filled, ground truth outlined, and a popup per roof (area, score, error).
* A summary box: estimated vs true total area, signed error, and zone area.
* Exports: `results/maps/roofs_map.html` and a static PNG.

---

## 13. Demonstration app

`app/app.py` (Gradio):

1. **Input:** an uploaded image, or a tile or zone picked from the test split (where ground truth exists).
2. **Controls:** preprocessing preset (none / best), GSD, tile size and overlap, confidence threshold.
3. **Outputs:** mask overlay, map, total area (with the error measured on test), roof count, and time per km².
4. **Before/after preprocessing view** on a target-domain image.
5. **Performance target:** under about 10 s on CPU for one 1024 tile. Export to ONNX if needed. Record a short backup video.

---

## 14. Model comparison

All models use the best preprocessing found, the same split and the same metrics. Training and inference times are reported too.

### 14.1 YOLO11‑seg

* `YOLO("yolo11s-seg.pt").train(data=..., epochs=30, seed=s, deterministic=True, **ultra_aug)`.
* Run `yolo11m-seg` once, to compare model size with preprocessing as a lever.

### 14.2 Mask R‑CNN

* Torchvision `maskrcnn_resnet50_fpn_v2(weights="DEFAULT")`, with new box and mask predictors for 2 classes.
* COCO export, SGD with lr 0.005, momentum 0.9, wd 1e‑4, same number of epochs.
* Detectron2 is an alternative if the installation works.

### 14.3 DETR family

* **RT‑DETR** (Ultralytics `RTDETR("rtdetr-l.pt")`). Boxes only, so compare at box mAP.
* **DETR** `facebook/detr-resnet-50` via Hugging Face `transformers`. Expect slow convergence; report honestly if it underperforms within the budget.
* **Masks for box-only models:** use their boxes as SAM 3 prompts (§14.4). This gives every detector the same box → mask path.

### 14.4 SAM 3

* Official Meta repository. The weights are gated on Hugging Face, so request access early. The `segment-geospatial` wrapper handles GeoTIFFs and text prompts.
* **Zero-shot text mode:** test the prompts `"roof"`, `"rooftop"`, `"building"` and `"house roof"`. This prompt ablation is cheap.
* **Box-prompt mode:** YOLO boxes → SAM 3 masks. Check whether it improves mAP@0.5:0.95 and the area error.
* **Expected weakness:** attached blocks merge into one mask. Show it.
* Cache the predictions so the demo does not need a GPU.

### 14.5 Optional extensions

* A polygonal method (HiSup or Frame Field Learning) for regular outlines.
* Initialisation pretrained on INRIA.

### 14.6 Comparison table

| Model | Type | mAP50 src | mAP50‑95 src | mAP50 tgt | IoU tgt | Signed area error | Train time | s/km² |
|---|---|---|---|---|---|---|---|---|

---

## 15. Extension: solar potential

* **Usable area** = roof area × usable fraction. The fraction is an explicit hypothesis: 0.4 for pitched roofs and 0.6 for flat roofs, with a sensitivity range of 0.3–0.6.
* **Yield:** the PVGIS API, e.g. `https://re.jrc.ec.europa.eu/api/v5_2/PVcalc?lat=43.604&lon=1.443&peakpower=1&loss=14&outputformat=json`, gives kWh/kWp/year. Assume ≈ 0.2 kWp/m².
* **Energy** = usable area × 0.2 × yield. Report it as a range and propagate the area error from §11.2.

---

## 16. Failure analysis

* Take the 30 worst test tiles of the best configuration. Tag each error cluster in `failures.csv` with one of: `shadow | vegetation | ground-coloured roof | courtyard | tile border | attached buildings | label error | other`.
* Produce a bar chart of causes and a before/after per cause (for example, does CLAHE fix shadows, and does Retinex over-expose bright roofs?).
* Include a gallery of 2 examples per cause.

---

## 17. Engineering workflow

* **Branches:** one per feature (`feat/download`, `feat/splits`, `feat/preproc-color`, `feat/tiling-merge`, `exp/ablation-stage1`, `feat/sam3`, `feat/app`). Pull requests are reviewed before merging into `main`.
* **Commits:** small, regular, with conventional messages (`feat:`, `fix:`, `exp:`, `docs:`).
* **Pre-commit:** `check-added-large-files --maxkb=500`, `ruff`, `black`, and a hook that rejects `*.jpg|*.tif|*.pt`.
* **CI:** `pytest tests/` on CPU at each pull request.
* **Weights** are stored outside git (Drive or a private Hugging Face repo), and the README links to them.
* **Release:** a `v1.0` tag on the final version. The README commands are checked on a clean clone.
* **Tracking:** `CONTRIBUTIONS.md` and `docs/journal/journal.md` are updated every week.

---

## 18. Timeline

| Weeks | Data and preprocessing | Models and evaluation | Exit criterion |
|---|---|---|---|
| 1 | dataset audit, provenance check | environment, GPU access | audit figures |
| 2 | `download.py` (IGN same tiles, 2 cities, BD TOPO), mosaic, global labels | label control, size statistics | `roofs_global.gpkg` |
| 3 | spatial split, YOLO / COCO conversion, tests | YOLO wrapper, aug freeze, logger, **reference run** | `splits_v1.csv`, A00 logged |
| 4 | normalize, gray-world, Reinhard, hist_match, CLAHE, before/after | COCOeval, pixel IoU, bootstrap, **leakage experiment** | figures + `leakage.csv` |
| 5 | FDA, gamma, Retinex, shadow, denoise, resize, tiling + merge | augmentation, RHM, AdaBN, target evaluation | reference mAP on source and targets |
| 6 | INRIA subset, T3 labels | resumable `run_ablation.py` | dry run OK |
| 7–8 | stage-1 ablation runs | stage-1 ablation runs | ≥ 15 stage-1 runs |
| 9 | analysis, choice of combinations | heatmap v1 | stage-2 list |
| 10 | domain experiments T1–T4 | stage-2 combinations | `domain.csv` |
| 11 | resolution study | stage 3: top-3 × 3 seeds | `ablation.csv`, `resolution_by_size.csv` |
| 12 | SAM 3 (text + boxes) | Mask R‑CNN, RT‑DETR / DETR | `models.csv` |
| 13 | full-zone reconstruction, map, area | failure analysis, area statistics | map + `area.csv` + `failures.csv` |
| 14 | demo app | result figures | demo runs on CPU |
| 15–16 | report writing, solar extension | report writing | report v1 |
| 17–18 | corrections, slides, video, `v1.0` | corrections, slides, rehearsal | final release |

If time runs short, cut in this order: DETR (keep RT‑DETR), solar, the polygonal extension, the INRIA cross-city experiment, T3.
The core is never cut: ablation, domain study, 3 seeds, map and area.

---

## 19. Deliverables

* **Code:** a reproducible repository with pinned dependencies, fixed seeds, no data or weights, a README with one command per table, and a `v1.0` tag.
* **Results:**
  * ablation table and heatmap;
  * leakage measurement;
  * domain table with gap recovered;
  * resolution by size;
  * model comparison;
  * roof map with total area and signed error;
  * failure gallery.
* **Report** (15–20 pages):
  1. context
  2. data and licences
  3. preprocessing
  4. models
  5. protocol
  6. results
  7. interpretation
  8. limits
  9. recommendation
* **Slides** (6–10), each with one message and one key number. Suggested sequence: problem (two cities side by side), pipeline diagram, leakage, ablation, domain, resolution, models, map and area, recommendation.
* **Demo** plus a backup video.

---

## 20. Risks

| Risk | Probability | Impact | Mitigation |
|---|---|---|---|
| Source imagery licence unclear | medium | high | rebuild the same tiles from IGN BD ORTHO (§4.2) |
| GSD ambiguity | high | high | compute areas from georeferencing in Lambert‑93, never from an assumed GSD |
| Not enough GPU | medium | high | fixed subset, 640 px after ×2 downsample, Kaggle + Colab in parallel |
| Small source area, so high variance | high | medium | 3 seeds, block bootstrap, optional spatial K-fold |
| BD TOPO footprints ≠ roofs | high | medium | registration check, buffer, pixel IoU next to mAP, visual control |
| SAM 3 access or API changes | medium | low | request access early, samgeo wrapper, SAM 2 + boxes as fallback |
| DETR does not converge | high | low | RT‑DETR as the main transformer baseline |
| Merge bugs (duplicates) | medium | medium | duplicate metric, synthetic unit test with a roof crossing tiles |
| A gain within the noise is reported as a gain | medium | high | decision rule applied automatically in `make_tables.py` |

---

## 21. References

**Datasets**
* Maggiori et al., 2017. *Can semantic labeling methods generalize to any city? The Inria Aerial Image Labeling benchmark.* IGARSS. https://project.inria.fr/aerialimagelabeling/ · https://huggingface.co/datasets/blanchon/INRIA-Aerial-Image-Labeling
* Van Etten et al., 2018. *SpaceNet: a remote sensing dataset and challenge series.* https://arxiv.org/abs/1807.01232
* Ji, Wei, Lu, 2019. *Fully convolutional networks for multisource building extraction from an open aerial and satellite imagery data set.* IEEE TGRS (WHU Building).
* Mohanty et al., 2020. *Deep learning for understanding satellite imagery: an experimental survey.* Frontiers in AI (CrowdAI Mapping Challenge).
* Garioud et al., 2023. *FLAIR: a country-scale land cover semantic segmentation dataset from multi-source optical imagery.* https://arxiv.org/abs/2310.13336 · https://ignf.github.io/FLAIR
* Wang et al., 2021. *LoveDA: a remote sensing land-cover dataset for domain adaptive semantic segmentation.* NeurIPS Datasets & Benchmarks.
* IGN BD ORTHO (Licence Ouverte 2.0): https://geoservices.ign.fr/bdortho · BD TOPO: https://geoservices.ign.fr/bdtopo
* Microsoft Global ML Building Footprints: https://github.com/microsoft/GlobalMLBuildingFootprints

**Models**
* Ronneberger et al., 2015. *U‑Net.* MICCAI.
* He et al., 2017. *Mask R‑CNN.* ICCV.
* Iglovikov et al., 2018. *TernausNetV2.* CVPR Workshops. https://github.com/ternaus/TernausNetV2
* Carion et al., 2020. *End-to-end object detection with transformers (DETR).* ECCV.
* Zhao et al., 2024. *DETRs beat YOLOs on real-time object detection (RT‑DETR).* CVPR.
* Cheng et al., 2022. *Masked-attention mask transformer (Mask2Former).* CVPR.
* Girard et al., 2021. *Polygonal building extraction by frame field learning.* CVPR.
* Zorzi et al., 2022. *PolyWorld.* CVPR.
* Xu et al., 2023. *HiSup: accurate polygonal mapping of buildings with hierarchical supervision.* ISPRS J.
* Kirillov et al., 2023. *Segment Anything.* ICCV. · Meta, 2025. *SAM 3: Segment Anything with Concepts.*
* Ultralytics YOLO11 / RT‑DETR: https://docs.ultralytics.com
* samgeo SAM 3 guide: https://aibook.gishub.org/book/advanced/sam-geospatial · SegEarth‑OV‑3: https://github.com/earth-insights/SegEarth-OV-3 · SAM 3 in remote sensing: https://arxiv.org/html/2512.08730v2

**Domain adaptation and preprocessing**
* Tuia, Persello, Bruzzone, 2016. *Domain adaptation for the classification of remote sensing data.* IEEE GRSM.
* Reinhard et al., 2001. *Color transfer between images.* IEEE CG&A.
* Yang & Soatto, 2020. *FDA: Fourier domain adaptation for semantic segmentation.* CVPR.
* Yaras et al., 2021. *Randomized histogram matching.* https://arxiv.org/abs/2104.14032
* Li et al., 2016. *Revisiting batch normalization for practical domain adaptation (AdaBN).*
* Benjdira et al., 2019. *Unsupervised domain adaptation using GANs for semantic segmentation of aerial images.* Remote Sensing.
* Tasar et al., 2020. *ColorMapGAN.* IEEE TGRS.
* Pizer et al., 1987. *Adaptive histogram equalization and its variations.* · Zuiderveld, 1994. *CLAHE.* Graphics Gems IV.
* Jobson, Rahman, Woodell, 1997. *A multiscale retinex for bridging the gap between color images and the human observation of scenes.* IEEE TIP.
* Buslaev et al., 2020. *Albumentations.* Information.

**Tiling, merging, resolution**
* Akyon et al., 2022. *Slicing aided hyper inference (SAHI).* ICIP. https://github.com/obss/sahi
* Solovyev et al., 2021. *Weighted boxes fusion.* Image and Vision Computing. https://github.com/ZFTurbo/Weighted-Boxes-Fusion
* Shermeyer & Van Etten, 2019. *The effects of super-resolution on object detection performance in satellite imagery.* CVPR Workshops.

**Evaluation**
* Kattenborn et al., 2022. *Spatially autocorrelated training and validation samples inflate performance assessment of CNNs.* ISPRS Open J.
* Roberts et al., 2017. *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure.* Ecography.
* Bouthillier et al., 2021. *Accounting for variance in machine learning benchmarks.* MLSys.
* Cheng et al., 2021. *Boundary IoU.* CVPR.

**Applications**
* Lee et al., 2019. *DeepRoof: a data-driven approach for solar potential estimation using rooftop imagery.* KDD.
* PVGIS (JRC): https://re.jrc.ec.europa.eu/pvg_tools/

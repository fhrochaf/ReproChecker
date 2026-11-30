---
name: landslide-mapping-domain-reference
description: Background knowledge on remote-sensing-based landslide mapping - what such studies look like, the typical mapping workflow, the data and method families involved, and the artifacts each method produces or needs. Reference material only; the task instructions and output formats given to an agent always take precedence.
---

# Landslide Mapping — Domain Reference

Background knowledge on remote-sensing-based landslide mapping. It describes the
field; it does not define labels, criteria or tasks. Where a task gives its own
definitions or rules, follow those.

## 1. What a landslide mapping study is

Landslide mapping (also called detection, identification, extraction,
recognition, delineation, segmentation or inventory mapping) locates landslides
that **have occurred** and marks their presence, position or outline, usually
from images or elevation data acquired after an event or over a period. The
result is a landslide map or inventory: polygons, points, a pixel mask, bounding
boxes, or image tiles labelled landslide / non-landslide.

Typical settings: event-based mapping after an earthquake, rainstorm or typhoon
(often with pre- and post-event images), historical or multi-temporal
inventories, and mapping of old or vegetated landslides from LiDAR terrain.

Neighbouring topics share vocabulary but answer different questions:

| Topic | Question it answers | Typical cues |
|---|---|---|
| Landslide mapping | Where are the landslides that happened? | detection accuracy, F1/IoU, mapped polygons, change detection, segmentation |
| Susceptibility, hazard, risk | Where or when may landslides happen? | conditioning or causative factors, frequency ratio, susceptibility index, AUC of a susceptibility map, nowcasting, early warning |
| Deformation and activity | Which slopes are moving, and how fast? | InSAR, SBAS, PS, offset tracking, GNSS, velocity (mm/yr), time series, active or potential landslides |
| Characterisation | What is this landslide like, and why did it happen? | morphology, volume, runout, kinematics, failure mechanism, slope stability, triggers, dating, a single named landslide |

Mapping often appears inside the other topics, e.g. an inventory mapped as the
first step of a susceptibility study, or InSAR products fed to a detection
network. Whether such a paper is about mapping depends on what it presents and
evaluates as its contribution.

## 2. Typical mapping workflow

Most methods follow these stages, though papers rarely name all of them.

1. **Data acquisition.** Imagery and terrain data for the study area and period;
   for change detection, pre- and post-event acquisitions.
2. **Pre-processing.** Radiometric or atmospheric correction, orthorectification,
   co-registration, pan-sharpening, cloud masking, mosaicking; SAR calibration,
   speckle filtering and terrain correction; DEM resampling and void filling;
   tiling images into patches for deep learning.
3. **Reference data preparation.** Building or reusing a landslide inventory;
   rasterising polygons into masks or boxes; choosing negative samples; splitting
   into training, validation and test sets (random, spatial blocks, or separate
   areas or events); data augmentation.
4. **Feature derivation.** Spectral indices (e.g. NDVI, brightness, bare-soil
   indices), pre/post differences or ratios, texture measures, terrain
   derivatives (slope, curvature, roughness, hillshade, openness, sky-view
   factor), SAR backscatter change, coherence or polarimetric parameters. Deep
   learning methods often skip this stage or stack a few derived layers as extra
   input channels.
5. **Decision / classification.** The component that labels pixels, objects,
   tiles or regions as landslide or not (see Section 4).
6. **Post-processing.** Morphological filtering, removing small objects or
   objects on flat terrain, slope or elevation masks, merging tiles, vectorising,
   separating coalesced landslides.
7. **Accuracy assessment.** Comparison with reference data using a confusion
   matrix and metrics such as precision, recall, F1, IoU / mIoU, overall
   accuracy, kappa, or object-based matching (true and false detections, area
   agreement). Transfer tests apply a trained model to another area or event.

## 3. Data commonly involved

**Reference data (landslide inventories).** The ground truth used to train or
validate the method. Sources: manual interpretation of high-resolution images by
the authors, field surveys, inventories from agencies or earlier publications,
event inventories compiled after major earthquakes or storms, and public
benchmark datasets released for training and comparing detection models. A
benchmark dataset usually provides both the input image patches and their
labels.
Inventories differ in format (polygons, points, masks), date and completeness,
which strongly affects reported accuracy.

**Input data.**
- Optical satellite imagery: freely available (Sentinel-2, Landsat) or
  commercial and restricted (PlanetScope, RapidEye, SPOT, Pléiades, WorldView,
  GeoEye, GaoFen, ZY-3); image services such as Google Earth.
- Aerial and UAV images, orthophotos, and photogrammetric point clouds or
  surface models.
- SAR: Sentinel-1, ALOS-2 PALSAR-2, COSMO-SkyMed, TerraSAR-X, RADARSAT-2,
  GaoFen-3, LuTan-1. Used as amplitude/backscatter, coherence, polarimetric
  parameters, or InSAR phase and displacement products.
- Elevation: global DEMs (SRTM, ASTER GDEM, ALOS World 3D, Copernicus DEM),
  national or airborne LiDAR DTMs, stereo-derived DSMs, and their derivatives.
- Auxiliary layers: land cover, geology, rainfall, roads, rivers, building
  footprints, and masks (water, cloud, vegetation, urban).
- Derived products the authors compute (indices, difference images, terrain
  derivatives) are not separate datasets; the datasets are their source data.

**Access.** Free open data (Copernicus, USGS, many national LiDAR portals), free
with registration, commercial purchase, restricted to programmes or
institutions, or created by the authors and shared, or not, with the paper.

## 4. Method families

The families differ in which component makes the landslide / non-landslide
decision. Many workflows combine families, e.g. deep learning with rule-based
post-processing, or object-based segmentation followed by a classifier.

**Rule-based (knowledge-driven).** No parameters are learned from labelled
examples. Examples: thresholds on indices or change images (fixed, or automatic
such as Otsu), decision rules set by the authors, object-based image analysis
with rule sets (OBIA / GEOBIA, often in eCognition), terrain and morphometric
rules from DEMs, region growing, and change detection by thresholding.
- Inputs: images and derived layers; thresholds and rule values.
- What reproduction needs: the rule set or processing model, every threshold
  and parameter (segmentation scale, shape and compactness weights), the order
  of operations, and the pre- and post-processing settings.

**Machine learning (classical / statistical).** A model learned from labelled
samples decides, usually on engineered features. Examples: random forest, SVM,
k-nearest neighbours, gradient boosting (XGBoost, LightGBM, CatBoost), decision
trees, maximum likelihood, logistic regression, Markov random fields,
unsupervised clustering (k-means, ISODATA, fuzzy c-means), and shallow neural
networks on hand-crafted features.
- Inputs: a feature stack plus training samples (points, pixels or objects).
- What reproduction needs: the feature list and how each is computed, the
  training and test samples or how they were drawn, hyperparameters, software
  and version, and the trained model if the authors release it.

**Deep learning.** A neural network learns features from the data and makes the
decision. Examples: CNN tile classifiers; semantic segmentation networks (FCN,
U-Net and variants, DeepLab, HRNet, SegFormer and other transformers);
detection and instance segmentation (Faster R-CNN, Mask R-CNN, YOLO); change
detection networks (Siamese networks, bi-temporal transformers); GANs; and
pretrained or foundation models (e.g. SAM, Prithvi) used zero-shot, with
prompts, or fine-tuned.
- Inputs: image patches (often multi-channel: bands plus DEM derivatives) and
  label masks or boxes.
- Typical building blocks: a backbone (ResNet, VGG, EfficientNet, Swin, ViT),
  often initialised with weights pretrained on ImageNet or another dataset; a
  decoder or detection head; added modules (attention, feature fusion,
  multi-scale blocks).
- What reproduction needs: the network code including the authors' changes, the
  pretrained backbone or weights it starts from (usually a named public
  checkpoint, e.g. ImageNet weights; the image collection behind it is not a
  dataset of the study), the training configuration
  (loss, optimiser, learning rate, epochs, batch size, augmentation, patch size,
  normalisation), the data splits, and ideally the trained weights. Code from a
  public framework (e.g. MMSegmentation, Detectron2, Ultralytics,
  segmentation_models_pytorch) without the authors' configuration and weights is
  not the authors' implementation.

**Implementation contexts.** Methods are written as new code, built on a public
framework or architecture, run inside existing software (eCognition, ArcGIS,
QGIS, ENVI, SNAP, Google Earth Engine built-in algorithms), or reused unchanged
from an earlier publication. Each leaves different artifacts: source code,
modified framework code and configuration files, rule sets or project files,
platform scripts, or a citation.

## 5. Artifacts a reproduction can use

- **Code:** scripts, notebooks or repositories implementing the method or the
  pre- and post-processing; platform scripts (e.g. Google Earth Engine).
- **Model weights:** trained checkpoints; pretrained backbone weights the
  training starts from.
- **Configuration:** training config files, hyperparameter tables, rule sets,
  processing models or graphs (e.g. SNAP graphs, ArcGIS ModelBuilder, eCognition
  rule sets), parameter files.
- **Data:** the inventory used, the image patches and masks, the train/test
  splits, sample points, the mapped output.
- **Documentation:** a README or supplementary description of the steps and
  software versions. Documentation without the artifacts it describes is not
  enough to rerun the method.

Common locations: a data or code availability statement, supplementary
material, footnotes, acknowledgements, the publisher's landing page, and
repositories such as GitHub, GitLab, Zenodo, Figshare, Mendeley Data, PANGAEA,
OSF and Hugging Face. "Available on request" gives no access by itself.

## 6. Reading a paper

- **Own method versus others.** A paper's contribution is the method or
  variants it presents and evaluates as its own (a new architecture, an adapted
  model, a new rule set, a new combination of inputs). Methods run only for
  comparison, and tools used only for pre-processing, visualisation or accuracy
  assessment, are not the contribution. A published method the authors build on
  is the basis of their method, not a separate contribution. A study that
  applies or transfers a published method to new data without a method of its
  own has that method as its subject. A study that only compares published
  methods, networks, classifiers or sensors, none of them its own, is out of
  scope.
- **Several variants.** Papers often test variants of one method (input
  combinations, backbones, modules switched on or off). The variants the authors
  present as part of their contribution belong together.
- **Introduction-only mentions.** Datasets and methods cited only in the
  introduction or related work are background, not something the study used,
  unless they also appear in the methods, results, figures or tables.
- **Names.** Use the names the paper gives (sensor and product level,
  inventory, model). Generic categories ("satellite imagery", "a CNN") are what
  a reader cannot retrieve; when the paper gives no name, describe the data by
  content, area and date or sensor.

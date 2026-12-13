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
- Variables the authors compute (indices such as NDVI, difference images,
  terrain derivatives) are prepared from other data and often stacked as input
  channels.

**Raw and derived data.** Raw data is what a provider or an earlier work
releases: a sensor product at a stated level, a released benchmark, an inventory
published by another work. Derived data is what the authors make from raw data
for their method: patches, a selection or subsample, resampled or fused imagery,
composites (an annual median), computed variables (an index, slope), converted
or refined labels, a merged dataset. A derived dataset names its raw data in
derived_from. A citation is a reference to the work that released the raw data,
not a dataset: authors who rasterise and split an inventory published by another
work have derived data whose raw data is that inventory, and the citation is its
source.

**Names of common sensors and products.** Name them as the provider does, with
the level or version the paper states, so the same product gets the same name in
every paper.
- Optical: Sentinel-2 (MSI, Level-1C or Level-2A); Landsat 5 TM, 7 ETM+, 8 and 9
  OLI (Collection 2, Level-1 or Level-2); PlanetScope; RapidEye; SPOT 6 and 7;
  Pléiades; WorldView-2 and -3; GeoEye-1; GaoFen-1, -2 and -6; ZY-3; Jilin-1;
  TripleSat; Google Earth imagery.
- SAR: Sentinel-1 (GRD or SLC, IW mode); ALOS PALSAR and ALOS-2 PALSAR-2;
  RADARSAT-2; TerraSAR-X; COSMO-SkyMed; GaoFen-3.
- Elevation: SRTM (1 arc-second), NASADEM, ASTER GDEM, ALOS World 3D (AW3D30),
  Copernicus DEM (GLO-30), TanDEM-X, national LiDAR DTMs.
- Global layers: JRC Global Surface Water, ESA WorldCover, CORINE,
  SoilGrids, CHIRPS and GPM IMERG rainfall.

**Public benchmarks.** Released datasets for training and comparing landslide
detection models (for example Landslide4Sense, the Bijie landslide dataset,
the CAS Landslide Dataset, GVLM) have a fixed release and usually their own
train, validation and test splits. A benchmark bundles input patches and
labels, so one link or record often serves several entries of a study.

**Who produced a dataset.** Public benchmarks, sensor and global products and
inventories released by other publications or organisations are external when
the method receives them as released: the dataset is cited to an earlier
publication or a named provider. Once the authors prepare them (cut or select
samples, resample, augment, split, merge, draw or refine labels) the method
receives the authors' data, which is the study's own and names its source. A
benchmark is the study's own as well when the paper presents it as its
contribution and credits no earlier publication for it (for example a paper that
releases a benchmark together with detection models). Reproducing prepared data
needs the source and a description of the preparation: a link to the source
alone gives the released data, not what the method received.

**Global products and archives.** Standard layers (a global DEM such as SRTM or
Copernicus DEM, a hydrography layer such as HydroSHEDS, Sentinel or Landsat
archives, Google Earth imagery, global land-cover or soil maps) are subset by
the study area and period, so a user retrieves the study extent, not whole
tiles. Versions of a product can differ in content (for example DEM releases or
resolutions). Image services such as Google Earth show imagery of different
dates for the same place.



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
  normalisation), the data splits, and ideally the trained weights. Values
  that practitioners usually set the same way: batch size, number of epochs,
  usual augmentations, optimiser defaults. Values that define the method: the
  architecture, added components and decision rules. Code from a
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
- **Scripts that load data:** a platform script (e.g. Google Earth Engine) that
  loads a named product, collection and date range, though the data is not stored
  with it. A repository README may link
  further stores (a Zenodo DOI, a Drive directory) that hold the training
  data, so those links are part of the repository's artifacts.
- **Documentation:** a README or supplementary description of the steps and
  software versions. Documentation without the artifacts it describes is not
  enough to rerun the method.

Common locations: a data or code availability statement, supplementary
material, footnotes, acknowledgements, the publisher's landing page, and
repositories such as GitHub, GitLab, Zenodo, Figshare, Mendeley Data, PANGAEA,
OSF and Hugging Face. "Available on request" gives no access by itself.

## 6. Judging whether something can be reproduced

**Data: can the same data be retrieved?** Similar data is not the same data.
Another benchmark of the same task, other dates or another sensor does not
count as obtaining the dataset.
- What pins data down: a named product with its level and version; a benchmark
  release with its splits; an inventory with its source or record; a sensor, area
  and date range, or an archive collection with its filters; a DOI or record.
- What does not: "Google Earth images of the area" without dates; UAV images
  without provider or flight; labels drawn by the authors and not shared; "available
  on request" or "in due course". Labels drawn or refined by hand cannot be
  rebuilt; a mechanical conversion can.
- An open or free route to a product is not enough alone: the records the paper
  used must be identifiable.

**Methods: if the authors' code did not exist, would a practitioner know what to
build?**
- Must be described: the architecture, or the public base and the changes made
  to it; the modules the authors added; the decision rules, thresholds and their
  values; the features and classifier; the loss.
- A practitioner can set: batch size, number of epochs, learning rate within
  usual ranges, usual augmentations, optimiser defaults, random seeds.
- A named public base used unchanged is reproducible as it is. A component the
  authors introduced and describe only by name ("an enhanced attention module")
  is not.

**Cases.**
- A public benchmark used as released, with its splits and an open download:
  likely.
- The same benchmark re-split at stated proportions: likely. Subsampled or
  relabelled without saying how: unlikely.
- The authors' own database of hand-labelled web images, announced for later:
  unlikely.
- A global elevation layer named by product and version for a stated area: likely.
  "Satellite imagery" without sensor or dates: unlikely.
- A network on a public base with an added module whose structure is given: likely.
  The same module described only by name: unlikely.
- A public detector or classifier run unchanged, training values not given:
  likely.
- A rule-based method whose thresholds are not given: unlikely.

## 7. Reading a paper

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
  combinations, backbones, modules switched on or off). Steps that only
  combine the outputs of one method are typical: majority voting or averaging
  across an ensemble, test-time augmentation, tile merging.
- **Main and set-apart experiments.** Papers on one event or region usually
  report the main accuracy results, then set apart: transfer to another area or
  event, validation of the network on standard benchmark datasets before the
  main experiment ("model validation"), extra case studies, sensitivity checks,
  and a map of the trained method applied after its evaluation. A paper about
  earthquake landslides that also validates its network on a public benchmark
  is an example of the benchmark being set apart.
- **Introduction-only mentions.** Datasets and methods cited only in the
  introduction or related work are background, not something the study used,
  unless they also appear in the methods, results, figures or tables.
- **Names.** Typical printed names are sensor and product levels (Sentinel-2
  L2A), inventories and benchmarks (Bijie landslide dataset), and models (U-Net,
  DeepLabV3+). A phrase such as "landslide dataset" or "satellite imagery" is
  not a name.

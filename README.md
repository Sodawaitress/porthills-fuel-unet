# Pre-fire fuel map for the 2017 Port Hills fire (U-Net)

Code for the pre-fire (2015–16) vegetation and fuel map of the 2017 Port Hills fire, Christchurch, New Zealand. The map checks and updates the 2012 New Zealand Land Cover Database (LCDB) with LINZ aerial photographs, 2015 LiDAR canopy height and Global Forest Change data, using a U-Net model. It was produced for fire-spread modelling with Prometheus.

Author: Yu (Hooper) Zhou, Lincoln University, 2026.

This repository contains code only. The data are public (see *Data*) or were provided by the project team, and are not included.

## Pipeline

Run the scripts in this order from the repository root, for example `python scripts/10_chm_2015.py`. Each script starts with a comment that lists its inputs and outputs.

| Step | Script | What it does |
|---|---|---|
| Grid | `grid.py` | Shared grid: MasterGrid2017Square (NZTM2000, EPSG:2193), 7020 × 7180 m |
| 1 Aerial photos | `08_merge_aerial.py` | Mosaics the LINZ 2015–16 aerial photographs over the grid |
| 2 LCDB | `09_lcdb2012_labels.py` | Clips LCDB v6.0 Class_2012 to the study area |
| 3 Canopy height | `10_chm_2015.py`, `11_chm_by_lcdb.py` | Canopy height = 2015 LiDAR surface model − 2018–19 elevation model; height summary by LCDB class |
| 4 Pine split | `12_pine_split.py`, `13_pine_smooth.py` | Splits LCDB exotic forest into young/open and closed pine (95th-percentile height ≥ 10 m and cover ≥ 70%); 5 × 5 smoothing |
| 5 Training labels | `14_labels.py`, `14b_labels_v2.py`, `14c_label_check.py` | Labels from LCDB 2012 kept only where canopy height and Hansen forest loss agree; cleaning with the first model; visual check |
| 6 Test points | `15_reference_points.py`, `15b_chips.py` (+ `15b_interpret_template.html`), `15c_import_interpretation.py`, `15d_review_clearfell.py` | 260 stratified random test points; image chips and a web page for blind interpretation; import; re-check of points with harvest traces |
| 7 Model | `18_unet_input.py`, `19_unet.py`, `19b_unet_v2.py` | Five-band input at 0.625 m; U-Net v1 (used to clean the labels); **U-Net v2, the final model** (`--no-chm` for the photo-only model used where there is no LiDAR) |
| 8 10 m map | `21_pine_split_v2.py` | Aggregates to 10 m and splits pine into young/open and closed |
| 9 Accuracy | `20_accuracy.py` | Accuracy on the 260 test points: stratified estimators (Olofsson et al., 2014; Stehman, 2014), bootstrap intervals, paired comparison with LCDB 2012 |
| 10 Delivery | `23_deliver.py`, `27_fill_outside_lcdb.py` | 10 m fuel grid in LCDB codes (ESRI ASCII for Prometheus), extension codes, 20 m layers, check-and-update map; LCDB 2012 outside the study area |

`scripts/tested_not_used/` holds models that were tested and not used in the final map: random forest v1 and v2 (`16_features.py`, `16b_labels_1p25m.py`, `17_rf.py`) and U-Net v3 with a ResNet-50 encoder (`19c_unet_v3.py`). `20_accuracy.py` also lists their outputs. It skips any map that is not present.

## Data

The scripts expect this folder layout:

```
data/
  boundary/      2017 fire perimeter; study area (perimeter + 500 m, FireExtent2017_2193_500m)
  raw_veg/       LCDB clip, aerial mosaic, canopy height, labels and model outputs (made by the scripts)
  reference/     test points and interpretation (made by scripts 15–15d)
  external/      A3_reference_cells.csv: aerial-checked 30 m reference cells from an earlier
                 Lincoln University project (ERST619), used only to choose the training epoch
  PortHills_DEM_1m_2018_2019_MasterGrid2017Square/   2018–19 LiDAR elevation model on the grid
```

| Data set | Source |
|---|---|
| Canterbury 0.3m Rural Aerial Photos (2015–2016), RGB + NIR | LINZ, read directly from https://nz-imagery.s3-ap-southeast-2.amazonaws.com/canterbury/canterbury_2015-2016_0.3m/ |
| Christchurch 0.075m Urban Aerial Photos (2015–2016) | LINZ Data Service, layer 53451 (interpretation only) |
| Canterbury – Christchurch and Selwyn LiDAR 1m DSM (2015) | LINZ, https://nz-elevation.s3.ap-southeast-2.amazonaws.com/canterbury/christchurch-and-selwyn_2015/dsm_1m/2193/collection.json |
| LiDAR 1 m DEM 2018–19 | LINZ, mosaicked on the grid by the project team |
| LCDB v6.0 | Manaaki Whenua – Landcare Research, https://doi.org/10.26060/WM99-RY32 |
| Global Forest Change v1.11 (loss year) | Hansen et al. (2013), read directly from https://storage.googleapis.com/earthenginepartners-hansen/GFC-2023-v1.11/download.html |

## Software

Python 3.12 with the packages in `requirements.txt` (geopandas, rasterio, scikit-learn, PyTorch, segmentation_models_pytorch). The U-Net was trained on an Apple M4 (PyTorch MPS); training takes about 30–50 minutes per model.

## References

- Hansen, M.C., et al., 2013. High-resolution global maps of 21st-century forest cover change. Science 342, 850–853. https://doi.org/10.1126/science.1244693
- Olofsson, P., Foody, G.M., Herold, M., Stehman, S.V., Woodcock, C.E., Wulder, M.A., 2014. Good practices for estimating area and assessing accuracy of land change. Remote Sensing of Environment 148, 42–57. https://doi.org/10.1016/j.rse.2014.02.015
- Ronneberger, O., Fischer, P., Brox, T., 2015. U-Net: Convolutional networks for biomedical image segmentation. MICCAI 2015, LNCS 9351, 234–241. https://doi.org/10.1007/978-3-319-24574-4_28
- Stehman, S.V., 2014. Estimating area and map accuracy for stratified random sampling when the strata are different from the map classes. International Journal of Remote Sensing 35, 4923–4939. https://doi.org/10.1080/01431161.2014.930207

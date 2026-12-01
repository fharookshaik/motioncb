# Third-party data, software, and licences

| Component | Use | Licence or terms | Attribution |
|---|---|---|---|
| V20260203 ground-mounted solar polygons | Training and evaluation labels | dl-de/by-2-0 (Datenlizenz Deutschland, Namensnennung 2.0) | Manske / UFZ. Raw polygons are not redistributed in this release. |
| BKG VG250 administrative boundaries (Verwaltungsgebiete 1:250 000) | Bundesland membership and split assignment | dl-de/by-2-0 (per the BKG terms of use, document dated 19.08.2025) | "Â© BKG (year of last data retrieval) dl-de/by-2-0, Datenquellen: https://sgx.geodatenzentrum.de/web_public/gdz/datenquellen/datenquellen_vg_nuts.pdf". Link "BKG" to https://www.bkg.bund.de and "dl-de/by-2-0" to https://www.govdata.de/dl-de/by-2-0. Raw boundary files are not redistributed. |
| Copernicus Sentinel-2 L2A | Input imagery (2024 summer composites) | Copernicus open data terms | Contains modified Copernicus Sentinel data 2024. Accessed through Microsoft Planetary Computer. |
| Microsoft Planetary Computer | Imagery access (STAC) | Planetary Computer terms of use | Accessed through the public STAC API. |
| Ultralytics YOLO11 (ultralytics package) | Model architecture, training, inference | AGPL-3.0 | Ultralytics. This is why the project code is AGPL-3.0. |
| PyTorch, torchvision | Deep learning framework | BSD-style licence (PyTorch) | PyTorch contributors. |
| ONNX | Model export | Apache-2.0 | ONNX contributors. |
| ONNX Runtime (onnxruntime) | Parity check and speed test | MIT | Microsoft and contributors. |
| GeoPandas, Shapely, Rasterio, GDAL | Geometry and raster I/O | BSD / MIT-style licences | Project maintainers. |
| Hydra | Configuration | MIT | Meta Platforms and contributors. |
| OmegaConf | Configuration | BSD-3-Clause | Omry Yadan and contributors. |

Software versions are pinned in `uv.lock`. The licence texts of the Python packages are in the environment (`.venv`).

Optional real data (not bundled):
- Sentinel-1 GRD scenes (Copernicus Data Space) -> `sar_edge.ingest.load_sentinel1_grd` (needs rasterio)
- TLE sets (CelesTrak / Space-Track) -> build satrecs with `sgp4.api.Satrec.twoline2rv`

# Flood assessment: Darbhanga, Bihar

Request: Map the flood in Darbhanga, Bihar in July 2020 and include river discharge
Period: 2020-07-01 to 2020-07-31. Planner: rules.

- New flood water: **418.0 km2** (35.4% of the observed land)
- Water already present in the reference image: 9.0 km2
- Permanent water: 0.0 km2 of a 1181.9 km2 study area
- New flood water by land cover: Cropland 410.25 km2, Grassland 2.53 km2, Tree cover 1.26 km2, Bare 0.93 km2, Herbaceous wetland 0.59 km2, Built-up 0.02 km2, Shrubland 0.0 km2
- Risk index: high 412.5 km2, medium 6.8 km2, low 762.6 km2
- Rainfall: 431.7 mm in total, peak 67.4 mm on 2020-07-19

## Data used

| Variable | Dataset | Acquired | Source |
|---|---|---|---|
| rainfall | GPM IMERG daily precipitation (NASA POWER archive) | 2020-07-01, 2020-07-31 | AWS Open Data (nasa-power) |
| elevation | Copernicus DEM GLO-30 | static | AWS Open Data (copernicus-dem-30m) |
| permanent_water | JRC Global Surface Water occurrence v1.4 (1984-2021) | static | Google Cloud Storage (global-surface-water) |
| landcover | ESA WorldCover 10 m 2021 v200 | static | AWS Open Data (esa-worldcover) |
| flood_radar | Sentinel-1 GRD IW, VV polarisation | 2020-07-23, 2020-06-05 | AWS Open Data (sentinel-s1-l1c) |

## Gaps

- river_discharge: No documented open download API was found for this prototype.

The risk index uses assumed weights and ranks places within this study area only.

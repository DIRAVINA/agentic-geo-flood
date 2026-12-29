# Flood assessment: Alappuzha, Kerala

Request: Assess the flood in Alappuzha, Kerala in August 2018
Period: 2018-08-01 to 2018-08-31. Planner: rules.

- New flood water: **140.7 km2** (11.5% of the observed land)
- Water already present in the reference image: 182.2 km2
- Permanent water: 281.2 km2 of a 1502.3 km2 study area
- New flood water by land cover: Cropland 97.43 km2, Herbaceous wetland 28.14 km2, Grassland 3.68 km2, Tree cover 1.18 km2, Bare 0.09 km2, Shrubland 0.01 km2, Built-up 0.01 km2
- Risk index: high 157.8 km2, medium 23.2 km2, low 1040.1 km2
- Rainfall: 494.3 mm in total, peak 78.4 mm on 2018-08-15

## Data used

| Variable | Dataset | Acquired | Source |
|---|---|---|---|
| rainfall | GPM IMERG daily precipitation (NASA POWER archive) | 2018-08-01, 2018-08-31 | AWS Open Data (nasa-power) |
| elevation | Copernicus DEM GLO-30 | static | AWS Open Data (copernicus-dem-30m) |
| permanent_water | JRC Global Surface Water occurrence v1.4 (1984-2021) | static | Google Cloud Storage (global-surface-water) |
| landcover | ESA WorldCover 10 m 2021 v200 | static | AWS Open Data (esa-worldcover) |
| flood_radar | Sentinel-1 GRD IW, VV polarisation | 2018-08-21, 2018-07-04 | AWS Open Data (sentinel-s1-l1c) |

The risk index uses assumed weights and ranks places within this study area only.

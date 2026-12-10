
"""
ML Lake bathymetry prediction
Using model and weights developed by Martinsen et al. (2023). Model trained on 211 lakes in Denmark.
Use environment.yaml for conda environment installation.

Code adapted from "Example notebook.ipynb" from the paper's Github repo
Changes:
    - Only predictions using their best model, no model assessment
    - Script generates the lake mask from supplied lake vector polygons
    - Instead of outputting the bathymetry as m above sea level, it subtracts from the DEM-derived 
        mean surface elevation to report the lake depth in meters
    - Loops over 23 10m DEMs downloaded from the Finland NLS API service.
        Each DEM is downloaded from a buffer around the lake equal to the square root of lake surface area.
        E.g. a 1 ha lake will have a 100m buffer to collect the DEM from
    - DEMs are cropped so that their dimensions are divisible by 16
    - It also samples by depth measurement points to add predicted depth for each point.
"""

#Load libraries, model definition and helper functions
import torch #Deep learning library
import rasterio as rio #Geographic raster handling
from rasterio.transform import Affine
from rasterio.features import rasterize
from model import UNet #Model definition
import numpy as np #Grid/array manipulation
import geopandas as gpd # for loading polygon to make mask
import pandas as pd
from pathlib import Path
import re

#Path to best model weights
MODEL = "model_weights/lake_models_buffer_100_weights_dem_32_epoch=337-step=4055.pt"

#Initilise model with weights
state_dict = torch.load(MODEL, map_location=torch.device('cpu'))

UNET = UNet(in_channels=1, out_channels=1, mask_channels=1, init_features=32)
UNET.load_state_dict(state_dict)

# Lake polygons
LAKES_PATH = "/home/northross/Documents/Thesis_Data/Aquatic-Veg-Class/gpkg/SurveyLakes.gpkg"
LAKES_LYR = "SurveyLakes_updated"
DEPTH_PATH = "/home/northross/Documents/Thesis_Data/InitialAnalysis/PlantTrack_copy_analysis.gpkg"
DEPTH_LYR = "depth_measurement_lakes"

### 
# Function to crop the DEMs to multiples of 16 so they work with the model
def center_crop_to_multiple(arr, profile, m=16):
    """Center-crop a 2D array to multiples of m and return (cropped, new_profile)."""
    h, w = arr.shape
    dh, dw = h % m, w % m
    top, left = dh // 2, dw // 2
    cropped = arr[top:h - (dh - top), left:w - (dw - left)]

    new_profile = profile.copy()
    new_profile.update(
        height=cropped.shape[0],
        width=cropped.shape[1],
        transform=profile["transform"] * Affine.translation(left, top),
    )
    return cropped, new_profile


#####
#Define utility functions for pre-preprocessing and prediction

#Scale data range to -1 to 1
#Min-max values are min-max elevations in dataset
def dem_scale(dem, min_val=134, max_val=401):
    zero_one = (dem - min_val)/(max_val - min_val)
    minus_one = (zero_one*2)-1
    
    return(minus_one)

#Scale range back to original (from -1 to 1)
def dem_inv_scale(dem_scale, min_val=134, max_val=401):
    zero_one = (dem_scale + 1)/2
    orig_scale = zero_one*(max_val - min_val) + min_val
    
    return(orig_scale)

#Function for prediction of lake bathymetry
def predict_unet(dem, mask, model):
    
    scaled = dem_scale(dem)
    
    target_tensor = torch.from_numpy(scaled).unsqueeze(0)
    mask_tensor = torch.from_numpy(mask).unsqueeze(0)

    input_tensor = target_tensor * (1-mask_tensor)

    model.eval()
    with torch.no_grad():
        xhat_tensor = model(input_tensor.unsqueeze(0), mask_tensor.unsqueeze(0))
        
    xhat_np = xhat_tensor.squeeze().numpy()
    xhat_np_orig_scale = dem_inv_scale(xhat_np)
    
    return(xhat_np_orig_scale)

# Function to create a lake mask from the DEM profile and polygon
def get_mask(profile, polygons, lakeID):
    # Filter to current lake
    lake_outline = polygons[polygons['lakeID'] == lakeID]

    # Rasterization requires geometries in the raster's coordinate system
    if lake_outline.crs != profile['crs']:
        lake_outline = lake_outline.to_crs(profile['crs'])

    mask = rasterize(
        ((geom, 1) for geom in lake_outline.geometry if geom is not None and not geom.is_empty),
        out_shape=(profile['height'], profile['width']),
        transform=profile['transform'],
        fill=0,
        dtype="uint8",
    )
    return mask

def sample_depth(depth_path, points, lakeID):
    lakepoints = points[points['lake_fid'] == lakeID].copy()  # .copy() avoids SettingWithCopyWarning

    with rio.open(depth_path) as src:
        # Reproject only for sampling; lakepoints keeps its original CRS
        pts = lakepoints.geometry.to_crs(src.crs)
        coords = list(zip(pts.x, pts.y))
        vals = np.array([v[0] for v in src.sample(coords)], dtype="float32")
        vals[vals == src.nodata] = np.nan

    lakepoints['predicted_depth_m'] = vals
    return lakepoints

###
# Main function to read DEM, get lake mask, predict bathymetry, and save output
def predict_lake(dem_path, polygons, lakename, lakeID):
    # Read raster
    with rio.open(dem_path) as src:
        lake = src.read(1).astype("float32")
        profile = src.profile

    # Crop DEM, then build the lake mask on the cropped grid
    lake, profile = center_crop_to_multiple(lake, profile)
    mask = get_mask(profile, polygons, lakeID).astype("float32")

    # Do prediction
    predicted = predict_unet(lake, mask, UNET)

    # Water surface elevation = mean DEM value inside the lake polygon
    surface_mean = lake[mask == 1].mean()

    # Elevation -> depth, then nodata outside the lake
    depth = (predicted - surface_mean) * -1
    nodata_val = -9999
    depth[mask == 0] = nodata_val
    profile.update(nodata=nodata_val, dtype="float32")

    # Write to disk
    out_path = Path("predicted-dems") / f"{lakename}_depth.tif"
    out_path.parent.mkdir(exist_ok=True)
    with rio.open(out_path, "w", **profile) as dst:
        dst.write(depth.astype("float32"), 1)

    return out_path


# Read lake outline and depth data
polygons = gpd.read_file(LAKES_PATH, layer=LAKES_LYR)
points = gpd.read_file(DEPTH_PATH, layer=DEPTH_LYR)

# Iterate over lake DEMs and make predictions
dems_folder = Path("lake-dems")
dem_tifs = list(dems_folder.glob("*.tif"))

points_list = []

for dem in dem_tifs:
    # Get lakename and ID
    lakename = dem.stem.removeprefix("cropped_")
    lakeID = int(re.findall(r'-?\d*\.?\d+', lakename)[0])
    print(lakename)

    # Predict depth for lake and write to disk
    depth_path = predict_lake(dem, polygons, lakename, lakeID)

    # Sample predicted depth from the depth points and add to list
    points_list.append(sample_depth(depth_path, points, lakeID))


# Concat all lake points and write to disk
sampled_points = pd.concat(points_list)
sampled_points.to_file('sampled_depth_points.gpkg')
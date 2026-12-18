# Aquatic Veg Class
R scripts to classify multispectral images by vegetation class for my Master's thesis.

# Image processing scripts
1. `Pre-processing.Rmd`
   - Merge images before georeferencing
2. `VegCoverage.Rmd`
   - Get vegetation indices
   - Summarize fractional veg coverage (FVC) over 10m grid
   - Classify using vegetation class polygons
3. `regression-bathymetry.Rmd`
   - Bayesian regression to infer slope and intercept of each lake from a linear relationship between distance-to-shore $d$ and measured depth $z$ using field depth points
   - Compares four models 
   - Generates predicted littoral zone polygon and assigns predicted $z$ values to each grid cell
4. `CoverageAssessment.Rmd`
   - Sample cells from FVC grid
   - Generate images of these cells with grids for manual assessment
   - Preform Bayesian regression to find optimal paramter values and vegetation index

# Species Distribution Modelling scripts

Using HMSC. Coming soon
# Other analysis
## Machine-learning derived bathymetry
This ended up not producing useful results, but I included the scripts used in here anyways under the `ML-bathymetry` folder. I used the model from Martinsen et al. 2023 which was trained on Danish lakes, available on [GitHub](https://github.com/KennethTM/autoencoder-for-lake-bathymetry). Unfortunately, the estimates produced by this were much too deep and the relationship between predicted and my limited measured depth points was less clear than a simple linear distance-to-shore model, so I ended up going with that. Perhaps retraining the data on the few lakes in Northern Finland that have measured bathymetry would work better.

I did end up using the nearby DEMs buffered to the square of the lake area as an input in my bathymetry regression model, but it didn't have much of an effect.

## Manual ground control points
I saved the GCPs used to georeference my merged orthos to the NLS ortho image in the `manual_gcps` folder. 

# Vegetation Classes
::: {#tab:classes}
| **Class**           | **Subclass**            | **Code**                                                         | **Description**                |
| ------------------- | ----------------------- | ---------------------------------------------------------------- | ------------------------------ |
| Terrestrial         | Terrestrial             | Tt                                                               | Dry land area outside the lake |
| Sparganium          | Sparganium              | Spg                                                              | At least four species          |
| Water lilies        | Nuphar                  | Nu                                                               | _Nuphar lutea, Nuphar pumila_  |
||Nymphaea            | Ny                      | _Nymphaea alba_ was found in a few lakes in the south            |
| Menyanthes          | Menyanthes              | Mt                                                               | _Menyanthes trifoliata_        |
| Sedges              | Carex rostrata          | Cr                                                               | _Carex rostrata_               |
|| Carex aquitalis    | Ca                      | _Carex aquitalis_                                               |
|| Carex lasiocarpa    | Cl                      | _Carex lasiocarpa_                                               |
|| Carex utriculata    | Cu                      | _Carex utriculata_                                               |
|| Eriophorum          | Cea                     | _Eriophorum angustifolium_                                       |
| Equisetum           | Equisetum               | Ef                                                               | _Equisetum fluvitale_          |
| Grasses             | Phragmites              | Pa                                                               | _Phragmites australis_         |
| Other plants        | Potamogeton perfoliatus | Opp                                                              | _Potamogeton perfoliatus_      |
|| Potamogeton alpinus | Opa                     | _Potamogeton alpinus_                                            |
|| Ranunculus          | Ora                     | _Ranunculus schmalhausenii_                                      |
|| Juncus              | Ojs                     | _Juncus filiformis_                                              |
|| Lysimachia          | Olt                     | _Lysimachia thyrsiflora_                                         |
|| Hippuris            | Ohv                     | _Hippuris vulgaris_                                              |
|| Moss mats           | Omm                     | Floating mats of Sphagnum or brown mosses

  : Vegetation classes used for image classification.
:::


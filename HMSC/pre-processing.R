# Pre-processing data for HMSC

# Main data source
df <- read.csv("HMSC/cov_by_lake.csv")

# 1. Get YData by removing covariates
covars <- c(
  "nimi",
  "groupID", 
  "meanCov", 
  "meanDepth", 
  "slope",
  "count", 
  "X", "Y",
  "area_m2",
  "korkeus_m",
  "Humic.level",
  "Lake.type.guess")

YData <- df[,!names(df) %in% covars]
# Also drop terrestrial, total aquatic and unknown classes
YData <- YData[, !names(YData) %in% c("Tt", "aVeg", "unknown")]

# 2. lake-level covariates
# (todo) get air temp, precip, ice cover
envData <- df[,names(df) %in% covars]

# 3. Species trait data
# Assign floating-emergent-submerged data from the Yang et al. 2023 data
traitData <- read.csv("HMSC/EFS-Traits_Yang2026.csv")

# Future - also get leaf area from TRY database or Jack or Pauli's measurements

# 4. Taxonomy
# What's the best way to download taxonomy for these? 
# Is there some Kew gardens or Catalogue of Life API?
# Should go up to Phylum (Tracheophyta).

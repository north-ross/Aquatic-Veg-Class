# Pre-processing data for HMSC

# Main data source
df <- read.csv("HMSC/data_input/cov_by_lake.csv", row.names = 1)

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

write.csv(YData, "HMSC/data_processed/YData.csv")
# 2. lake-level covariates
# (todo) get air temp, precip, ice cover
envData <- df[,names(df) %in% covars]
write.csv(envData, "HMSC/data_processed/envData.csv")

# 3. Species trait data
# Assign floating-emergent-submerged data from the Yang et al. 2023 data
traitData <- read.csv("HMSC/data_input/EFS-Traits_Yang2026.csv")

# Future - also get leaf area from TRY database or Jack or Pauli's measurements
write.csv(traitData, "HMSC/data_processed/traitData.csv")

# 4. Taxonomy
library(dplyr)
library(rgbif)

# Get species names from trait data csv
names_df <- traitData %>%
  transmute(Code,
            scientificName = Species,
            kingdom = "Plantae")

# Match with GBIF record with rgbif
matched <- name_backbone_checklist(
  select(names_df, scientificName, kingdom)
)
# Reorganize
taxonomy <- left_join(matched, names_df, by=join_by(verbatim_name == scientificName)) %>%
  select(Code, verbatim_name, matchType,
         any_of(c("status", "phylum", "class", "order", "family", "genus")))

# Export
write.csv(taxonomy, "HMSC/data_processed/taxonomy.csv")

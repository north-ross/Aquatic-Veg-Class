library(ape)

# Taxonomy tree
tax <- taxonomy %>% mutate(across(c(class, order, family, genus, Code), factor))
tree <- as.phylo(~class/order/family/genus/Code, data = tax, collapse = FALSE)
tree$edge.length <- rep(1, nrow(tree$edge))
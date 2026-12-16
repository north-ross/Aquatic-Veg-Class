// Hierarchical linear depth ~ distance-to-shore model, one slope m per lake
// This one builds on model 3 by measuring the mean slope of the DEM area around
// the lake and using this as the prior value for m.

data {
  int<lower=1> N;                       // number of depth points
  int<lower=1> J;                       // number of lakes
  array[N] int<lower=1, upper=J> lake;  // lake index (1..J) for each point
  vector<lower=0>[N] d;                 // observed distance to shore (m)
  vector<lower=0>[N] z;                 // measured depth (m)
  vector<lower=0>[J] b_scale;           // prior SD of the shoreline intercept, per lake
  real<lower=0> sigma_d;                // GNSS distance error (m), ~2.5
  real<lower=0> sigma_z;                // depth measurement SE (m), ~0.2
  
  
  vector<lower=0, upper=1>[J] m_land;   // mean slope of the nearby area, per lake
  vector<lower=0>[J] sigma_m_land;      // sd of slope of the nearby area, per lake
}

parameters {
  real mu_log_m;                        // population mean of log(slope)
  real<lower=0> tau;                    // between-lake SD of log(slope)
  vector[J] m_raw;                      // non-centred lake offsets
  real<lower=0> sigma_proc;             // extra misfit: lake isn't really linear (m)
  vector<lower=0>[J] b;                 // depth at the apparent shoreline (intercept) (m)
  
  // parameters for land slope to lake slope relation
  real alpha_mland;
  real beta_mland;
  
}

transformed parameters {
  vector<lower=0>[J] m = exp(mu_log_m + tau * m_raw);   // slope per lake (m depth per m distance)
}

model {
  // Declarations first
  vector[N] m_i = m[lake];
  vector[N] m_land_i = m_land[lake];
  vector[N] sigma_m_land_i = sigma_m_land[lake];
  vector[N] sd_i = sqrt(square(sigma_z) + square(sigma_proc) + square(m_i * sigma_d));

  // Priors
  mu_log_m   ~ normal(-4.2, 1);
  tau        ~ normal(0, 1);            // half-normal because of lower=0
  m_raw      ~ std_normal();
  sigma_proc ~ normal(0, 0.3);          // half-normal
  b ~ normal(0, b_scale);               // half-normal

  // Likelihood (linear regressions)
  // first model the slope based on nearby area
  m_i ~ normal(alpha_mland + beta_mland * m_land_i, sigma_m_land_i);
  // Then model depth with intercept + slope * distance
  z ~ normal(b[lake] + m_i .* d, sd_i); 
}

generated quantities {
  real m_pop = exp(mu_log_m);                 // median slope across lakes
  vector[J] littoral_dist = (2.0 - b) ./ m;   // distance where depth reaches 2 m
  array[N] real z_rep;                        // posterior predictive dist, for checks
  vector[N] log_lik;
  {
    vector[N] mu_i = b[lake] + m[lake] .* d;
    vector[N] sd_i = sqrt(square(sigma_z) + square(sigma_proc) + square(m[lake] * sigma_d));
    for (n in 1:N) {
      z_rep[n]   = normal_rng(mu_i[n], sd_i[n]);
      log_lik[n] = normal_lpdf(z[n] | mu_i[n], sd_i[n]);
    }
  }
}

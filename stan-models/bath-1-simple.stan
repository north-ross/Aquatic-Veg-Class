// Very simple, no pooling model

data {
  int<lower=1> N;                       // number of depth points
  int<lower=1> J;                       // number of lakes
  array[N] int<lower=1, upper=J> lake;  // lake index (1..J) for each point
  vector<lower=0>[N] d;                 // observed distance to shore (m)
  vector<lower=0>[N] z;                 // measured depth (m)
  real<lower=0> sigma_d;                // GNSS distance error (m), ~2.5
  real<lower=0> sigma_z;                // depth measurement SE (m), ~0.2
}

parameters {
  vector[J] log_m;                  // independent log-slope per lake
  real<lower=0> sigma_proc;         // extra misfit error since lake isn't really linear (m)
}

transformed parameters {
  vector<lower=0>[J] m = exp(log_m);
}

model {
  vector[N] m_i  = m[lake];
  vector[N] sd_i = sqrt(square(sigma_z) + square(sigma_proc) + square(m_i * sigma_d));

  log_m      ~ normal(-4.2, 1.5);   // fixed prior
  sigma_proc ~ normal(0, 0.3);      // half-normal since lower=0

  z ~ normal(m_i .* d, sd_i);
}

generated quantities {
  vector[J] littoral_dist = 2.0 ./ m;
  array[N] real z_rep;
  vector[N] log_lik;
  {
    vector[N] mu_i = m[lake] .* d;
    vector[N] sd_i = sqrt(square(sigma_z) + square(sigma_proc) + square(m[lake] * sigma_d));
    for (n in 1:N) {
      z_rep[n]   = normal_rng(mu_i[n], sd_i[n]);
      log_lik[n] = normal_lpdf(z[n] | mu_i[n], sd_i[n]);
    }
  }
}

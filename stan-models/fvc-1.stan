
functions {
  // piecewise-linear cover curve at the bin midpoints
  vector cover_curve(vector x_mid, real a, real b) {
    int B = num_elements(x_mid);
    vector[B] f;
    for (k in 1:B)
      f[k] = fmin(1, fmax(0, (x_mid[k] - a) / (b - a)));
    return f;
  }
}
data {
  int<lower=1> N;                          // scored cells
  int<lower=1> L;                          // lakes (may include unscored lakes)
  int<lower=1> B;                          // histogram bins
  array[N] int<lower=1, upper=L> lake;
  array[N] int<lower=1> n_tot;             // dots scored (valid)
  array[N] int<lower=0> n_veg;             // dots on vegetation
  vector[B] x_mid;
  matrix[N, B] H;                          // rows sum to 1
}
parameters {
  real mu_a;
  real<lower=0> sigma_a;
  real mu_w;                               // log(b - a)
  real<lower=0> sigma_w;
  vector[L] z_a;
  vector[L] z_w;
  real<lower=0> phi;                       // beta-binomial precision
}
transformed parameters {
  vector[L] a = mu_a + sigma_a * z_a;
  vector[L] b = a + exp(mu_w + sigma_w * z_w);   // enforces b > a
}
model {
  mu_a    ~ normal(0.1, 0.1);
  sigma_a ~ normal(0, 0.1);
  mu_w    ~ normal(log(0.5), 0.5);
  sigma_w ~ normal(0, 0.3);
  z_a ~ std_normal();
  z_w ~ std_normal();
  phi ~ gamma(2, 0.05);

  for (i in 1:N) {
    real c = H[i] * cover_curve(x_mid, a[lake[i]], b[lake[i]]);
    c = fmin(fmax(c, 1e-3), 1 - 1e-3);
    n_veg[i] ~ beta_binomial(n_tot[i], c * phi, (1 - c) * phi);
  }
}
generated quantities {
  vector[N] c_hat;
  vector[N] log_lik;
  for (i in 1:N) {
    real c = H[i] * cover_curve(x_mid, a[lake[i]], b[lake[i]]);
    c = fmin(fmax(c, 1e-3), 1 - 1e-3);
    c_hat[i]   = c;
    log_lik[i] = beta_binomial_lpmf(n_veg[i] | n_tot[i], c * phi, (1 - c) * phi);
  }
}
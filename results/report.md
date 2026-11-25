# Results

Champions evaluated on 64 unseen worlds per scenario, T = 500 ticks. Mean ± s.e. across seeds.

![training](training_curves.png)

![fitness](ood_fitness.png)

![survival](ood_survival.png)

![learning](learning.png)


## Fitness

| Architecture | Params | In-distribution | Novel food types | Ice age | Toxic & sparse | Frequent reversals | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.891 ± 0.011 | 0.944 ± 0.014 | 0.873 ± 0.012 | 0.736 ± 0.014 | 0.994 ± 0.011 | 0.956 ± 0.008 | 0.685 ± 0.006 |
| Point-neuron MLP | 2283 | 0.927 ± 0.007 | 1.035 ± 0.008 | 0.935 ± 0.015 | 0.699 ± 0.022 | 1.044 ± 0.011 | 1.012 ± 0.015 | 0.669 ± 0.014 |
| Pyramidal (BAC gating) | 1331 | 0.863 ± 0.006 | 0.924 ± 0.004 | 0.843 ± 0.005 | 0.752 ± 0.017 | 0.969 ± 0.013 | 0.935 ± 0.017 | 0.666 ± 0.004 |
| GRU (recurrent) | 2883 | 0.951 ± 0.017 | 0.989 ± 0.005 | 0.924 ± 0.025 | 0.695 ± 0.017 | 1.090 ± 0.022 | 0.997 ± 0.021 | 0.663 ± 0.014 |
| Pyramidal (additive ablation) | 1331 | 0.927 ± 0.020 | 0.974 ± 0.039 | 0.909 ± 0.041 | 0.727 ± 0.014 | 1.032 ± 0.023 | 0.960 ± 0.022 | 0.677 ± 0.008 |
| Point-neuron MLP + Hebbian | 2452 | 0.912 ± 0.011 | 0.954 ± 0.010 | 0.910 ± 0.024 | 0.745 ± 0.022 | 1.024 ± 0.015 | 0.971 ± 0.017 | 0.668 ± 0.011 |
| Point-neuron MLP (size-matched) | 1395 | 0.938 ± 0.014 | 0.979 ± 0.009 | 0.939 ± 0.031 | 0.720 ± 0.018 | 1.061 ± 0.010 | 0.989 ± 0.012 | 0.663 ± 0.006 |

## Survival rate

| Architecture | Params | In-distribution | Novel food types | Ice age | Toxic & sparse | Frequent reversals | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.256 ± 0.016 | 0.291 ± 0.006 | 0.138 ± 0.009 | 0.034 ± 0.019 | 0.412 ± 0.022 | 0.303 ± 0.023 | 0.003 ± 0.003 |
| Point-neuron MLP | 2283 | 0.231 ± 0.019 | 0.366 ± 0.014 | 0.116 ± 0.012 | 0.009 ± 0.006 | 0.397 ± 0.018 | 0.269 ± 0.021 | 0.003 ± 0.003 |
| Pyramidal (BAC gating) | 1331 | 0.266 ± 0.021 | 0.297 ± 0.022 | 0.106 ± 0.019 | 0.019 ± 0.006 | 0.378 ± 0.018 | 0.263 ± 0.022 | 0.000 ± 0.000 |
| GRU (recurrent) | 2883 | 0.272 ± 0.011 | 0.287 ± 0.019 | 0.116 ± 0.012 | 0.000 ± 0.000 | 0.447 ± 0.017 | 0.250 ± 0.021 | 0.000 ± 0.000 |
| Pyramidal (additive ablation) | 1331 | 0.266 ± 0.016 | 0.291 ± 0.034 | 0.125 ± 0.020 | 0.009 ± 0.004 | 0.416 ± 0.018 | 0.234 ± 0.013 | 0.000 ± 0.000 |
| Point-neuron MLP + Hebbian | 2452 | 0.212 ± 0.009 | 0.222 ± 0.011 | 0.116 ± 0.027 | 0.041 ± 0.019 | 0.372 ± 0.022 | 0.200 ± 0.008 | 0.003 ± 0.003 |
| Point-neuron MLP (size-matched) | 1395 | 0.247 ± 0.039 | 0.300 ± 0.024 | 0.128 ± 0.040 | 0.016 ± 0.009 | 0.384 ± 0.035 | 0.237 ± 0.009 | 0.000 ± 0.000 |

## Survival at T/2 (initial)

| Architecture | Params | In-distribution | Novel food types | Ice age | Toxic & sparse | Frequent reversals | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.794 ± 0.019 | 0.859 ± 0.014 | 0.887 ± 0.024 | 0.856 ± 0.006 | 0.863 ± 0.011 | 0.881 ± 0.014 | 0.903 ± 0.011 |
| Point-neuron MLP | 2283 | 0.825 ± 0.008 | 0.897 ± 0.011 | 0.884 ± 0.012 | 0.859 ± 0.025 | 0.906 ± 0.005 | 0.931 ± 0.008 | 0.887 ± 0.035 |
| Pyramidal (BAC gating) | 1331 | 0.766 ± 0.016 | 0.850 ± 0.025 | 0.894 ± 0.011 | 0.859 ± 0.013 | 0.872 ± 0.019 | 0.887 ± 0.011 | 0.894 ± 0.019 |
| GRU (recurrent) | 2883 | 0.828 ± 0.013 | 0.903 ± 0.009 | 0.878 ± 0.009 | 0.878 ± 0.025 | 0.919 ± 0.008 | 0.916 ± 0.008 | 0.866 ± 0.024 |
| Pyramidal (additive ablation) | 1331 | 0.831 ± 0.017 | 0.884 ± 0.006 | 0.909 ± 0.021 | 0.897 ± 0.017 | 0.894 ± 0.013 | 0.906 ± 0.009 | 0.934 ± 0.009 |
| Point-neuron MLP + Hebbian | 2452 | 0.806 ± 0.004 | 0.894 ± 0.010 | 0.900 ± 0.023 | 0.900 ± 0.018 | 0.891 ± 0.013 | 0.909 ± 0.012 | 0.881 ± 0.008 |
| Point-neuron MLP (size-matched) | 1395 | 0.866 ± 0.012 | 0.909 ± 0.006 | 0.894 ± 0.019 | 0.912 ± 0.018 | 0.903 ± 0.010 | 0.931 ± 0.008 | 0.903 ± 0.008 |

## Toxic share of meals (lower is better)

| Architecture | Params | In-distribution | Novel food types | Ice age | Toxic & sparse | Frequent reversals | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.516 ± 0.007 | 0.504 ± 0.004 | 0.496 ± 0.005 | 0.782 ± 0.011 | 0.482 ± 0.007 | 0.508 ± 0.009 | 0.741 ± 0.008 |
| Point-neuron MLP | 2283 | 0.520 ± 0.004 | 0.484 ± 0.003 | 0.503 ± 0.004 | 0.751 ± 0.004 | 0.496 ± 0.006 | 0.502 ± 0.007 | 0.740 ± 0.009 |
| Pyramidal (BAC gating) | 1331 | 0.522 ± 0.009 | 0.504 ± 0.011 | 0.491 ± 0.010 | 0.758 ± 0.012 | 0.498 ± 0.007 | 0.518 ± 0.006 | 0.767 ± 0.010 |
| GRU (recurrent) | 2883 | 0.510 ± 0.006 | 0.505 ± 0.005 | 0.516 ± 0.005 | 0.757 ± 0.006 | 0.485 ± 0.008 | 0.502 ± 0.007 | 0.744 ± 0.008 |
| Pyramidal (additive ablation) | 1331 | 0.504 ± 0.006 | 0.521 ± 0.018 | 0.508 ± 0.011 | 0.771 ± 0.015 | 0.482 ± 0.005 | 0.523 ± 0.005 | 0.757 ± 0.008 |
| Point-neuron MLP + Hebbian | 2452 | 0.498 ± 0.006 | 0.515 ± 0.007 | 0.500 ± 0.006 | 0.766 ± 0.005 | 0.482 ± 0.011 | 0.502 ± 0.007 | 0.755 ± 0.007 |
| Point-neuron MLP (size-matched) | 1395 | 0.522 ± 0.008 | 0.497 ± 0.004 | 0.508 ± 0.012 | 0.765 ± 0.011 | 0.480 ± 0.009 | 0.506 ± 0.006 | 0.744 ± 0.003 |

## In-life learning gain: 1 − toxic share (meal 7+) / (meals 1–3), higher is better

| Architecture | Params | In-distribution | Novel food types | Ice age | Toxic & sparse | Frequent reversals | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | +0.05 ± 0.02 | -0.07 ± 0.03 | -0.07 ± 0.05 | -0.08 ± 0.05 | -0.01 ± 0.06 | +0.08 ± 0.03 | +0.11 ± 0.19 |
| Point-neuron MLP | 2283 | +0.10 ± 0.02 | -0.04 ± 0.03 | -0.02 ± 0.03 | -0.05 ± 0.07 | -0.06 ± 0.03 | +0.06 ± 0.02 | +0.04 ± 0.02 |
| Pyramidal (BAC gating) | 1331 | +0.13 ± 0.03 | -0.07 ± 0.02 | -0.02 ± 0.04 | -0.08 ± 0.05 | -0.02 ± 0.04 | +0.03 ± 0.04 | -0.14 ± 0.10 |
| GRU (recurrent) | 2883 | +0.08 ± 0.03 | -0.06 ± 0.04 | +0.02 ± 0.01 | -0.08 ± 0.02 | -0.01 ± 0.03 | +0.03 ± 0.01 | -0.05 ± 0.02 |
| Pyramidal (additive ablation) | 1331 | +0.09 ± 0.04 | -0.01 ± 0.02 | -0.01 ± 0.05 | -0.00 ± 0.03 | -0.03 ± 0.02 | +0.03 ± 0.03 | +0.06 ± 0.04 |
| Point-neuron MLP + Hebbian | 2452 | +0.04 ± 0.03 | +0.00 ± 0.02 | +0.04 ± 0.01 | -0.04 ± 0.05 | -0.03 ± 0.05 | +0.01 ± 0.02 | -0.05 ± 0.08 |
| Point-neuron MLP (size-matched) | 1395 | +0.05 ± 0.03 | -0.01 ± 0.05 | +0.02 ± 0.03 | -0.01 ± 0.06 | -0.02 ± 0.03 | +0.00 ± 0.06 | +0.09 ± 0.02 |

## Recovery after a value change: 1 − toxic share (75+ ticks) / (first 50 ticks)

| Architecture | Params | In-distribution | Novel food types | Ice age | Toxic & sparse | Frequent reversals | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | +0.05 ± 0.03 | -0.01 ± 0.04 | -0.06 ± 0.03 | -0.13 ± 0.06 | -0.04 ± 0.06 | +0.04 ± 0.04 | +0.02 ± 0.04 |
| Point-neuron MLP | 2283 | -0.00 ± 0.02 | -0.00 ± 0.02 | -0.05 ± 0.02 | -0.06 ± 0.03 | +0.02 ± 0.02 | +0.02 ± 0.04 | +0.03 ± 0.03 |
| Pyramidal (BAC gating) | 1331 | +0.02 ± 0.03 | -0.03 ± 0.03 | -0.02 ± 0.02 | -0.03 ± 0.04 | +0.01 ± 0.04 | +0.06 ± 0.02 | -0.02 ± 0.05 |
| GRU (recurrent) | 2883 | +0.06 ± 0.02 | -0.02 ± 0.01 | +0.00 ± 0.02 | -0.04 ± 0.04 | -0.02 ± 0.03 | -0.00 ± 0.02 | -0.05 ± 0.03 |
| Pyramidal (additive ablation) | 1331 | -0.01 ± 0.03 | -0.04 ± 0.04 | +0.02 ± 0.06 | -0.09 ± 0.02 | -0.00 ± 0.04 | +0.04 ± 0.04 | +0.04 ± 0.03 |
| Point-neuron MLP + Hebbian | 2452 | +0.00 ± 0.05 | -0.02 ± 0.04 | +0.08 ± 0.02 | -0.09 ± 0.03 | -0.03 ± 0.03 | +0.01 ± 0.02 | -0.07 ± 0.03 |
| Point-neuron MLP (size-matched) | 1395 | +0.03 ± 0.03 | +0.03 ± 0.04 | -0.02 ± 0.05 | -0.03 ± 0.02 | +0.00 ± 0.03 | -0.02 ± 0.03 | +0.01 ± 0.03 |

## Parameter efficiency (mean OOD fitness per 1k params)

| Architecture | Params | Mean OOD fitness | Fitness / kparam |
|---|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.865 | 0.579 |
| Point-neuron MLP | 2283 | 0.899 | 0.394 |
| Pyramidal (BAC gating) | 1331 | 0.848 | 0.637 |
| GRU (recurrent) | 2883 | 0.893 | 0.310 |
| Pyramidal (additive ablation) | 1331 | 0.880 | 0.661 |
| Point-neuron MLP + Hebbian | 2452 | 0.879 | 0.358 |
| Point-neuron MLP (size-matched) | 1395 | 0.892 | 0.639 |

## 2×2: neuron model × plasticity

Food values are re-drawn every life, so a brain that does not learn eats toxic food ~50% of the time at every meal. A falling toxic share across meals is learning from experience within the life.

| Neuron | Plasticity | Params | Toxic share: meals 1–3 → 7+ | Learning gain | Novel foods: learning gain | In-dist. fitness | Mean OOD fitness |
|---|---|---:|---:|---:|---:|---:|---:|
| Point | fixed | 2283 | 0.56 → 0.50 | +0.10 ± 0.02 | -0.04 ± 0.03 | 0.927 ± 0.007 | 0.899 |
| Point | Hebbian | 2452 | 0.51 → 0.49 | +0.04 ± 0.03 | +0.00 ± 0.02 | 0.912 ± 0.011 | 0.879 |
| Pyramidal | fixed | 1331 | 0.56 → 0.50 | +0.13 ± 0.03 | -0.07 ± 0.02 | 0.863 ± 0.006 | 0.848 |
| Pyramidal | Hebbian | 1492 | 0.53 → 0.50 | +0.05 ± 0.02 | -0.07 ± 0.03 | 0.891 ± 0.011 | 0.865 |

## Plasticity lesion (alpha = 0 at test, all other weights unchanged)

If the evolved brain relies on its Hebbian synapses, removing them should cost fitness and learning gain. Δ = lesioned − intact, paired by seed.

| Architecture | Scenario | Fitness intact → lesioned | Δ fitness | Learning gain intact → lesioned |
|---|---|---:|---:|---:|
| Pyramidal + Hebbian | In-distribution | 0.891 → 0.867 | -0.023 ± 0.017 | +0.05 → +0.06 |
| Pyramidal + Hebbian | Novel food types | 0.944 → 0.910 | -0.034 ± 0.025 | -0.07 → -0.00 |
| Pyramidal + Hebbian | Frequent reversals | 0.994 → 0.955 | -0.040 ± 0.017 | -0.01 → +0.02 |
| Point-neuron MLP + Hebbian | In-distribution | 0.912 → 0.893 | -0.019 ± 0.014 | +0.04 → +0.02 |
| Point-neuron MLP + Hebbian | Novel food types | 0.954 → 0.937 | -0.017 ± 0.019 | +0.00 → -0.08 |
| Point-neuron MLP + Hebbian | Frequent reversals | 1.024 → 0.998 | -0.026 ± 0.014 | -0.03 → -0.06 |

## Size-matched control

| Architecture | Params | In-dist. fitness | Mean OOD fitness | Learning gain |
|---|---:|---:|---:|---:|
| Point-neuron MLP (size-matched) | 1395 | 0.938 ± 0.014 | 0.892 | +0.05 ± 0.03 |
| Pyramidal (BAC gating) | 1331 | 0.863 ± 0.006 | 0.848 | +0.13 ± 0.03 |
| Pyramidal (additive ablation) | 1331 | 0.927 ± 0.020 | 0.880 | +0.09 ± 0.04 |
| Pyramidal + Hebbian | 1492 | 0.891 ± 0.011 | 0.865 | +0.05 ± 0.02 |
| Point-neuron MLP | 2283 | 0.927 ± 0.007 | 0.899 | +0.10 ± 0.02 |

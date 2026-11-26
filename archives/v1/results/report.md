# Results

Champions evaluated on 64 unseen worlds per scenario, T = 500 ticks. Mean ± s.e. across seeds.

![training](training_curves.png)

![fitness](ood_fitness.png)

![survival](ood_survival.png)

![adaptation](adaptation.png)


## Fitness

| Architecture | Params | In-distribution | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1475 | 1.004 ± 0.002 | 0.620 ± 0.014 | 0.840 ± 0.017 | 0.988 ± 0.005 | 0.975 ± 0.026 | 0.960 ± 0.015 | 0.609 ± 0.008 |
| Point-neuron MLP | 2162 | 1.109 ± 0.018 | 0.711 ± 0.004 | 0.827 ± 0.021 | 1.068 ± 0.010 | 1.059 ± 0.019 | 0.989 ± 0.009 | 0.642 ± 0.005 |
| Pyramidal (BAC gating) | 1314 | 0.971 ± 0.010 | 0.631 ± 0.027 | 0.859 ± 0.028 | 0.996 ± 0.035 | 0.965 ± 0.013 | 0.956 ± 0.016 | 0.635 ± 0.006 |
| GRU (recurrent) | 2726 | 1.080 ± 0.040 | 0.694 ± 0.002 | 0.854 ± 0.022 | 1.048 ± 0.009 | 1.031 ± 0.018 | 0.980 ± 0.024 | 0.633 ± 0.009 |
| Pyramidal (additive ablation) | 1314 | 1.003 ± 0.034 | 0.627 ± 0.023 | 0.851 ± 0.012 | 1.014 ± 0.029 | 0.974 ± 0.019 | 0.953 ± 0.031 | 0.629 ± 0.001 |

## Survival rate

| Architecture | Params | In-distribution | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1475 | 0.609 ± 0.048 | 0.005 ± 0.005 | 0.401 ± 0.051 | 0.536 ± 0.036 | 0.521 ± 0.084 | 0.547 ± 0.009 | 0.010 ± 0.005 |
| Point-neuron MLP | 2162 | 0.651 ± 0.028 | 0.000 ± 0.000 | 0.224 ± 0.053 | 0.599 ± 0.023 | 0.552 ± 0.034 | 0.417 ± 0.065 | 0.005 ± 0.005 |
| Pyramidal (BAC gating) | 1314 | 0.495 ± 0.096 | 0.000 ± 0.000 | 0.432 ± 0.113 | 0.568 ± 0.045 | 0.495 ± 0.023 | 0.505 ± 0.045 | 0.026 ± 0.010 |
| GRU (recurrent) | 2726 | 0.635 ± 0.068 | 0.000 ± 0.000 | 0.266 ± 0.059 | 0.547 ± 0.018 | 0.542 ± 0.043 | 0.469 ± 0.056 | 0.000 ± 0.000 |
| Pyramidal (additive ablation) | 1314 | 0.672 ± 0.024 | 0.000 ± 0.000 | 0.380 ± 0.041 | 0.661 ± 0.050 | 0.536 ± 0.014 | 0.573 ± 0.023 | 0.021 ± 0.005 |

## Survival at T/2 (initial)

| Architecture | Params | In-distribution | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1475 | 0.812 ± 0.024 | 0.443 ± 0.038 | 0.797 ± 0.024 | 0.839 ± 0.019 | 0.823 ± 0.021 | 0.823 ± 0.014 | 0.750 ± 0.016 |
| Point-neuron MLP | 2162 | 0.875 ± 0.009 | 0.422 ± 0.033 | 0.859 ± 0.009 | 0.875 ± 0.016 | 0.870 ± 0.019 | 0.844 ± 0.016 | 0.698 ± 0.036 |
| Pyramidal (BAC gating) | 1314 | 0.818 ± 0.019 | 0.500 ± 0.065 | 0.828 ± 0.018 | 0.839 ± 0.014 | 0.802 ± 0.032 | 0.828 ± 0.024 | 0.776 ± 0.019 |
| GRU (recurrent) | 2726 | 0.849 ± 0.023 | 0.500 ± 0.024 | 0.870 ± 0.019 | 0.870 ± 0.019 | 0.849 ± 0.014 | 0.839 ± 0.034 | 0.740 ± 0.005 |
| Pyramidal (additive ablation) | 1314 | 0.823 ± 0.028 | 0.490 ± 0.021 | 0.812 ± 0.016 | 0.875 ± 0.018 | 0.839 ± 0.014 | 0.854 ± 0.032 | 0.786 ± 0.028 |

## Toxic share of meals (lower is better)

| Architecture | Params | In-distribution | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1475 | 0.483 ± 0.010 | 0.487 ± 0.015 | 0.750 ± 0.002 | 0.479 ± 0.016 | 0.489 ± 0.017 | 0.516 ± 0.010 | 0.764 ± 0.016 |
| Point-neuron MLP | 2162 | 0.489 ± 0.015 | 0.495 ± 0.007 | 0.758 ± 0.012 | 0.488 ± 0.010 | 0.512 ± 0.004 | 0.511 ± 0.008 | 0.739 ± 0.006 |
| Pyramidal (BAC gating) | 1314 | 0.510 ± 0.007 | 0.508 ± 0.014 | 0.734 ± 0.014 | 0.502 ± 0.015 | 0.507 ± 0.007 | 0.530 ± 0.008 | 0.739 ± 0.007 |
| GRU (recurrent) | 2726 | 0.478 ± 0.012 | 0.486 ± 0.007 | 0.774 ± 0.006 | 0.501 ± 0.006 | 0.508 ± 0.010 | 0.517 ± 0.011 | 0.753 ± 0.003 |
| Pyramidal (additive ablation) | 1314 | 0.492 ± 0.010 | 0.465 ± 0.017 | 0.748 ± 0.006 | 0.499 ± 0.010 | 0.512 ± 0.005 | 0.525 ± 0.005 | 0.773 ± 0.012 |

## Within-episode mistake reduction (higher is better)

| Architecture | Params | In-distribution | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1475 | -0.015 ± 0.085 | 0.107 ± 0.088 | 0.119 ± 0.041 | 0.039 ± 0.101 | 0.052 ± 0.046 | 0.102 ± 0.050 | 0.107 ± 0.009 |
| Point-neuron MLP | 2162 | 0.018 ± 0.042 | -0.135 ± 0.059 | -0.016 ± 0.006 | -0.040 ± 0.059 | 0.076 ± 0.021 | 0.079 ± 0.039 | 0.016 ± 0.020 |
| Pyramidal (BAC gating) | 1314 | 0.038 ± 0.058 | -0.170 ± 0.099 | 0.108 ± 0.023 | -0.054 ± 0.103 | 0.100 ± 0.028 | -0.036 ± 0.039 | 0.147 ± 0.037 |
| GRU (recurrent) | 2726 | 0.024 ± 0.036 | -0.322 ± 0.055 | 0.032 ± 0.025 | -0.167 ± 0.010 | -0.043 ± 0.071 | 0.059 ± 0.036 | -0.030 ± 0.062 |
| Pyramidal (additive ablation) | 1314 | -0.032 ± 0.061 | 0.027 ± 0.030 | 0.104 ± 0.023 | 0.050 ± 0.056 | 0.072 ± 0.054 | 0.074 ± 0.037 | 0.055 ± 0.030 |

## Parameter efficiency (mean OOD fitness per 1k params)

| Architecture | Params | Mean OOD fitness | Fitness / kparam |
|---|---:|---:|---:|
| Pyramidal + Hebbian | 1475 | 0.832 | 0.564 |
| Point-neuron MLP | 2162 | 0.883 | 0.408 |
| Pyramidal (BAC gating) | 1314 | 0.840 | 0.640 |
| GRU (recurrent) | 2726 | 0.873 | 0.320 |
| Pyramidal (additive ablation) | 1314 | 0.841 | 0.640 |

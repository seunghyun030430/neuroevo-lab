# Results

Champions evaluated on 64 unseen worlds per scenario, T = 500 ticks. Mean ± s.e. across seeds.

![training](training_curves.png)

![fitness](ood_fitness.png)

![survival](ood_survival.png)

![adaptation](adaptation.png)


## Fitness

| Architecture | Params | In-distribution | Reversed start | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.975 ± 0.008 | 0.770 ± 0.013 | 0.783 ± 0.030 | 0.708 ± 0.020 | 0.887 ± 0.017 | 0.939 ± 0.007 | 0.856 ± 0.007 | 0.640 ± 0.002 |
| Point-neuron MLP | 2283 | 1.030 ± 0.020 | 0.630 ± 0.011 | 0.791 ± 0.011 | 0.655 ± 0.028 | 0.949 ± 0.012 | 0.927 ± 0.017 | 0.831 ± 0.003 | 0.598 ± 0.018 |
| Pyramidal (BAC gating) | 1331 | 0.942 ± 0.022 | 0.644 ± 0.057 | 0.740 ± 0.017 | 0.670 ± 0.013 | 0.894 ± 0.026 | 0.898 ± 0.040 | 0.842 ± 0.005 | 0.647 ± 0.009 |
| GRU (recurrent) | 2883 | 1.006 ± 0.016 | 0.734 ± 0.101 | 0.756 ± 0.017 | 0.668 ± 0.026 | 0.917 ± 0.017 | 0.933 ± 0.010 | 0.840 ± 0.008 | 0.589 ± 0.012 |
| Pyramidal (additive ablation) | 1331 | 0.990 ± 0.029 | 0.759 ± 0.011 | 0.821 ± 0.028 | 0.699 ± 0.032 | 0.924 ± 0.021 | 0.934 ± 0.027 | 0.866 ± 0.020 | 0.648 ± 0.026 |
| Point-neuron MLP + Hebbian | 2452 | 0.970 ± 0.005 | 0.593 ± 0.050 | 0.783 ± 0.004 | 0.663 ± 0.010 | 0.894 ± 0.028 | 0.941 ± 0.013 | 0.828 ± 0.010 | 0.603 ± 0.018 |

## Survival rate

| Architecture | Params | In-distribution | Reversed start | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.375 ± 0.018 | 0.104 ± 0.010 | 0.104 ± 0.005 | 0.042 ± 0.010 | 0.292 ± 0.032 | 0.333 ± 0.021 | 0.234 ± 0.016 | 0.000 ± 0.000 |
| Point-neuron MLP | 2283 | 0.391 ± 0.033 | 0.016 ± 0.009 | 0.089 ± 0.019 | 0.021 ± 0.014 | 0.302 ± 0.051 | 0.245 ± 0.036 | 0.172 ± 0.000 | 0.000 ± 0.000 |
| Pyramidal (BAC gating) | 1331 | 0.339 ± 0.029 | 0.042 ± 0.023 | 0.094 ± 0.009 | 0.010 ± 0.005 | 0.286 ± 0.079 | 0.245 ± 0.052 | 0.271 ± 0.029 | 0.010 ± 0.005 |
| GRU (recurrent) | 2883 | 0.328 ± 0.048 | 0.094 ± 0.065 | 0.068 ± 0.019 | 0.016 ± 0.009 | 0.271 ± 0.036 | 0.266 ± 0.027 | 0.167 ± 0.021 | 0.000 ± 0.000 |
| Pyramidal (additive ablation) | 1331 | 0.375 ± 0.045 | 0.057 ± 0.014 | 0.109 ± 0.031 | 0.031 ± 0.024 | 0.260 ± 0.005 | 0.297 ± 0.048 | 0.234 ± 0.018 | 0.000 ± 0.000 |
| Point-neuron MLP + Hebbian | 2452 | 0.365 ± 0.014 | 0.005 ± 0.005 | 0.089 ± 0.005 | 0.016 ± 0.009 | 0.229 ± 0.057 | 0.266 ± 0.024 | 0.193 ± 0.014 | 0.000 ± 0.000 |

## Survival at T/2 (initial)

| Architecture | Params | In-distribution | Reversed start | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.927 ± 0.005 | 0.734 ± 0.036 | 0.833 ± 0.019 | 0.823 ± 0.023 | 0.854 ± 0.014 | 0.880 ± 0.019 | 0.833 ± 0.014 | 0.781 ± 0.016 |
| Point-neuron MLP | 2283 | 0.901 ± 0.014 | 0.708 ± 0.014 | 0.661 ± 0.010 | 0.781 ± 0.045 | 0.901 ± 0.014 | 0.865 ± 0.005 | 0.797 ± 0.016 | 0.646 ± 0.055 |
| Pyramidal (BAC gating) | 1331 | 0.833 ± 0.036 | 0.630 ± 0.072 | 0.688 ± 0.068 | 0.776 ± 0.023 | 0.807 ± 0.032 | 0.812 ± 0.063 | 0.771 ± 0.010 | 0.807 ± 0.014 |
| GRU (recurrent) | 2883 | 0.870 ± 0.036 | 0.750 ± 0.098 | 0.672 ± 0.059 | 0.781 ± 0.041 | 0.854 ± 0.046 | 0.854 ± 0.054 | 0.781 ± 0.041 | 0.635 ± 0.065 |
| Pyramidal (additive ablation) | 1331 | 0.901 ± 0.029 | 0.802 ± 0.043 | 0.849 ± 0.023 | 0.812 ± 0.039 | 0.849 ± 0.034 | 0.901 ± 0.028 | 0.797 ± 0.024 | 0.823 ± 0.046 |
| Point-neuron MLP + Hebbian | 2452 | 0.839 ± 0.036 | 0.625 ± 0.125 | 0.677 ± 0.043 | 0.807 ± 0.014 | 0.833 ± 0.042 | 0.839 ± 0.045 | 0.750 ± 0.056 | 0.698 ± 0.058 |

## Toxic share of meals (lower is better)

| Architecture | Params | In-distribution | Reversed start | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.454 ± 0.008 | 0.635 ± 0.015 | 0.508 ± 0.007 | 0.757 ± 0.010 | 0.501 ± 0.013 | 0.476 ± 0.005 | 0.484 ± 0.016 | 0.795 ± 0.011 |
| Point-neuron MLP | 2283 | 0.376 ± 0.028 | 0.788 ± 0.033 | 0.486 ± 0.010 | 0.774 ± 0.012 | 0.493 ± 0.006 | 0.485 ± 0.011 | 0.498 ± 0.014 | 0.757 ± 0.015 |
| Pyramidal (BAC gating) | 1331 | 0.439 ± 0.009 | 0.725 ± 0.045 | 0.507 ± 0.012 | 0.764 ± 0.010 | 0.506 ± 0.011 | 0.493 ± 0.011 | 0.512 ± 0.011 | 0.779 ± 0.023 |
| GRU (recurrent) | 2883 | 0.414 ± 0.038 | 0.679 ± 0.074 | 0.524 ± 0.014 | 0.790 ± 0.012 | 0.506 ± 0.004 | 0.488 ± 0.024 | 0.492 ± 0.009 | 0.779 ± 0.012 |
| Pyramidal (additive ablation) | 1331 | 0.424 ± 0.021 | 0.664 ± 0.036 | 0.503 ± 0.011 | 0.767 ± 0.025 | 0.507 ± 0.002 | 0.493 ± 0.008 | 0.491 ± 0.011 | 0.777 ± 0.019 |
| Point-neuron MLP + Hebbian | 2452 | 0.398 ± 0.009 | 0.809 ± 0.012 | 0.471 ± 0.006 | 0.815 ± 0.011 | 0.493 ± 0.016 | 0.436 ± 0.005 | 0.477 ± 0.002 | 0.788 ± 0.022 |

## Within-episode mistake reduction (higher is better)

| Architecture | Params | In-distribution | Reversed start | Ice age | Toxic & sparse | Frequent reversals | Novel value mapping | Rugged terrain | Extreme combined |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | -0.105 ± 0.158 | -0.120 ± 0.087 | -0.094 ± 0.076 | 0.006 ± 0.046 | 0.069 ± 0.105 | 0.067 ± 0.036 | -0.124 ± 0.032 | -0.244 ± 0.088 |
| Point-neuron MLP | 2283 | 0.207 ± 0.110 | 0.017 ± 0.029 | 0.163 ± 0.031 | 0.057 ± 0.081 | 0.137 ± 0.064 | -0.097 ± 0.035 | 0.035 ± 0.075 | -0.037 ± 0.017 |
| Pyramidal (BAC gating) | 1331 | -0.020 ± 0.057 | -0.090 ± 0.008 | -0.039 ± 0.052 | 0.105 ± 0.037 | -0.031 ± 0.097 | -0.137 ± 0.071 | -0.087 ± 0.057 | -0.156 ± 0.049 |
| GRU (recurrent) | 2883 | 0.083 ± 0.118 | -0.020 ± 0.049 | 0.145 ± 0.045 | 0.096 ± 0.034 | 0.026 ± 0.105 | 0.018 ± 0.033 | -0.055 ± 0.094 | -0.035 ± 0.026 |
| Pyramidal (additive ablation) | 1331 | 0.038 ± 0.102 | -0.081 ± 0.008 | 0.095 ± 0.062 | -0.050 ± 0.062 | -0.010 ± 0.038 | -0.073 ± 0.051 | -0.099 ± 0.054 | -0.013 ± 0.026 |
| Point-neuron MLP + Hebbian | 2452 | 0.147 ± 0.071 | -0.022 ± 0.042 | 0.268 ± 0.028 | 0.009 ± 0.025 | 0.144 ± 0.033 | 0.141 ± 0.032 | 0.127 ± 0.029 | -0.039 ± 0.032 |

## Parameter efficiency (mean OOD fitness per 1k params)

| Architecture | Params | Mean OOD fitness | Fitness / kparam |
|---|---:|---:|---:|
| Pyramidal + Hebbian | 1492 | 0.802 | 0.538 |
| Point-neuron MLP | 2283 | 0.792 | 0.347 |
| Pyramidal (BAC gating) | 1331 | 0.782 | 0.587 |
| GRU (recurrent) | 2883 | 0.784 | 0.272 |
| Pyramidal (additive ablation) | 1331 | 0.815 | 0.613 |
| Point-neuron MLP + Hebbian | 2452 | 0.785 | 0.320 |

## 2×2: neuron model × plasticity

Reversed start = born against the prior mapping, no reversal: the clean probe of within-lifetime learning. Mistake reduction = 1 − (toxic share after 75 ticks) / (toxic share in the first 50 ticks).

| Neuron | Plasticity | Params | Reversed start: toxic share 0–50 → 75+ | Mistake reduction | Frequent reversals: mistake reduction | In-dist. fitness | Mean OOD fitness |
|---|---|---:|---:|---:|---:|---:|---:|
| Point | fixed | 2283 | 0.80 → 0.79 | +0.02 ± 0.03 | +0.14 ± 0.06 | 1.030 ± 0.020 | 0.792 |
| Point | Hebbian | 2452 | 0.80 → 0.81 | -0.02 ± 0.04 | +0.14 ± 0.03 | 0.970 ± 0.005 | 0.785 |
| Pyramidal | fixed | 1331 | 0.67 → 0.73 | -0.09 ± 0.01 | -0.03 ± 0.10 | 0.942 ± 0.022 | 0.782 |
| Pyramidal | Hebbian | 1492 | 0.58 → 0.64 | -0.12 ± 0.09 | +0.07 ± 0.11 | 0.975 ± 0.008 | 0.802 |

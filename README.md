# F1 Telemetry Segmentation with a Hidden Markov Model

This project uses Formula 1 telemetry data to automatically segment a lap into
latent driving states. The main script is [HMM.py](HMM.py). It downloads and
preprocesses FastF1 telemetry, engineers physically meaningful time-series
features, trains a Gaussian Hidden Markov Model, labels the learned states, and
generates plots for interpretation.

The project focus is not only to visualize telemetry, but to build an automated
time-series analysis pipeline. The model tries to detect standard driving
phases such as full power, braking, and traction, and also energy-management
behaviours such as lift and coast and super-clipping.

## Project Objective

The objective is to answer this question:

> Can a probabilistic time-series model automatically identify meaningful
> driving phases from multivariate Formula 1 telemetry?

In the dataset, the observable variables are telemetry channels such as speed,
throttle, brake, time, distance, and track coordinates. The driving state itself
is not directly observed. For example, the data does not contain a label saying
"braking", "traction", or "lift and coast". For this reason, the project treats
the driving state as a hidden, or latent, variable.

The Hidden Markov Model is a natural choice because driving phases are
sequential. A car usually remains in braking, traction, or full power for
several consecutive samples rather than switching randomly at every instant.

## Repository Structure

```text
.
|-- HMM.py                         Main project script
|-- f1_cache/                      FastF1 cache, created/used by the script
|-- fig/                           Generated figures
|-- presentation_script.md         Speaking script for the project presentation
|-- presentation_notes.md          Short bullet notes for the presentation
|-- guida.txt                      Short local environment note
`-- README.md                      This file
```

## How to Run

Create or activate a Python environment and install the required packages:

```bash
pip install fastf1 hmmlearn scikit-learn pandas numpy matplotlib seaborn umap-learn
```

Then run:

```bash
python HMM.py
```

The script will:

1. Load telemetry with FastF1.
2. Engineer features for the HMM.
3. Train a Gaussian Hidden Markov Model.
4. Automatically assign physical labels to the latent states.
5. Print a qualitative report.
6. Save plots in the `fig/` folder.

If `umap-learn` is not installed, the script falls back to PCA for the 2D
feature-space visualization.

## Current Configuration

The configuration is at the top of [HMM.py](HMM.py):

```python
DRIVER      = 'ANT'
YEAR        = 2026
GRAND_PRIX  = 'Australia'
SESSION     = 'Q'
N_STATES    = 7
N_LAPS      = 5
CACHE_DIR   = './f1_cache'
SMOOTH_WINDOW = 5
LAG_FEATURES  = True
```

These choices define the dataset and the modelling setup.

| Choice | Meaning | Why it is used |
| --- | --- | --- |
| `DRIVER = 'ANT'` | Andrea Kimi Antonelli's FastF1 driver code | Selects one driver's telemetry so the model studies one driving style consistently. |
| `YEAR = 2026` | Season | Matches the project focus on 2026-style energy management. |
| `GRAND_PRIX = 'Australia'` | Event | Selects the track/session used in the final presentation. |
| `SESSION = 'Q'` | Qualifying | Qualifying laps are cleaner because drivers push close to the limit and there is less race-traffic variability. |
| `N_STATES = 7` | Number of HMM latent states | Gives the model enough capacity to separate standard phases and energy-management phases before semantic merging. |
| `N_LAPS = 5` | Number of fastest quick laps used for fitting | More robust than one lap, but still focused on comparable high-performance laps. |
| `SMOOTH_WINDOW = 5` | Rolling smoothing window for acceleration | Reduces noise before computing derivatives and physical indices. |
| `LAG_FEATURES = True` | Adds previous acceleration/throttle values | Gives the model short-term temporal context in addition to the HMM transition structure. |

## Data Source

The project uses FastF1, a Python package for accessing Formula 1 data. The
function `load_telemetry()` performs the data-loading step.

The script:

1. Enables a local FastF1 cache in `f1_cache/`.
2. Loads the selected session.
3. Selects laps for the chosen driver.
4. Keeps only quick laps.
5. Sorts the laps by lap time.
6. Uses the `N_LAPS` fastest quick laps.
7. Concatenates their telemetry into one dataframe.
8. Stores the number of samples in each lap in `lap_lengths`.

The use of quick laps is important. Out laps, in laps, safety-car laps, and
other slow or abnormal laps would introduce behaviours that are not part of the
target analysis. By selecting the fastest quick laps, the model focuses on
representative performance driving.

When more than one lap is used, `lap_lengths` is intended to tell `hmmlearn`
where each lap begins and ends. This matters because the end of one lap should
not be learned as physically transitioning into the start of the next lap.

Implementation note: after feature engineering, some rows can be removed because
of derivatives, rolling statistics, or lagged features. The code checks whether
the original `lap_lengths` still matches the final feature matrix length. If it
does not match, it falls back to fitting one long sequence. This avoids a crash,
but a future improvement would be to recompute the exact per-lap lengths after
feature engineering.

## Theoretical Background: Time-Series Segmentation

Telemetry is a multivariate time series. At each time step `t`, the car has an
observation vector:

```text
x_t = [speed_t, throttle_t, brake_t, acceleration_t, ...]
```

The goal is segmentation: split the time series into intervals where the car is
in a consistent driving regime. Examples are:

- Full power on a straight.
- Braking before a corner.
- Traction phase after corner exit.
- Lift and coast before a braking zone.
- Super-clipping at high throttle with negative acceleration.

A simple threshold method could say "if brake > 30, label braking". This is
easy to interpret, but it is limited because driving phases are not always
defined by one variable. For example, super-clipping requires the combination of
high throttle and negative acceleration. Lift and coast requires low throttle,
no brake, and deceleration.

The HMM approach is more flexible. It lets the model learn hidden regimes from
several features at once, while still respecting the temporal order of the lap.

## Theoretical Background: Hidden Markov Models

A Hidden Markov Model assumes there is an unobserved state sequence:

```text
s_1, s_2, ..., s_T
```

and an observed sequence:

```text
x_1, x_2, ..., x_T
```

In this project:

- `s_t` is the hidden driving state at time `t`.
- `x_t` is the telemetry feature vector at time `t`.

The HMM has two main assumptions.

First, the Markov assumption:

```text
P(s_t | s_1, ..., s_{t-1}) = P(s_t | s_{t-1})
```

This means the next state depends only on the current state, not the full past.
For driving telemetry, this is a reasonable simplification: if the car is
currently braking, the next sample is likely to still be braking or to move into
corner entry/traction, not to jump randomly to another regime.

Second, the emission assumption:

```text
P(x_t | s_t)
```

Each hidden state produces observations according to a probability distribution.
This project uses a Gaussian HMM, so each state is associated with a Gaussian
distribution over the feature vector.

The full HMM is defined by:

- Initial probabilities: probability of starting in each state.
- Transition matrix: probability of moving from one state to another.
- Emission distributions: probability of observing telemetry features given a
  hidden state.

## Why a Gaussian HMM?

The script uses:

```python
GaussianHMM(
    n_components=n_states,
    covariance_type='diag',
    n_iter=200,
    tol=1e-4
)
```

A Gaussian HMM is appropriate because the features are continuous: speed,
throttle, acceleration, jerk, and the engineered indices are numerical
quantities. A discrete HMM would require binning these values, which would throw
away information.

The diagonal covariance choice means each state models the variance of each
feature separately and does not estimate full feature-to-feature covariance
matrices. This is a practical choice:

- It is more stable with limited telemetry samples.
- It reduces the number of parameters.
- It avoids matrix inversion problems.
- It still works well when features have already been standardized.

The tradeoff is that the model cannot directly represent correlations inside
each state's Gaussian emission. Some correlation is still indirectly captured
through engineered features and the transition structure.

## Training: Baum-Welch / EM

The HMM is trained using the Baum-Welch algorithm, which is the standard
Expectation-Maximization method for HMMs.

Intuitively:

1. The model starts with random parameters.
2. The E-step estimates how likely each hidden state is at each time point.
3. The M-step updates transition probabilities and Gaussian parameters.
4. The process repeats until the log-likelihood stops improving or the maximum
   number of iterations is reached.

The objective is to maximize the likelihood of the observed telemetry sequence:

```text
P(x_1, x_2, ..., x_T)
```

Because EM can converge to local optima, the script trains the model from ten
different random seeds:

```python
n_init = 10
```

It keeps the model with the best log-likelihood. This improves robustness
because a bad random initialization can produce poor state boundaries.

## Prediction: Viterbi Decoding

After training, the model must choose the most likely hidden state for every
time point. The script uses:

```python
states = best_model.predict(X, lengths=lap_lengths)
```

In `hmmlearn`, this uses the Viterbi algorithm. Viterbi finds the single most
likely hidden-state path:

```text
argmax_s P(s_1, ..., s_T | x_1, ..., x_T)
```

The intuition is that Viterbi does not label each point independently. It finds
a globally coherent state sequence, balancing:

- How well each state explains the telemetry at each time point.
- How likely it is to transition between states.

This is why HMM segmentation is more appropriate than independent clustering
for sequential data.

## Feature Engineering

The function `feature_engineering()` is the core of the project. Its purpose is
to turn raw telemetry into features that reveal the physical behaviour of the
car.

The script comments describe a "macro-variable dominance problem": raw throttle
and brake can dominate the analysis because they are strong, obvious signals.
If the model only sees throttle and brake, it may miss subtler behaviours such
as:

- Full throttle but deceleration, which can indicate super-clipping.
- No throttle and no brake but deceleration, which can indicate lift and coast.

For this reason, the project does not rely only on raw channels. It creates
derived physical features.

### Time Conversion

FastF1 stores time as a timedelta. The script converts it to seconds:

```python
df['t_sec'] = df['Time'].dt.total_seconds()
```

If `Time` is not available, it tries `SessionTime`. If neither is available, it
uses an approximate 18 Hz sampling rate.

The HMM itself does not need timestamps directly, but acceleration and jerk do.

### Acceleration

Speed is converted from km/h to m/s:

```python
speed_ms = df['Speed'] * (1000 / 3600)
```

Acceleration is then computed as:

```text
accel_t = (speed_t - speed_{t-1}) / (time_t - time_{t-1})
```

Acceleration is essential because it separates physically different cases that
can have similar throttle values:

- High throttle and positive acceleration -> full power.
- High throttle and near-zero acceleration -> top speed / aero limit.
- High throttle and negative acceleration -> possible clipping.
- No throttle and negative acceleration -> coasting or engine braking.

### Smoothing

The raw acceleration is smoothed with a centered rolling mean:

```python
SMOOTH_WINDOW = 5
```

This is used because derivatives amplify noise. Small speed measurement
fluctuations can create unrealistic acceleration spikes. A short rolling window
reduces this noise while preserving the main driving phases.

The window is intentionally small. A very large window would make braking and
throttle transitions too blurry.

### Jerk

Jerk is the derivative of acceleration:

```text
jerk_t = (accel_t - accel_{t-1}) / (time_t - time_{t-1})
```

Jerk helps detect rapid changes in vehicle dynamics, such as the start of a
braking phase or the transition from braking to traction.

### Clipping Index

The clipping index is designed to detect full throttle with negative
acceleration:

```python
df['is_full_throttle'] = (throttle_norm >= 0.95).astype(float)

df['clipping_index'] = np.where(
    df['accel'] < -0.7,
    df['is_full_throttle'] * np.clip(df['accel'], -15, 0),
    0
)
```

Intuition:

- At full throttle, the car is expected to accelerate or at least maintain high
  speed.
- If acceleration is negative while throttle is almost 100 percent, the car is
  losing speed despite full power demand.
- This can indicate a power-limited state, such as super-clipping.

The threshold `accel < -0.7` avoids marking tiny numerical fluctuations as
clipping. The clipping operation bounds extreme values so outliers do not
overpower the model.

### Lift and Coast Index

The lift and coast index is:

```python
coast_index = brake_off * throttle_off * clip(-accel, 0, 10)
```

It becomes positive only when:

- Throttle is almost zero.
- Brake is off.
- Acceleration is negative.

Intuition:

- The driver has lifted off the throttle.
- The driver is not yet braking.
- The car is slowing down due to drag and/or engine effects.

This is the typical signature of lift and coast, which is used to save energy
or manage temperatures before a braking zone.

### Engine Brake Index

The engine brake index is similar to the coast index, but allows stronger
deceleration:

```python
engine_brake_index = throttle_off * brake_off * clip(-accel, 0, 20)
```

It captures cases where the car slows down without hydraulic braking. In real
driving, this can happen during corner entry or during aggressive lift-off
phases.

### Deceleration Intensity

The deceleration intensity combines brake pressure and negative acceleration:

```python
decel_intensity = brake_pressure * clip(-accel, 0, 20)
```

This helps distinguish light braking from hard braking. Brake alone can say
whether the driver is braking, but multiplying by deceleration gives information
about how physically strong the braking phase is.

### Rolling-Window Statistics

The script uses an 11-sample rolling window:

```python
W = 11
```

At roughly 18 Hz, this is around 0.6 seconds. It computes:

- Rolling speed mean.
- Rolling acceleration standard deviation.

These features describe the local regime rather than only the instantaneous
sample. This is useful because driving states are persistent. For example, a
single point with throttle modulation is less meaningful than a short interval
showing repeated modulation.

### Lagged Features

When `LAG_FEATURES = True`, the script adds:

```python
accel_lag2
accel_lag5
throttle_lag2
throttle_lag5
```

These features give the model a short memory of recent acceleration and
throttle. The HMM already models temporal transitions, but lagged features help
the emission distribution see whether the current value is part of an ongoing
trend.

The intuition is simple: a point is easier to interpret when we know what
happened just before it.

### Standardization

Before fitting the HMM, the script standardizes the feature matrix with
`StandardScaler`:

```python
X = scaler.fit_transform(df[feature_cols].values)
```

This transforms each feature to approximately zero mean and unit variance.

This choice is necessary because the features have different units and ranges:

- Speed is in km/h.
- Throttle is in percent.
- Acceleration is in m/s^2.
- Indices have custom scales.

Without standardization, the HMM would be biased toward variables with larger
numerical magnitudes.

## Why `N_STATES = 7`?

The final presentation discusses five semantic behaviours:

- Full power.
- Braking.
- Traction.
- Lift and coast.
- Super-clipping.

The HMM, however, is trained with seven latent states. This is intentional.

The reason is that one semantic behaviour can appear in more than one numerical
form. For example, braking can occur at different speeds or intensities.
Traction can also vary depending on corner exit and throttle modulation. By
using seven latent states, the HMM has enough capacity to separate these
sub-patterns.

After training, `automatic_labelling()` maps the seven numerical states into
physical labels. Multiple latent states can receive the same semantic label.
The visualizations then merge or group them where needed.

The tradeoff is:

- Too few states: different behaviours are merged together.
- Too many states: the lap can become fragmented and harder to interpret.

Seven states is a compromise that gives enough flexibility for energy-management
phases without making the interpretation too unstable.

## Automatic State Labelling

The HMM learns anonymous state numbers:

```text
0, 1, 2, ..., 6
```

These numbers have no physical meaning by themselves. The function
`automatic_labelling()` assigns labels by looking at the mean characteristics of
each state.

For each state, it computes:

- Mean throttle.
- Mean brake.
- Mean acceleration.
- Mean speed.
- Mean clipping index.
- Mean coast index.
- Mean engine brake index.
- Mean deceleration intensity.
- Number of samples.

Then it applies a physical decision hierarchy:

1. High brake pressure -> `BRAKING`.
2. High throttle and negative clipping index -> `SUPER-CLIPPING`.
3. High coast index with pedals off -> `LIFT AND COAST`.
4. High throttle and positive acceleration -> `FULL POWER`.
5. High throttle and near-zero acceleration -> `TOP SPEED`.
6. Intermediate throttle -> `TRACTION`.
7. Otherwise -> `UNKNOWN`.

This approach keeps the HMM unsupervised while still producing interpretable
labels. The model discovers the latent groups; the rule-based layer gives those
groups physical names.

## Output Figures

The script saves figures in the `fig/` folder. For the current configuration,
the most important outputs are:

```text
fig/2026_Australia_ANT_Q_laps_5_f1_hmm.png
fig/2026_Australia_ANT_Q_laps_5_f1_full_telemetry.png
```

### Main HMM Figure

The main HMM figure contains:

- Speed over distance with HMM states as coloured background.
- Throttle, brake, acceleration, clipping index, and coast index.
- Track map coloured by state, if X/Y coordinates are available.
- Merged transition matrix by semantic label.
- 2D feature-space projection using UMAP or PCA fallback.

This figure is useful for the final interpretation because it connects the
state labels to the physical telemetry.

### Full Telemetry Figure

The full telemetry figure contains four stacked plots:

- Speed.
- Throttle and brake.
- Longitudinal acceleration.
- Physical indices.

The HMM states are shown as background colours. This makes it easier to verify
whether state changes occur at meaningful points of the lap.

Both visualizations focus on the quickest lap for readability, even when the
HMM is trained on multiple laps.

## Quantitative Evaluation

This project is unsupervised. There are no ground-truth labels for each
telemetry sample. Therefore, supervised metrics such as accuracy, precision,
recall, and F1-score are not directly available.

Instead, the project uses internal evaluation.

### Transition Matrix

The transition matrix gives:

```text
P(next state | current state)
```

High diagonal values mean that the model finds persistent states. This is
expected in driving telemetry because phases last for intervals, not isolated
samples.

For example, if the diagonal value for full power is high, it means that once
the model enters full power, it tends to stay there for several samples.

This supports temporal consistency.

### Feature-Space Projection

The UMAP plot projects the high-dimensional feature matrix into two dimensions.
It is not used to train the HMM; it is used for interpretation.

If points with the same physical label occupy distinct regions, that suggests
the learned states correspond to real structure in the features rather than
random colouring.

PCA is used as a fallback if UMAP is unavailable.

## Interpretation of Main Driving States

### Full Power

Typical signature:

- Throttle close to 100 percent.
- Brake off.
- Positive acceleration.
- Often appears on straights or corner exits.

This state represents maximum power demand and effective acceleration.

### Braking

Typical signature:

- High brake pressure.
- Strong negative acceleration.
- Often appears before corners.

Brake pressure dominates the interpretation because hydraulic braking is a very
clear physical signal.

### Traction

Typical signature:

- Intermediate or modulated throttle.
- Often after corner apex or corner exit.
- Acceleration can vary.

This state captures the driver progressively applying throttle while managing
grip.

### Lift and Coast

Typical signature:

- Throttle approximately zero.
- Brake off.
- Negative acceleration.
- Positive coast index.

This indicates that the driver is slowing the car without braking, usually
before the braking zone.

### Super-Clipping

Typical signature:

- Throttle close to 100 percent.
- Brake off or almost off.
- Negative acceleration.
- Negative clipping index.
- Often at high speed.

This is interpreted as a power-limited or energy-management phase where the car
does not accelerate despite full throttle demand.

## Important Implementation Notes

The comments in [HMM.py](HMM.py) mention a "stickiness prior". In the current
implementation, no manual high-diagonal transition matrix is explicitly fixed
before fitting. The model uses `hmmlearn` initialization and learns the
transition matrix from data.

The practical effect is still evaluated through the learned transition matrix:
high diagonal values indicate that the learned states are persistent. If a
future version should enforce stronger persistence, the transition matrix can be
initialized manually and the `init_params` setting can be adjusted so that the
manual initialization is not overwritten.

Another implementation detail is that the script trains on selected laps, but
the final plots isolate the quickest lap. This is a deliberate presentation
choice: fitting on multiple laps improves statistical robustness, while plotting
one lap keeps the figure readable.

## Limitations

The main limitations are:

- No ground-truth labels are available, so evaluation is internal rather than
  supervised.
- State labels are rule-based after training.
- Thresholds are empirically chosen and may need recalibration for another
  season, circuit, driver, or data source.
- Diagonal covariance is stable but cannot model within-state feature
  correlations directly.
- If feature engineering removes rows, lap lengths may no longer perfectly
  match the final dataframe; the current code handles this by falling back to a
  single sequence.
- FastF1 data availability depends on the selected season, event, and session.

## Possible Improvements

Possible extensions include:

- Recompute per-lap lengths after feature engineering.
- Compare different values of `N_STATES` using AIC, BIC, or stability analysis.
- Add annotated telemetry and compute supervised metrics.
- Compare HMMs with other sequence models, such as switching autoregressive
  models, hidden semi-Markov models, or recurrent neural networks.
- Add cross-driver and cross-track validation.
- Study whether lift and coast and super-clipping are consistent across laps.
- Save the trained model and scaler for reproducible inference.

## Summary

This project demonstrates an end-to-end time-series analysis pipeline:

1. Select a multivariate telemetry dataset.
2. Preprocess and synchronize the signals.
3. Engineer features that reflect vehicle dynamics.
4. Train an unsupervised probabilistic sequence model.
5. Decode hidden driving states.
6. Interpret the states using physical rules.
7. Evaluate the segmentation through temporal consistency and feature-space
   separation.

The key idea is that the HMM provides the temporal segmentation, while the
feature engineering and rule-based interpretation make the states physically
meaningful.


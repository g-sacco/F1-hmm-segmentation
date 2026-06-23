# Presentation Notes - Bullet Version

## Slide 1 - Title

- Project: F1 telemetry analysis using a Hidden Markov Model.
- Goal: automatically segment qualifying laps into meaningful driving phases.
- Detect standard states: braking, traction, full power.
- Also detect energy-management states: lift and coast, clipping.
- Main idea: assign one latent driving state to each point of the lap.

## Slide 2 - Outline

- Problem and objective.
- Dataset description.
- Methodology: preprocessing, feature engineering, HMM, state interpretation.
- Results and quantitative evaluation.
- Conclusions and limitations.

## Slide 3 - The Problem

- Driving phase is not directly observed in telemetry.
- Available signals: speed, throttle, brake, position, acceleration.
- Treat the driving phase as a latent state.
- Challenge: behaviour changes continuously across the lap.
- Energy-management phases are subtle and hard to detect with raw signals only.

## Slide 4 - Dataset

- Data source: FastF1 Python package.
- Session: 2026 Australian GP qualifying.
- Driver: A. K. Antonelli.
- Data used: five qualifying laps.
- Main time series: speed, throttle, brake, distance, time, track coordinates.
- Derived features: acceleration, jerk, rolling statistics, physical indices.

## Slide 5 - Algorithm Overview

- Four-step pipeline.
- Step 1: preprocess raw telemetry.
- Step 2: engineer physical and temporal features.
- Step 3: train a Gaussian Hidden Markov Model.
- Step 4: interpret latent states using average telemetry characteristics.
- HMM gives numerical states; labels are assigned after training.

## Slide 6 - Data Preprocessing

- Synchronize all telemetry channels in time.
- Remove missing values.
- Compute acceleration from speed and time.
- Smooth noisy signals before sensitive derivatives.
- Compute jerk and rolling-window statistics.
- Normalize features because variables have different units and scales.

## Slide 7 - Feature Engineering

- Feature engineering makes physical behaviours easier to separate.
- Clipping index: throttle near 100 percent, but acceleration is negative.
- Lift and coast index: throttle near zero, brake near zero, negative acceleration.
- Engine brake index: no pedal input with stronger deceleration.
- Extra features: rolling speed mean, acceleration variance, lagged features.
- These features give the HMM local temporal context.

## Slide 8 - Hidden Markov Model

- Model: Gaussian HMM with seven latent states.
- Emissions: diagonal covariance Gaussian distributions.
- Input: feature matrix X, one row per time point.
- Output: hidden state sequence across the lap.
- HMM is suitable because driving phases are sequential and persistent.
- Training: Baum-Welch / EM.
- Selection: ten random starts, best log-likelihood kept.
- Decoding: Viterbi algorithm.

## Slide 9 - State Interpretation

- Latent states are interpreted after training.
- Full power: high throttle and positive acceleration.
- Top speed: high throttle and near-zero acceleration.
- Super-clipping: high throttle and negative acceleration.
- Lift and coast: no throttle, no brake, deceleration.
- Braking: high brake pressure.
- Traction: throttle modulation after corners.
- Table confirms states using mean throttle, brake, acceleration, speed, and indices.
- Seven latent states are merged or labelled into five final behaviours.

## Slide 10 - Results

- Background colours show the HMM state along lap distance.
- Plots show speed, throttle/brake, acceleration, and physical indices.
- Full power: 44.9 percent, mainly straights and acceleration zones.
- Traction: 29.1 percent, throttle modulation after corners.
- Braking: 13.8 percent, high brake and strong negative acceleration.
- Super-clipping: 9.6 percent, high throttle with negative acceleration.
- Lift and coast: 2.5 percent, short energy-management phase.
- Segmentation aligns with telemetry and engineered indices.

## Slide 11 - Quantitative Evaluation

- No ground-truth labels, so no accuracy or F1-score.
- Use internal evaluation for an unsupervised task.
- Transition matrix measures temporal consistency.
- High diagonal values show persistent states, not random switching.
- Full power: 0.95; traction: 0.90; braking and super-clipping: 0.89.
- Lift and coast: 0.64, reasonable because it is shorter.
- UMAP checks feature-space separation.
- States occupy different regions, supporting physical interpretability.

## Slide 12 - Conclusions

- HMM successfully segments F1 telemetry into meaningful driving states.
- Detected standard phases: braking, full power, traction.
- Detected energy-management behaviours: lift and coast, super-clipping.
- Shows probabilistic time-series models are useful for motorsport telemetry.
- Limitation: labels are rule-based after training.
- Limitation: no ground-truth annotations available.
- Future work: more sessions, drivers, circuits, annotated data, model comparison.

## Slide 13 - Thank You

- Thank the audience.
- Invite questions.
- Be ready to explain HMM, Baum-Welch, Viterbi, and why evaluation is unsupervised.


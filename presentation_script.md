# Speaking Script - F1 Telemetry Analysis Using HMM

Target duration: about 9:30 to 10:00 minutes.  
Suggested pace: calm, around 130-140 words per minute.

## Slide 1 - Title

Good morning. My project is about Formula 1 telemetry analysis using a Hidden Markov Model.

The objective is to take raw telemetry from qualifying laps and automatically divide it into meaningful driving phases. I focus on standard behaviours such as braking, traction, and full power, but also on energy-management behaviours such as lift and coast and clipping.

So the goal is not only visualization, but an automated time-series pipeline that assigns a latent driving state to each point of the lap.

## Slide 2 - Outline

The presentation has five parts. First I introduce the problem and objective. Then I describe the dataset. After that I explain the methodology: preprocessing, feature engineering, the HMM, and state interpretation. Finally, I present the results, the quantitative evaluation, and the main conclusions.

## Slide 3 - The Problem

The problem is the automatic identification of driving phases from telemetry.

Formula 1 telemetry contains several correlated time series: speed, throttle, brake, position, and derived variables such as acceleration. However, the actual driving state is not directly observed. We can see the signals, but we do not have labels saying "this is braking" or "this is lift and coast".

This is why I treat the driving phase as a latent state. The model should segment the lap into states that are hidden, but physically interpretable.

The main challenge is that driver behaviour changes continuously, and energy-management phases can be subtle. For example, lift and coast or clipping may not be easy to detect from raw throttle and brake alone.

## Slide 4 - Dataset

For the dataset I used FastF1, a Python package for accessing Formula 1 timing and telemetry data.

The selected session is the 2026 Australian Grand Prix qualifying session, using telemetry from A. K. Antonelli. I selected five qualifying laps. Each lap is multivariate, so for every time step I have multiple synchronized time series.

The main variables are speed in kilometres per hour, throttle percentage, brake percentage, distance along the lap in metres, time in seconds, and track coordinates. From these variables I also compute acceleration, jerk, rolling-window statistics, and the physical indices used later.

This dataset is suitable because it allows a time-dependent and quantitative analysis of driving behaviour along the lap.

## Slide 5 - Algorithm Overview

The algorithm has four steps.

First, I preprocess the raw telemetry. Second, I perform feature engineering to make the physical behaviour more explicit. Third, I train a Hidden Markov Model on the feature matrix. Finally, I interpret the latent states by comparing their average telemetry characteristics.

This last step is important because the HMM returns numerical states, not semantic labels. The meaning of each state is assigned after training.

## Slide 6 - Data Preprocessing

This slide shows the preprocessing pipeline.

I start from the raw time series and synchronize the channels in time, so that speed, throttle, brake, and position refer to the same time points. Then I remove missing values.

Next, I compute acceleration from speed and time. Since telemetry can be noisy, I apply smoothing before deriving more sensitive quantities. I also compute jerk, which measures the variation of acceleration, and rolling-window statistics such as local speed averages and acceleration variability.

Finally, I normalize the features. This is necessary because the variables have different units and scales, for example speed in kilometres per hour and throttle in percentage.

## Slide 7 - Feature Engineering

The purpose of feature engineering is to help the model distinguish behaviours that may look similar in the raw signals.

I defined three main physical indices. The clipping index is activated when throttle is close to 100 percent but acceleration is negative. This suggests that the driver is asking for power, but the car is not accelerating as expected.

The lift and coast index is activated when throttle is close to zero, brake is also close to zero, and acceleration is negative. This captures a coasting phase before braking.

The engine brake index is similar, but it focuses on stronger deceleration without brake input.

I also add rolling speed mean, acceleration variance, and lagged features. These give the HMM local temporal context, instead of using only the instantaneous telemetry value.

## Slide 8 - Hidden Markov Model

The core model is a Gaussian Hidden Markov Model with seven latent states and diagonal covariance emissions.

The input is the feature matrix X, where each row is one time point and each column is a telemetry feature. The output is a state sequence, assigning one hidden state to each time point.

I chose an HMM because driving behaviour is sequential. If the car is braking at one instant, it is likely to stay in a braking phase for several samples. The transition matrix captures this persistence.

The model is trained with Baum-Welch, which is an expectation-maximization algorithm. I used ten random starts and kept the model with the best log-likelihood. Then I decoded the most likely state sequence with Viterbi.

## Slide 9 - State Interpretation

After training, the seven states are just numerical labels, so I interpret them using their mean characteristics.

Full power corresponds to high throttle and positive acceleration. Top speed corresponds to high throttle with almost zero acceleration. Super-clipping corresponds to high throttle but negative acceleration. Lift and coast means no pedal input and deceleration. Braking is high brake pressure, and traction corresponds to throttle modulation.

The table on the right shows that the learned states match these definitions. For example, lift and coast has almost zero throttle and brake, negative acceleration, and a high coast index. Full power has 100 percent throttle and positive acceleration. Super-clipping has almost full throttle, high speed, and negative acceleration.

So the HMM discovers seven latent states, and then I merge or label them into five physically meaningful driving behaviours.

## Slide 10 - Results

This slide shows the segmentation along the lap distance.

The background colours are the HMM states. The plots show speed, throttle and brake, longitudinal acceleration, and the physical indices.

The segmentation is coherent with the telemetry. Full power is the largest state, about 44.9 percent of the samples, and it appears mainly on straights and acceleration zones. Braking is about 13.8 percent and appears where brake pressure and strong negative acceleration occur.

Traction is about 29.1 percent and appears where throttle is modulated after corners. Lift and coast is smaller, about 2.5 percent, which is reasonable because it is a short energy-management phase. Super-clipping is about 9.6 percent and appears when throttle is high but acceleration is negative.

## Slide 11 - Quantitative Evaluation

Because this is an unsupervised task, I do not have ground-truth labels, so I cannot report accuracy or F1-score. Instead, I use internal quantitative evaluation.

The first measure is temporal consistency, shown by the transition matrix. The diagonal values are high for most states: full power is 0.95, traction is 0.90, and braking and super-clipping are 0.89. This means the model finds persistent phases instead of switching randomly at every sample.

Lift and coast has a lower diagonal value, 0.64, which is also reasonable because it is usually shorter.

The second check is feature-space separation. In the UMAP plot, braking, full power, traction, lift and coast, and clipping occupy different regions. This supports the interpretation that the states correspond to distinct telemetry patterns.

## Slide 12 - Conclusions

To conclude, the project shows that a Hidden Markov Model can segment Formula 1 telemetry into meaningful driving states.

The model identifies standard phases such as braking, full power, and traction, and also detects energy-management behaviours such as lift and coast and super-clipping.

The main limitations are that the labels are assigned using static rule-based interpretation, and there is no ground truth available. Future improvements could include more sessions, more drivers, annotated data, and comparison with other sequential models.

## Slide 13 - Thank You

Thank you for your attention. I am happy to answer any questions.


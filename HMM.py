"""
=============================================================================
F1 TELEMETRY - HIDDEN MARKOV MODEL SEGMENTATION (2026 Regulations)
=============================================================================
Project:    Time Series Analysis and Stochastic Processes
Objective:  Segment the track into "latent driving states", with a focus
            on the new phenomena introduced by the 2026 Power Unit regulations:
            Super-Clipping and Lift & Coast.

Author: [Your name]
Required libraries:
    pip install fastf1 hmmlearn scikit-learn pandas numpy matplotlib seaborn umap-learn
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — edit here
# ─────────────────────────────────────────────────────────────────────────────
DRIVER      = 'ANT'         # FastF1 driver code
YEAR        = 2026          # Season
GRAND_PRIX  = 'Australia'   # Grand Prix
SESSION     = 'Q'           # 'Q' = Qualifying, 'R' = Race, 'FP1', etc.
N_STATES    = 7             # Number of HMM states (≥7 to capture the 2 new phases)
N_LAPS      = 5             # Number of laps to use for fitting the model
                            # (e.g. 5 for stability, 1 for a single lap)
                            # Set to None to use all available quick laps.

CACHE_DIR = './f1_cache'    # FastF1 cache folder

# Feature engineering parameters
SMOOTH_WINDOW = 5           # Window (samples) for acceleration smoothing
LAG_FEATURES  = True        # Adds lagged features (temporal sequentiality)

# ─────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
# from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # used in commented LDA block
from hmmlearn.hmm import GaussianHMM
import fastf1
import fastf1.plotting
import os

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_telemetry(driver, year, grand_prix, session_name, cache_dir, n_laps=None):
    """
    Loads FastF1 telemetry data for the driver's fastest laps.

    Parameters
    ----------
    driver       : str   — FastF1 driver code (e.g. 'RUS')
    year         : int   — Season year
    grand_prix   : str   — Grand Prix name (e.g. 'Australia')
    session_name : str   — Session type ('Q', 'R', 'FP1', ...)
    cache_dir    : str   — Path to the FastF1 cache folder
    n_laps       : int or None
                   Number of fastest laps to load for HMM fitting.
                   - If None  → all available quick laps are used.
                   - If int   → the N fastest quick laps are used.
                   Using more laps improves the model's statistical robustness;
                   using a single lap focuses the analysis on one specific stint.

    Returns
    -------
    tel    : DataFrame — raw telemetry (all laps concatenated)
    laps   : DataFrame — lap table (sorted by LapTime)
    session: fastf1 Session object
    lap_lengths : list[int] — number of telemetry samples per lap
                              (needed by hmmlearn to handle multiple sequences)
    """
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)
    fastf1.plotting.setup_mpl()

    print(f"[1/5] Loading session: {grand_prix} {year} – {session_name}")
    session = fastf1.get_session(year, grand_prix, session_name)
    session.load(telemetry=True, laps=True)

    # Pick quick laps for the selected driver and sort by lap time
    all_laps = (session.laps
                .pick_driver(driver)
                .pick_quicklaps()
                .sort_values('LapTime')
                .reset_index(drop=True))

    if len(all_laps) == 0:
        raise ValueError(f"No quick laps found for driver {driver} "
                         f"in {grand_prix} {year} {session_name}.")

    # ── Select N laps ───────────────────────────────────────────────────────
    if n_laps is None:
        selected_laps = all_laps
        print(f"      N_LAPS=None → using all {len(selected_laps)} quick laps.")
    else:
        n_laps = int(n_laps)
        if n_laps < 1:
            raise ValueError("N_LAPS must be ≥ 1.")
        selected_laps = all_laps.head(n_laps)
        print(f"      N_LAPS={n_laps} → using the {len(selected_laps)} fastest quick laps.")

    # ── Concatenate telemetry and record each lap's length ─────────────────
    tel_list    = []
    lap_lengths = []

    for idx, lap_row in selected_laps.iterrows():
        try:
            lap_tel = lap_row.get_telemetry()
            if len(lap_tel) == 0:
                print(f"      [Lap {idx}] Empty telemetry, skipping.")
                continue
            tel_list.append(lap_tel)
            lap_lengths.append(len(lap_tel))
            print(f"      Lap {idx:>3}  |  LapTime: {lap_row['LapTime']}  "
                  f"|  Samples: {len(lap_tel)}")
        except Exception as e:
            print(f"      [Lap {idx}] Error loading telemetry: {e}")

    if not tel_list:
        raise RuntimeError("No valid telemetry could be loaded for the selected laps.")

    tel = pd.concat(tel_list, ignore_index=True)
    print(f"\n      Total laps used: {len(lap_lengths)}  |  "
          f"Total samples: {len(tel)}  |  "
          f"Samples per lap: {lap_lengths}")

    return tel, selected_laps, session, lap_lengths

# ─────────────────────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING — core of the project
# ─────────────────────────────────────────────────────────────────────────────

def feature_engineering(tel, smooth_window=5, lag_features=True):
    """
    Solves the "Macro-Variable Dominance Problem":

    The problem:
        Throttle (0/100%) and Brake (bool) dominate the Euclidean distance,
        absorbing Super-Clipping (throttle=100% but decelerating!) and
        Lift & Coast (throttle=0%, brake=0%, but speed falling) into the
        wrong clusters.

    The solution — feature engineering in 4 levels:

    Level 1: Normalised raw channels
    Level 2: Differential kinematics (longitudinal acceleration)
    Level 3: Derived physical indicators (super-clipping index,
             coast index, engine braking index)
    Level 4: Rolling-window statistics (persistent regime)
    """
    df = tel.copy()

    # ── Basic cleanup ─────────────────────────────────────────────────────────
    # FastF1 uses 'Time' as a timedelta — convert to float seconds
    if 'Time' in df.columns:
        df['t_sec'] = df['Time'].dt.total_seconds()
    elif 'SessionTime' in df.columns:
        df['t_sec'] = df['SessionTime'].dt.total_seconds()
    else:
        df['t_sec'] = np.arange(len(df)) / 18.0  # estimate at 18 Hz

    # Check required columns
    assert 'Speed'    in df.columns, "Column 'Speed' not found"
    assert 'Throttle' in df.columns, "Column 'Throttle' not found"
    assert 'Brake'    in df.columns, "Column 'Brake' not found"

    # ── Level 2: KINEMATIC ACCELERATION ──────────────────────────────────────
    # dv/dt in m/s² — the key to distinguishing clipping from full-throttle
    speed_ms = df['Speed'] * (1000 / 3600)  # km/h → m/s

    dt = df['t_sec'].diff().replace(0, np.nan)
    dv = speed_ms.diff()
    df['accel_raw'] = dv / dt          # [m/s²], raw

    # Smoothing with a rolling mean to reduce sensor noise
    df['accel'] = (df['accel_raw']
                   .rolling(window=smooth_window, center=True, min_periods=1)
                   .mean())

    # Jerk (derivative of acceleration) — signals the start/end of braking
    df['jerk'] = df['accel'].diff() / dt

    # ── Level 3: DERIVED PHYSICAL INDICATORS ─────────────────────────────────

    # --- 3a. SUPER-CLIPPING INDEX ---
    # Condition: Throttle ≥ 95% AND acceleration < 0 (decelerating at full throttle!)
    # Physics: in 2026 the MGU-H no longer provides boost → power drops, and
    # aerodynamic drag decelerates the car even with the throttle pinned.
    throttle_norm = df['Throttle'] / 100.0
    df['is_full_throttle'] = (throttle_norm >= 0.95).astype(float)

    # "Energy" index: how much acceleration is "missing" relative to the
    # expectation (if throttle=100% we expect accel > 0).
    # → When throttle=100% and accel<0, this index is very negative.
    #df['clipping_index'] = df['is_full_throttle'] * np.clip(df['accel'], -15, 0)
    df['clipping_index'] = np.where(
        df['accel'] < -0.7, 
        df['is_full_throttle'] * np.clip(df['accel'], -15, 0), 
        0
    )

    # --- 3b. LIFT AND COAST INDEX ---
    # Condition: Throttle ≈ 0 AND Brake ≈ 0 AND speed falling
    # Physics: the driver lifts off before the braking zone to save energy;
    # deceleration is gentle (aerodynamic drag only), not abrupt.
    brake_bool = df['Brake'].astype(bool) if df['Brake'].dtype == bool else (df['Brake'] > 0)
    df['is_brake_off']    = (~brake_bool).astype(float)
    df['is_throttle_off'] = (throttle_norm < 0.05).astype(float)

    # Coast index: positive only when coasting (no pedal input) AND decelerating
    df['coast_index'] = (df['is_brake_off'] *
                         df['is_throttle_off'] *
                         np.clip(-df['accel'], 0, 10))

    # --- 3c. ENGINE BRAKING INDEX ---
    # Engine braking ≠ hydraulic braking: Throttle≈0, Brake≈0, very negative accel
    # (typically on corner entry after a lift, but before the hard braking point)
    df['engine_brake_index'] = (df['is_throttle_off'] *
                                df['is_brake_off'] *
                                np.clip(-df['accel'], 0, 20))

    # --- 3d. DECELERATION INTENSITY ---
    # Distinguishes light braking from maximum braking effort
    brake_pressure = df['Brake'].astype(float)
    if brake_pressure.max() <= 1:  # FastF1 sometimes returns 0/1
        brake_pressure = brake_pressure * 100
    df['decel_intensity'] = brake_pressure * np.clip(-df['accel'], 0, 20)

    # ── Level 4: ROLLING-WINDOW STATISTICS ───────────────────────────────────
    # An HMM expects states to be "persistent" over time.
    # Window statistics capture the current regime, not just the instant.
    W = 11  # window ≈ 0.6 s at 18 Hz
    df['speed_rolling_mean'] = df['Speed'].rolling(W, center=True, min_periods=1).mean()
    df['accel_rolling_std']  = df['accel'].rolling(W, center=True, min_periods=1).std()

    # ── Lagged features (temporal sequentiality) ──────────────────────────────
    if lag_features:
        for lag in [2, 5]:
            df[f'accel_lag{lag}']    = df['accel'].shift(lag)
            df[f'throttle_lag{lag}'] = throttle_norm.shift(lag)

    # ── Drop NaN rows (from diff and rolling) ────────────────────────────────
    df = df.dropna(axis=1, how='all')
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── Final feature selection for HMM ──────────────────────────────────────
    feature_cols = [
        # Raw channels (weight reduced by normalisation)
        'Speed',
        'Throttle',

        # Differential kinematics — THE KEY NOVELTY
        'accel',
        'jerk',

        # Derived physical indicators
        'clipping_index',
        'coast_index',
        'engine_brake_index',
        'decel_intensity',

        # Persistent regime
        'speed_rolling_mean',
        'accel_rolling_std',
    ]

    if lag_features:
        feature_cols += ['accel_lag2', 'accel_lag5',
                         'throttle_lag2', 'throttle_lag5']

    # Remove constant features (the scaler would complain)
    feature_cols = [c for c in feature_cols
                    if df[c].std() > 1e-6 and c in df.columns]

    print(f"[2/5] Feature engineering complete — {len(feature_cols)} features: "
          f"{feature_cols}")
    return df, feature_cols

# ─────────────────────────────────────────────────────────────────────────────
# 3. HMM TRAINING
# ─────────────────────────────────────────────────────────────────────────────

def train_hmm(df, feature_cols, lap_lengths, n_states=7, n_iter=200, n_init=10):
    """
    Trains a Gaussian HMM with:
    - A transition matrix initialised with a "stickiness" prior (high diagonal)
      to favour persistent states (a driver doesn't change braking phase in 50 ms).
    - Multi-start: trains n_init times, keeps the model with the highest
      log-likelihood.
    - Multi-lap support: the `lap_lengths` list tells hmmlearn where each
      lap begins and ends, so transitions between the last sample of lap N
      and the first sample of lap N+1 are never learned (they are physically
      meaningless). This is essential when fitting on more than one lap.

    Solves the "Transient Problem" (Problem 2 of the project):
    without a stickiness prior the HMM tends to fragment the states.

    Parameters
    ----------
    df           : DataFrame — feature-engineered telemetry (all laps stacked)
    feature_cols : list[str] — columns to use as HMM observations
    lap_lengths  : list[int] — number of samples in each lap; must sum to len(df)
    n_states     : int       — number of hidden states
    n_iter       : int       — maximum EM iterations
    n_init       : int       — number of random restarts (best model is kept)
    """
    # Z-score standardisation
    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols].values)

    best_model = None
    best_score = -np.inf

    # Validate that lap_lengths is consistent with the DataFrame
    total_samples = sum(lap_lengths)
    if total_samples != len(X):
        print(f"      WARNING: sum(lap_lengths)={total_samples} ≠ len(X)={len(X)}. "
              f"Falling back to a single sequence.")
        lap_lengths = [len(X)]

    print(f"[3/5] Training HMM — {n_states} states, {n_init} initialisations, "
          f"{len(lap_lengths)} lap(s) ...")

    for seed in range(n_init):
        try:
            model = GaussianHMM(
                n_components=n_states,
                covariance_type='diag',  # Keep 'diag' to avoid matrix inversion issues
                n_iter=n_iter,
                tol=1e-4,
                random_state=seed,
                init_params='stmc',      # Initialise all Gaussian parameters
                params='stmc',           # Update all Gaussian parameters (no 'e')
            )

            # Pass lap_lengths so hmmlearn does NOT learn spurious transitions
            # at lap boundaries (the last sample of lap N → first sample of lap N+1).
            model.fit(X, lengths=lap_lengths)

            score = model.score(X, lengths=lap_lengths)
            if score > best_score:
                best_score = score
                best_model = model

        except Exception as e:
            print(f"      [Seed {seed}] Training error: {e}")
            continue

    if best_model is None:
        raise RuntimeError("All HMM training attempts failed. "
                           "Try reducing N_STATES or N_LAPS.")

    print(f"      Best log-likelihood: {best_score:.2f}")

    # Decode the state sequence (Viterbi algorithm)
    states = best_model.predict(X, lengths=lap_lengths)
    df['hmm_state'] = states

    return best_model, scaler, states, X

# ─────────────────────────────────────────────────────────────────────────────
# 4. AUTOMATIC STATE LABELLING
# ─────────────────────────────────────────────────────────────────────────────

def automatic_labelling(df, n_states, feature_cols):
    """
    Solves the "Interpretability Problem" (Problem 3):
    instead of leaving the states anonymous (0..N), it analyses the mean
    values of the physical channels and assigns a name based on physical rules.

    Decision hierarchy:
    1. If  brake_pressure is high            → BRAKING     (brake dominates)
    2. If  clipping_index very negative AND throttle≈100% → SUPER-CLIPPING
    3. If  coast_index high AND all pedals off            → LIFT AND COAST
    4. If  throttle≈100% AND accel > 0                   → FULL POWER
    5. If  throttle≈100% AND accel ≈ 0                   → TOP SPEED (aero limit)
    6. If  throttle intermediate (traction)              → TRACTION / MODULATION
    7. Remainder                                         → UNKNOWN
    """

    palette = {
        'FULL POWER':       '#2ecc71',  # green
        'TOP SPEED':        '#27ae60',  # dark green
        'SUPER-CLIPPING':   '#e67e22',  # orange
        'LIFT AND COAST':   '#9b59b6',  # purple
        'BRAKING':          '#e74c3c',  # red
        'TRACTION':         '#3498db',  # blue
#        'CORNER APEX':      '#1abc9c',  # teal
        'UNKNOWN':          '#95a5a6',  # grey
    }

    # Compute per-state mean statistics
    means = {}
    for s in range(n_states):
        mask = df['hmm_state'] == s
        if mask.sum() == 0:
            continue
        sub = means[s] = {
            'throttle_mean':     df.loc[mask, 'Throttle'].mean(),
            'brake_mean':        df.loc[mask, 'Brake'].astype(float).mean(),
            'accel_mean':        df.loc[mask, 'accel'].mean(),
            'speed_mean':        df.loc[mask, 'Speed'].mean(),
            'clipping_mean':     df.loc[mask, 'clipping_index'].mean(),
            'coast_mean':        df.loc[mask, 'coast_index'].mean(),
            'engine_brake_mean': df.loc[mask, 'engine_brake_index'].mean(),
            'decel_mean':        df.loc[mask, 'decel_intensity'].mean(),
            'n_samples':         mask.sum(),
        }

    labels        = {}
    label_colours = {}

    # Physical thresholds (empirically calibrated on real F1 data)
    THR_BRAKE_HARD   = 30.0   # mean brake pressure (on 0-100 scale)
    THR_THROTTLE_FULL = 85.0  # throttle "essentially flat-out"
    THR_CLIP_IDX     = -1.5   # clipping index (negative = decelerating at full throttle)
    THR_COAST_IDX    =  0.8   # positive coast index
    THR_TRACTION_THR = 30.0   # low throttle threshold for traction phase
    THR_ACCEL_POS    =  2.0   # net positive acceleration

    for s, m in means.items():
        th = m['throttle_mean']
        br = m['brake_mean'] * 100 if m['brake_mean'] <= 1 else m['brake_mean']
        ac = m['accel_mean']
        cl = m['clipping_mean']
        co = m['coast_mean']
        sp = m['speed_mean']

        # Decision hierarchy
        if br > THR_BRAKE_HARD:
            label = 'BRAKING'

        elif th >= THR_THROTTLE_FULL and cl < THR_CLIP_IDX:
            label = 'SUPER-CLIPPING'

        elif co > THR_COAST_IDX and th < 10 and br < 10:
            label = 'LIFT AND COAST'

        elif th >= THR_THROTTLE_FULL and ac > THR_ACCEL_POS:
            label = 'FULL POWER'

        elif th >= THR_THROTTLE_FULL and abs(ac) < THR_ACCEL_POS:
            label = 'TOP SPEED'

        elif th > THR_TRACTION_THR:
            label = 'TRACTION'

        else:
            label = 'UNKNOWN'

        labels[s]        = label
        label_colours[s] = palette.get(label, palette['UNKNOWN'])

    # Summary log
    print("\n[4/5] Automatic state labelling:")
    print(f"{'State':>6}  {'Label':<20}  {'Throttle':>8}  "
          f"{'Brake':>6}  {'Accel':>7}  {'Speed':>7}  "
          f"{'ClipIdx':>8}  {'CoastIdx':>9}  {'N':>5}")
    print("─" * 90)
    for s in sorted(means.keys()):
        m  = means[s]
        br = m['brake_mean'] * 100 if m['brake_mean'] <= 1 else m['brake_mean']
        print(f"{s:>6}  {labels[s]:<20}  "
              f"{m['throttle_mean']:>8.1f}  "
              f"{br:>6.1f}  "
              f"{m['accel_mean']:>7.2f}  "
              f"{m['speed_mean']:>7.1f}  "
              f"{m['clipping_mean']:>8.3f}  "
              f"{m['coast_mean']:>9.3f}  "
              f"{m['n_samples']:>5}")

    df['label']  = df['hmm_state'].map(labels)
    df['colour'] = df['hmm_state'].map(label_colours)

    return labels, label_colours, means, palette

# ─────────────────────────────────────────────────────────────────────────────
# 5. VISUALISATION (Light mode + Lap time + Percentages)
# ─────────────────────────────────────────────────────────────────────────────

def visualise(df, labels, label_colours, palette, means,
              driver, grand_prix, year, session_name, lap_time,
              model, feature_cols, scaler, X):
    """
    Produces 4 panels optimised for a white background:
    A) Speed with coloured background per state and percentages in the legend
    B) Throttle + Brake + overlaid physical indicators
    C) State distribution on the lap (2D track map)
    D) HMM transition matrix (heatmap) + PCA of states
    
    Note: Visualises ONLY the quickest lap.
    """
    
    # ── ISOLATE QUICKEST LAP ──────────────────────────────────────────────────
    # The quickest lap is the first one in the sorted dataframe. We isolate it 
    # by finding where 'Distance' resets (signalling the start of lap 2).
    if 'Distance' in df.columns:
        dist_diff = df['Distance'].diff().fillna(0)
        lap_starts = np.where(dist_diff < -500)[0]  # Large negative drop in distance
        if len(lap_starts) > 0:
            first_lap_end = lap_starts[0]
            df = df.iloc[:first_lap_end].copy()
            X = X[:first_lap_end].copy()
    # ──────────────────────────────────────────────────────────────────────────

    fig = plt.figure(figsize=(22, 14))
    fig.patch.set_facecolor('white')

    # ── Lap time formatting (e.g. 1:30.262) ──
    if pd.notnull(lap_time):
        ts = lap_time.total_seconds()
        m  = int(ts // 60)
        s  = int(ts % 60)
        ms = int((ts % 1) * 1000)
        lap_time_str = f"{m}:{s:02d}.{ms:03d}"
    else:
        lap_time_str = "Unknown"

    title = (f"F1 Telemetry HMM 2026 — {driver}  |  "
             f"{grand_prix} {year}  |  {session_name}  |  "
             f"Lap time: {lap_time_str}")
    fig.suptitle(title, color='black', fontsize=16, fontweight='bold', y=0.98)

    gs     = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.4)
    ax_v   = fig.add_subplot(gs[0, :])     # speed (full row)
    ax_tel = fig.add_subplot(gs[1, :2])    # telemetry
    ax_map = fig.add_subplot(gs[1:, 2])    # track map
    ax_tr  = fig.add_subplot(gs[2, 0])     # transition matrix
    ax_pca = fig.add_subplot(gs[2, 1])     # PCA of states

    style = {'facecolor': 'white', 'labelcolor': 'black',
             'tickcolor': 'black', 'spinecolor': '#cccccc'}

    for ax in [ax_v, ax_tel, ax_map, ax_tr, ax_pca]:
        ax.set_facecolor(style['facecolor'])
        ax.tick_params(colors=style['tickcolor'], labelcolor=style['labelcolor'])
        ax.xaxis.label.set_color(style['labelcolor'])
        ax.yaxis.label.set_color(style['labelcolor'])
        for sp in ax.spines.values():
            sp.set_color(style['spinecolor'])

    x = df['Distance'].values if 'Distance' in df.columns else df.index.values

    # ── A) SPEED with coloured background ────────────────────────────────────
    ax_v.set_title('Speed — overlaid HMM states (Quickest Lap Only)', color='black', pad=6)
    ax_v.set_ylabel('Speed [km/h]')
    ax_v.set_xlabel('Distance [m]')
    ax_v.grid(True, linestyle=':', alpha=0.6, zorder=0)

    # Coloured background segment by segment
    prev_idx = 0
    prev_col = df['colour'].iloc[0]
    for i in range(1, len(df)):
        col = df['colour'].iloc[i]
        if col != prev_col or i == len(df) - 1:
            ax_v.axvspan(x[prev_idx], x[i],
                         alpha=0.3, color=prev_col, linewidth=0, zorder=1)
            prev_idx = i
            prev_col = col

    ax_v.plot(x, df['Speed'].values, color='black', linewidth=1.2, zorder=5)

    # ── Compute percentages for the legend ──
    total_samples = len(df)
    samples_per_label = {}
    colours_per_label = {}

    # Group by label (handles duplicates when multiple HMM states share a name)
    for s, lab in labels.items():
        if lab not in samples_per_label:
            samples_per_label[lab] = 0
            colours_per_label[lab] = label_colours[s]
        # Count occurrences in the CURRENT (filtered) df to ensure percentages are correct for a single lap
        samples_per_label[lab] += (df['hmm_state'] == s).sum()

    patches = []
    for lab, count in sorted(samples_per_label.items(),
                              key=lambda item: item[1], reverse=True):
        pct = (count / total_samples) * 100
        # Exclude phases that never occurred (0%)
        if pct > 0:
            label_text = f"{lab} ({pct:.1f}%)"
            patches.append(mpatches.Patch(
                color=colours_per_label[lab], label=label_text, alpha=0.8))

    ax_v.legend(handles=patches, loc='lower right',
                facecolor='white', edgecolor='#cccccc',
                labelcolor='black', fontsize=9, ncol=len(patches) // 2 + 1)

    # ── B) DETAILED TELEMETRY ─────────────────────────────────────────────────
    ax_tel.set_title('Throttle · Brake · Acceleration · Physical Indices',
                     color='black', pad=6)
    ax2 = ax_tel.twinx()
    ax_tel.grid(True, linestyle=':', alpha=0.6, zorder=0)

    ax_tel.plot(x, df['Throttle'].values,
                color='#2ecc71', linewidth=1.5, alpha=0.9, label='Throttle %', zorder=4)
    brake_scaled = df['Brake'].astype(float)
    if brake_scaled.max() <= 1:
        brake_scaled = brake_scaled * 100
    ax_tel.plot(x, brake_scaled.values,
                color='#e74c3c', linewidth=1.5, alpha=0.9, label='Brake %', zorder=5)

    ax2.plot(x, df['accel'].values,
             color='#f39c12', linewidth=1.2, alpha=0.9, linestyle='--',
             label='Accel [m/s²]')
    ax2.plot(x, df['clipping_index'].values,
             color='#e67e22', linewidth=1.2, alpha=0.8, linestyle=':',
             label='Clipping idx')
    ax2.plot(x, df['coast_index'].values,
             color='#9b59b6', linewidth=1.2, alpha=0.8, linestyle=':',
             label='Coast idx')

    ax2.axhline(0, color='#888888', linewidth=0.8, linestyle='-')

    ax_tel.set_ylabel('Throttle / Brake [%]', color='black')
    ax2.set_ylabel('m/s²  /  Physical indices', color='black')
    ax2.tick_params(colors='black')
    ax_tel.set_xlabel('Distance [m]', color='black')

    for sp in ax2.spines.values():
        sp.set_color(style['spinecolor'])

    lines1, labels1 = ax_tel.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax_tel.legend(lines1 + lines2, labels1 + labels2,
                  facecolor='white', edgecolor='#cccccc',
                  labelcolor='black', fontsize=8, ncol=3, loc='upper right')

    # ── C) COLOURED TRACK MAP ─────────────────────────────────────────────────
    if 'X' in df.columns and 'Y' in df.columns:
        ax_map.set_title('Track map — states', color='black', pad=6)
        for s in labels:
            mask = df['hmm_state'] == s
            # Ensure we only scatter data if the state exists in our filtered lap
            if mask.sum() > 0:
                ax_map.scatter(df.loc[mask, 'X'], df.loc[mask, 'Y'],
                               c=label_colours[s], s=2, alpha=0.9,
                               label=labels[s])
        ax_map.set_aspect('equal')
        ax_map.set_xticks([])
        ax_map.set_yticks([])
        for sp in ax_map.spines.values():
            sp.set_visible(False)
    else:
        ax_map.set_title('Map unavailable', color='black')
        ax_map.text(0.5, 0.5, 'X/Y coordinates\nnot present',
                    ha='center', va='center', color='black',
                    transform=ax_map.transAxes)

    # ── D) TRANSITION MATRIX — merged by semantic label ───────────────────────
    # Multiple HMM states can receive the same physical label (e.g. two
    # "BRAKING" states that differ only in intensity). Keeping them as separate
    # rows/columns is misleading. We merge them into one row/column per unique
    # label using a sample-weighted average of their outgoing transitions.
    #
    # Merging formula:
    #   P(label_A → label_B) = Σ_{i∈A}  (n_i / Σ_{k∈A} n_k)  ×  Σ_{j∈B} T[i,j]
    #
    # = expected probability of moving from any state in group A to any state
    #   in group B, weighted by how often we visit each constituent state.
    from collections import defaultdict

    active_states = sorted(labels.keys())       # HMM states with ≥1 sample
    trans_full    = model.transmat_

    # Group active HMM states by their semantic label
    groups = defaultdict(list)
    for s in active_states:
        groups[labels[s]].append(s)

    unique_labels_sorted = sorted(groups.keys())
    n_merged             = len(unique_labels_sorted)
    n_samples_map        = {s: means[s]['n_samples'] for s in active_states}

    merged_trans = np.zeros((n_merged, n_merged))
    for i_idx, label_A in enumerate(unique_labels_sorted):
        states_A = groups[label_A]
        total_A  = sum(n_samples_map[s] for s in states_A)
        for j_idx, label_B in enumerate(unique_labels_sorted):
            states_B = groups[label_B]
            merged_trans[i_idx, j_idx] = sum(
                (n_samples_map[si] / total_A) * sum(trans_full[si, sj] for sj in states_B)
                for si in states_A
            )

    # Row-normalise (numerical safety after merging)
    row_sums = merged_trans.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    merged_trans /= row_sums

    short = [l[:7] for l in unique_labels_sorted]

    ax_tr.imshow(merged_trans, cmap='Blues', vmin=0, vmax=1)
    ax_tr.set_xticks(range(n_merged))
    ax_tr.set_yticks(range(n_merged))
    ax_tr.set_xticklabels(short, rotation=45, ha='right', fontsize=7, color='black')
    ax_tr.set_yticklabels(short, fontsize=7, color='black')
    ax_tr.set_title(
        f'HMM transition matrix\n({n_merged} labels, merged from {len(active_states)} states)',
        color='black', pad=6, fontsize=8)

    for i in range(n_merged):
        for j in range(n_merged):
            text_color = 'white' if merged_trans[i, j] > 0.6 else 'black'
            ax_tr.text(j, i, f'{merged_trans[i, j]:.2f}',
                       ha='center', va='center',
                       fontsize=6, color=text_color)

    # ── E) UMAP OF STATES ─────────────────────────────────────────────────────
    # UMAP (Uniform Manifold Approximation and Projection) preserves both local
    # cluster structure AND global topology — making state boundaries far more
    # legible than linear methods. Install with:  pip install umap-learn
    #
    # ── LDA alternative (uncomment to switch back) ────────────────────────────
    # from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    # y_states  = df['hmm_state'].values
    # n_classes = len(np.unique(y_states))
    # lda_comps = min(2, n_classes - 1)          # hard limit: n_classes − 1
    # lda    = LinearDiscriminantAnalysis(n_components=lda_comps)
    # X_2d   = lda.fit_transform(X, y_states)
    # var    = lda.explained_variance_ratio_
    # xlabel = f'LD1 ({var[0]*100:.1f}%)' if lda_comps >= 2 else 'LD1'
    # ylabel = f'LD2 ({var[1]*100:.1f}%)' if lda_comps >= 2 else ''
    # title  = f'LDA feature space ({lda_comps}D)'
    # ─────────────────────────────────────────────────────────────────────────
    #
    # ── PCA alternative (uncomment to switch back) ────────────────────────────
    # _pca   = PCA(n_components=2)
    # X_2d   = _pca.fit_transform(X)
    # _var   = _pca.explained_variance_ratio_
    # xlabel = f'PC1 ({_var[0]*100:.1f}%)'
    # ylabel = f'PC2 ({_var[1]*100:.1f}%)'
    # title  = 'PCA feature space (2D)'
    # ─────────────────────────────────────────────────────────────────────────

    try:
        import umap as umap_lib
        reducer = umap_lib.UMAP(n_components=2, n_neighbors=15,
                                min_dist=0.1, random_state=42)
        X_2d   = reducer.fit_transform(X)
        xlabel, ylabel, title = 'UMAP-1', 'UMAP-2', 'UMAP feature space (2D)'
    except ImportError:
        print("      [UMAP] umap-learn not installed — falling back to PCA.\n"
              "             Run:  pip install umap-learn")
        _pca   = PCA(n_components=2)
        X_2d   = _pca.fit_transform(X)
        _var   = _pca.explained_variance_ratio_
        xlabel = f'PC1 ({_var[0]*100:.1f}%)'
        ylabel = f'PC2 ({_var[1]*100:.1f}%)'
        title  = 'PCA feature space (UMAP fallback)'

    y_states = df['hmm_state'].values
    for s in range(model.n_components):
        mask = y_states == s
        if mask.sum() > 0:
            ax_pca.scatter(X_2d[mask, 0], X_2d[mask, 1],
                           c=label_colours.get(s, '#888888'),
                           s=4, alpha=0.7,
                           label=labels.get(s, str(s)))

    ax_pca.set_xlabel(xlabel)
    ax_pca.set_ylabel(ylabel)
    ax_pca.set_title(title, color='black', pad=6)

    plt.savefig(f'fig/{YEAR}_{GRAND_PRIX}_{DRIVER}_{SESSION}_laps_{N_LAPS}_f1_hmm.png', dpi=180, bbox_inches='tight',
                facecolor='white')
    print(f"\n[5/5] Plot saved → {YEAR}_{GRAND_PRIX}_{DRIVER}_{SESSION}_laps_{N_LAPS}_f1_hmm.png")
    plt.show()


def visualise_full_telemetry(df):
    """
    Full telemetry dashboard with HMM states as background colour.
    Visualises ONLY the quickest lap.
    """

    # ── ISOLATE QUICKEST LAP ──────────────────────────────────────────────────
    if 'Distance' in df.columns:
        dist_diff = df['Distance'].diff().fillna(0)
        lap_starts = np.where(dist_diff < -500)[0]
        if len(lap_starts) > 0:
            first_lap_end = lap_starts[0]
            df = df.iloc[:first_lap_end].copy()
    # ──────────────────────────────────────────────────────────────────────────

    x = df['Distance'].values if 'Distance' in df.columns else np.arange(len(df))

    # ─────────────────────────────────────────────────────────────────────────
    # Helper: paint the axis background with HMM state colours
    # ─────────────────────────────────────────────────────────────────────────
    def add_state_background(ax, x, colours, alpha=0.15):
        start_idx     = 0
        current_color = colours[0]
        for i in range(1, len(colours)):
            if colours[i] != current_color:
                ax.axvspan(x[start_idx], x[i],
                           color=current_color, alpha=alpha, lw=0, zorder=0)
                start_idx     = i
                current_color = colours[i]
        ax.axvspan(x[start_idx], x[-1],
                   color=current_color, alpha=alpha, lw=0, zorder=0)

    # ─────────────────────────────────────────────────────────────────────────
    # Figure
    # ─────────────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(4, 1, figsize=(18, 12), sharex=True,
                             gridspec_kw={'hspace': 0.25})
    fig.suptitle("Full Telemetry with HMM States (Quickest Lap Only)", fontsize=16, fontweight='bold')

    colours = df['colour'].tolist()
    for ax in axes:
        add_state_background(ax, x, colours, alpha=0.3)

    # ── 1. SPEED ──────────────────────────────────────────────────────────────
    axes[0].plot(x, df['Speed'], lw=1.6, color='black', label='Speed')
    axes[0].set_ylabel("km/h")
    axes[0].set_title("Speed")
    axes[0].grid(alpha=0.3)

    # ── 2. THROTTLE + BRAKE ───────────────────────────────────────────────────
    brake = df['Brake'].astype(float)
    if brake.max() <= 1:
        brake = brake * 100

    axes[1].plot(x, df['Throttle'], lw=1.3, label='Throttle')
    axes[1].plot(x, brake,          lw=1.3, label='Brake')
    axes[1].set_ylabel("%")
    axes[1].set_title("Throttle and Brake")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc='upper left', frameon=True)

    # ── 3. ACCELERATION ───────────────────────────────────────────────────────
    axes[2].plot(x, df['accel'], lw=1.3, label='Acceleration')
    axes[2].axhline(0, color='black', ls='--', lw=0.8)
    axes[2].set_ylabel("m/s²")
    axes[2].set_title("Longitudinal acceleration")
    axes[2].grid(alpha=0.3)
    axes[2].legend(loc='upper left', frameon=True)

    # ── 4. PHYSICAL INDICES ───────────────────────────────────────────────────
    axes[3].plot(x, df['clipping_index'],     lw=1.2, label='Clipping')
    axes[3].plot(x, df['coast_index'],        lw=1.2, label='Coast')
    axes[3].plot(x, df['engine_brake_index'], lw=1.2, label='Engine Brake')
    axes[3].axhline(0, color='black', ls='--', lw=0.8)
    axes[3].set_ylabel("Index")
    axes[3].set_xlabel("Distance [m]")
    axes[3].set_title("Physical indices")
    axes[3].grid(alpha=0.3)
    axes[3].legend(loc='upper left', frameon=True)

    # ── HMM STATE LEGEND ──────────────────────────────────────────────────────
    state_legend = []
    for lbl in sorted(df['label'].unique()):
        mask   = df['label'] == lbl
        colour = df.loc[mask, 'colour'].iloc[0]
        pct    = 100 * mask.sum() / len(df)
        state_legend.append(
            mpatches.Patch(color=colour, label=f"{lbl} ({pct:.1f}%)"))

    fig.legend(handles=state_legend, title="HMM States",
               loc='center left', bbox_to_anchor=(0.81, 0.5),
               frameon=True, fontsize=10)

    plt.subplots_adjust(left=0.05, right=0.8, top=0.92, bottom=0.08)
    plt.savefig(f"fig/{YEAR}_{GRAND_PRIX}_{DRIVER}_{SESSION}_laps_{N_LAPS}_f1_full_telemetry.png", dpi=180, bbox_inches='tight')
    print(f"\nPlot saved → {YEAR}_{GRAND_PRIX}_{DRIVER}_{SESSION}_laps_{N_LAPS}_f1_full_telemetry.png")
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 6. QUALITATIVE REPORT (extra for the write-up)
# ─────────────────────────────────────────────────────────────────────────────

def qualitative_report(df, labels, means, n_states):
    """
    Prints a text report with the mean characteristics per state,
    useful for the "Results" section of an academic paper.
    """
    print("\n" + "═" * 70)
    print("QUALITATIVE REPORT — Mean characteristics per latent state")
    print("═" * 70)

    total = len(df)
    for s in sorted(means.keys()):
        m   = means[s]
        lab = labels[s]
        pct = m['n_samples'] / total * 100
        br  = m['brake_mean'] * 100 if m['brake_mean'] <= 1 else m['brake_mean']
        print(f"\n  [{s}] {lab}  ({pct:.1f}% of the lap, "
              f"{m['n_samples']} samples)")
        print(f"       Throttle:   {m['throttle_mean']:>6.1f}%")
        print(f"       Brake:      {br:>6.1f}%")
        print(f"       Accel:      {m['accel_mean']:>+6.2f} m/s²")
        print(f"       Speed:      {m['speed_mean']:>6.1f} km/h")
        print(f"       Clip index: {m['clipping_mean']:>+7.3f}")
        print(f"       Coast idx:  {m['coast_mean']:>+7.3f}")

        # Physical annotations
        if lab == 'SUPER-CLIPPING':
            print("       ► Full throttle but decelerating → electrical energy depleted!")
        elif lab == 'LIFT AND COAST':
            print("       ► No pedal input + deceleration → energy saving before braking zone")
        elif lab == 'BRAKING':
            print("       ► Maximum hydraulic deceleration combined with engine braking")

    print("\n" + "═" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':

    # 1. Load data
    #    N_LAPS controls how many laps are used to fit the HMM.
    #    Increasing this number gives the model more data and tends to
    #    produce more robust state boundaries, at the cost of longer
    #    training time. Set N_LAPS = None to use every available quick lap.
    tel, laps, session, lap_lengths = load_telemetry(
        DRIVER, YEAR, GRAND_PRIX, SESSION, CACHE_DIR, n_laps=N_LAPS
    )

    # 2. Feature engineering
    df, feature_cols = feature_engineering(
        tel, smooth_window=SMOOTH_WINDOW, lag_features=LAG_FEATURES
    )

    # 3. Train HMM
    #    lap_lengths is forwarded so hmmlearn treats each lap as an
    #    independent observation sequence, preventing spurious transitions
    #    between the end of one lap and the start of the next.
    model, scaler, states, X = train_hmm(
        df, feature_cols, lap_lengths, n_states=N_STATES
    )

    # 4. Automatic labelling
    labels, label_colours, means, palette = automatic_labelling(
        df, N_STATES, feature_cols
    )

    # 5. Report and visualisation
    qualitative_report(df, labels, means, N_STATES)

    visualise(
        df, labels, label_colours, palette, means,
        DRIVER, GRAND_PRIX, YEAR, SESSION, laps['LapTime'].iloc[0],
        model, feature_cols, scaler, X
    )

    visualise_full_telemetry(df)
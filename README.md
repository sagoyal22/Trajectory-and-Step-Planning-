<h1 align="center">Trajectory & Step Planning</h1>
<p align="center"><strong>Reconstructing human movement from accelerometer and gyroscope measurements.</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3-3776AB?logo=python&amp;logoColor=white" />
  <img alt="NumPy" src="https://img.shields.io/badge/NumPy-Numerical%20Computing-013243?logo=numpy&amp;logoColor=white" />
  <img alt="Pandas" src="https://img.shields.io/badge/Pandas-Sensor%20Data-150458?logo=pandas&amp;logoColor=white" />
  <img alt="Matplotlib" src="https://img.shields.io/badge/Matplotlib-Visualization-2459A8" />
  <img alt="Method" src="https://img.shields.io/badge/Method-Inertial%20Dead%20Reckoning-058477" />
</p>

## Overview

This project analyzes motion sensor recordings to detect walking steps, estimate heading changes and reconstruct a two-dimensional walking trajectory. It explores how sensor noise affects numerical integration, and combines accelerometer-based step detection with gyroscope-based orientation estimation to infer movement without GPS.

The repository contains four Python analysis scripts and four CSV datasets. The methods are lightweight, interpretable signal-processing algorithms rather than trained machine-learning models.

## Results at a glance

![Data-derived plots of integration drift, step detection, relative heading and estimated walking trajectory](docs/sensor-analysis.svg)

*The figure was recalculated from the checked-in datasets. The combined trajectory analysis uses nanosecond-to-second timestamp conversion, which is missing from the current trajectory script. The estimated path is not a validated ground-truth trajectory.*

| Dataset | Samples | Analysis result |
| --- | ---: | --- |
| Acceleration | 201 | Integrated distance: 26.95 m (actual acceleration) vs. 32.49 m (noisy acceleration) |
| Walking | 4,407 | 37 detected step peaks |
| Turning | 4,660 | 8 detected angular-bin transitions |
| Walking and turning | 9,626 | 82 detected steps after correcting timestamp units |

**Total: 18,894 samples.** Results are numerical recalculations using the source algorithms, not ground-truth accuracy measurements.

## Signal processing pipeline

```mermaid
flowchart TD
    D["Timestamped sensor CSV"] --> T["Sort / normalize timestamps"]
    T --> A["3-axis acceleration"]
    T --> G["3-axis angular velocity"]
    A --> M["Acceleration magnitude"]
    M --> S["EWMA smoothing"]
    S --> P["Threshold + local peak + minimum interval"]
    P --> ST["Detected step timestamps"]
    G --> AX["Select heading axis"]
    AX --> GS["EWMA smoothing"]
    GS --> I["Integrate angular velocity"]
    I --> H["Relative heading"]
    ST --> F["Step-wise position updates"]
    H --> F
    F --> O["Estimated 2D trajectory"]
```

## Engineering and analytical methods

### 1. Quantifying integration drift

**Source:** [data_analysis.py](data_analysis.py) · **Dataset:** [ACCELERATION.csv](ACCELERATION.csv)

Acceleration measurements are numerically integrated to estimate velocity and then integrated again to estimate distance. The analysis compares clean and noisy signals under the same discrete integration scheme.

```math
v_k = \sum_{i=0}^{k} a_i \Delta t_i
\qquad
d_k = \sum_{i=0}^{k} v_i \Delta t_i
```

| Measurement | Final integrated distance |
| --- | ---: |
| Actual acceleration | 26.9535 m |
| Noisy acceleration | 32.4933 m |
| Absolute difference | 5.5398 m |

This illustrates how measurement errors can accumulate when integrating noisy acceleration twice. The script also produces raw acceleration, velocity and distance comparison plots.

### 2. Step detection from accelerometer signals

**Source:** [steps.py](steps.py) · **Dataset:** [WALKING.csv](WALKING.csv)

The three-axis acceleration vector is converted into a scalar magnitude:

```math
a_k = \sqrt{a_{x,k}^{2}+a_{y,k}^{2}+a_{z,k}^{2}}
```

An exponentially weighted moving average (EWMA) reduces short-term fluctuations:

```math
s_k = \alpha a_k + (1-\alpha)s_{k-1}
\qquad \alpha=0.2
```

A step is detected when the smoothed signal is a strict local maximum, exceeds 13 m/s² and occurs more than 0.4 seconds after the previous detection.

```mermaid
flowchart LR
    A["Acceleration axes"] --> B["Magnitude"]
    B --> C["EWMA"]
    C --> D{"Local maximum above threshold?"}
    D -->|No| E["Continue scanning"]
    D -->|Yes| F{"Minimum time elapsed?"}
    F -->|No| E
    F -->|Yes| G["Record step"]
```

The walking dataset yields 37 step detections with these parameters. The combined trajectory script instead uses a data-dependent threshold and a 0.3-second minimum interval.

### 3. Heading estimation and turn detection

**Source:** [direction.py](direction.py) · **Dataset:** [TURNING.csv](TURNING.csv)

The turning script converts nanosecond timestamps to seconds, smooths the z-axis gyroscope signal using EWMA and integrates angular velocity to estimate relative orientation.

```math
\theta_k = \sum_{i=0}^{k} \omega_i^{\text{smooth}}\Delta t_i
```

Turn detection tracks changes in the rounded heading bin:

```math
b_k = \operatorname{round}\left(\frac{\theta_k^{\circ}}{90}\right)
```

When the bin changes, the script records the time and signed angular change. Positive and negative changes are labeled counter-clockwise and clockwise, respectively, according to the script's coordinate convention.

Eight angular-bin transitions are detected in the supplied turning dataset. These are heuristic events, not independently verified 90-degree turns; threshold crossings or noise near a bin boundary can affect the result.

### 4. Step-wise pedestrian dead reckoning

**Source:** [trajectory.py](trajectory.py) · **Dataset:** [WALKING_AND_TURNING.csv](WALKING_AND_TURNING.csv)

The combined pipeline sorts sensor readings by timestamp and fuses step events with relative heading.

Unlike the standalone step detector, it estimates a threshold using the median and 90th percentile of smoothed acceleration:

```math
T = \frac{P_{50}+P_{90}}{2}
```

For heading, it selects the gyroscope axis with the largest standard deviation, smooths the signal and integrates it. The initial heading is set to 90 degrees. At each detected step, the estimated position advances by a fixed one-meter stride:

```math
x_{k+1}=x_k+L\cos(\theta_k)
\qquad
y_{k+1}=y_k+L\sin(\theta_k)
```

where $L=1$ m and $\theta_k$ is the heading at the detected step timestamp.

With elapsed time converted to seconds, the combined dataset gives:

| Parameter / output | Value |
| --- | ---: |
| Recording duration | 48.47 s |
| Median-based sampling rate | 198.59 Hz |
| Adaptive step threshold | 11.06 m/s² |
| Selected gyroscope axis | z |
| Detected steps | 82 |
| Assumed cumulative step distance | 82 m |
| Estimated endpoint relative to start | (-1.16, -0.15) m |

The near-start endpoint is an outcome of the estimated trajectory, not evidence of verified positioning accuracy.

## Data and repository structure

```text
Trajectory-and-Step-Planning-/
├── ACCELERATION.csv          Clean and noisy acceleration comparison
├── WALKING.csv               Walking sensor recording
├── TURNING.csv               Turning sensor recording
├── WALKING_AND_TURNING.csv   Combined motion recording
├── data_analysis.py          Double integration and noise analysis
├── steps.py                  EWMA + peak-based step detection
├── direction.py              Gyroscope integration and turn detection
├── trajectory.py             Combined step / heading reconstruction
├── docs/
│   └── sensor-analysis.svg   Data-derived documentation figure
└── README.md
```

The three motion datasets contain timestamp, three accelerometer axes, three gyroscope axes and magnetometer columns. The implemented movement estimation uses accelerometer and gyroscope data; the magnetometer is not used for heading correction.

## Run locally

Install Python 3 and the numerical/plotting dependencies:

```bash
git clone https://github.com/sagoyal22/Trajectory-and-Step-Planning-.git
cd Trajectory-and-Step-Planning-
python -m pip install numpy pandas matplotlib
```

Run the independent analyses from the repository root:

```bash
python data_analysis.py
python steps.py
python direction.py
```

### Important: timestamp units in the combined trajectory script

The motion CSV timestamps are in nanoseconds. The current `trajectory.py` subtracts the initial timestamp but does not divide by one billion, so its reported sampling rate, step-spacing logic and gyroscope integration have inconsistent units.

To reproduce the time-corrected approach documented above, normalize elapsed time in the trajectory script before calculating the sampling rate or integrating:

```python
t_ns = df["timestamp"].to_numpy()
t = (t_ns - t_ns[0]) / 1e9
```

Then run:

```bash
python trajectory.py
```

The documentation figure was generated by recalculating the existing algorithms with this correction. The original Python scripts and datasets have been preserved unchanged.

## Limitations and future improvements

- The step detector is threshold-based and has not been validated against manually labeled step counts.
- The fixed one-meter stride is an assumption; estimating individual stride length would improve distance estimates.
- Integrated gyroscope measurements accumulate drift and do not provide absolute compass heading.
- Selecting a dominant gyroscope axis assumes a suitable sensor orientation; device rotations can violate this assumption.
- Turn-bin transitions do not necessarily correspond to complete physical 90-degree turns.
- Future extensions could add bias calibration, orientation-aware sensor fusion, magnetometer correction, labeled evaluation data and automated tests.

## Skills demonstrated

Time-series analysis · Digital signal processing · Numerical integration · Inertial sensor processing · Python data analysis · Data visualization · Pedestrian dead reckoning

Developed by [Saniya Goyal](https://github.com/sagoyal22).

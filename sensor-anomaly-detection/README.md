# Sensor Anomaly Detection for Industrial IoT

Detecting machine failures early from a single temperature sensor, and comparing which detectors are practical to run on an edge device.

![Detections](results/detections.png)

## Problem

Industrial machines often have cheap sensors but no labelled failure data. A useful detector must learn what "normal" looks like on its own, raise alerts early, avoid flooding operators with false alarms, and ideally be small enough to run on the device itself.

## Data

Real data from the [Numenta Anomaly Benchmark (NAB)](https://github.com/numenta/NAB): `machine_temperature_system_failure.csv`.
22,695 readings from a temperature sensor on a large industrial machine, one every 5 minutes, December 2013 to February 2014. NAB provides 4 labelled anomaly windows, including a planned shutdown and a catastrophic system failure.

## Approach

All models are **unsupervised** and trained **only on the first 7 days**, which contain no labelled anomalies. This mimics a sensor that learns normal behaviour after installation. Each reading is turned into a 1-hour sliding window (12 readings).

| Detector | Idea |
|---|---|
| Rolling z-score | How far is the current reading from the last day's mean? Statistical baseline. |
| Isolation Forest | Anomalies are easy to isolate with random splits. Uses window features: mean, std, trend, range, last change. |
| Autoencoder | A small neural net (12→6→3→6→12) learns to compress and rebuild normal windows. High reconstruction error = anomaly. |

An alert fires when a score exceeds the 99.5th percentile of that model's training scores. Alerts within 1 hour of each other are merged into one event.

## Results

| Detector | Windows detected | False alarm events | Model size | Latency / window |
|---|---|---|---|---|
| Rolling z-score | 2 / 4 | 35 | ~0 KB | 0.009 ms |
| Isolation Forest | 3 / 4 | **14** | 1,027 KB | 3.9 ms |
| Autoencoder | 3 / 4 | 35 | **17 KB** | 0.14 ms |

Full numbers, including point-level precision/recall and how long after each window began the first alert fired, are in `results/metrics.json`. Latency is measured on a laptop CPU, one window at a time.

## What the results show

- **Isolation Forest gives the cleanest alerts** (fewest false alarms) but is about 60× larger than the autoencoder, which matters on a microcontroller.
- **The autoencoder is the best edge candidate**: 17 KB and sub-millisecond inference, but it raises too many false alarms as configured.
- **Most autoencoder false alarms come from distribution shift.** After mid-December the machine runs hotter (~100°) than in the training week (~80°). The model never saw that range, so it flags normal operation as anomalous. A single week of training data is not representative.
- **Slow failures are hard.** The final window is a gradual temperature decline before failure. A 1-hour window barely sees the change, so all detectors alert late, near the bottom of the drop.
- Point-level recall is low for all methods because NAB windows are about 2 days wide, while alerts are short. Window-level detection is the more meaningful metric here.

## Next steps

- Retrain periodically (or use online learning) to handle drift in normal operating range
- Add multi-scale windows (1 hour + 1 day) to catch slow degradations
- Tune thresholds with an alert budget (e.g. at most 1 false alarm per week)
- Quantize the autoencoder and test on a real edge device (e.g. Raspberry Pi or ESP32 with TensorFlow Lite Micro)

## Run it

```bash
pip install -r requirements.txt
python src/detect.py
```

Outputs go to `results/` (`metrics.json`, `detections.png`). Runs in under a minute on a laptop.

## Structure

```
data/      NAB sensor CSV + labelled anomaly windows
src/       detect.py: features, 3 detectors, evaluation, edge profiling, plots
results/   metrics and figure
```

## Acknowledgements

Data and labels: Numenta Anomaly Benchmark, Lavin & Ahmad (2015), "Evaluating Real-time Anomaly Detection Algorithms – the Numenta Anomaly Benchmark."

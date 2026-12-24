# 🚆 RailSmart: Train Travel-Time Prediction

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-f37626)

RailSmart uses the Indian Railways timetable to predict **how many minutes a train is scheduled to take from one station to the next**. It uses classical machine learning (regression) with scikit-learn.

## Results at a glance

| Question | Best model | Average error (MAE) | R² |
| --- | --- | --- | --- |
| How well does it work on trains it has **never seen**? | Extra Trees + Boosting | **7.66 min** | **0.933** |
| How well does it work on trains it **already knows**? | Extra Trees + Boosting | **7.30 min** | **0.937** |

These scores are from the test data, which is not used to train the models or to choose the best one. For comparison, always guessing the median time gives an error of about 33 minutes.

> **Note:** the data has *scheduled* times, not actual running times. This project predicts planned travel time, **not train delays**.

## Contents

1. [Project structure](#project-structure)
2. [Dataset](#dataset)
3. [Data cleaning](#1-data-cleaning)
4. [EDA](#2-exploratory-data-analysis-eda)
5. [Features](#3-features)
6. [Model training](#4-model-training)
7. [Results](#5-results)
8. [How to run](#how-to-run)
9. [Limitations and future work](#limitations-and-future-work)

## Project structure

```text
RailSmart/
├── data/
│   ├── train_routes_Sep2024.csv    # every stop of every train
│   └── station_zone.csv            # railway zone of each station
├── notebooks/
│   ├── 1_unseen_trains.ipynb       # test on trains the model has never seen
│   └── 2_known_trains.ipynb        # test on trains the model already knows
├── images/                         # charts used in this README
├── requirements.txt
└── README.md
```

Both notebooks follow the same five parts: **load → clean → EDA → train → results**.

## Dataset

| File | Rows | What it contains |
| --- | --- | --- |
| `train_routes_Sep2024.csv` | 85,055 | Train number and name, station, distance from the start, arrival and departure time |
| `station_zone.csv` | 4,735 | Station code and its railway zone |

The timetable covers **3,892 trains** and **4,735 stations**.

---

## 1. Data cleaning

Each raw row is one *stop*. The model needs one row per *segment*, which is the journey between two consecutive stations.

| Step | What we do | Why |
| --- | --- | --- |
| 1 | Check for duplicates and missing values | There are no duplicates. Only 7 station names are missing, and we do not use them. |
| 2 | Convert times like `09:05 AM` to minutes after midnight | Text cannot be subtracted, but numbers can |
| 3 | Sort the stops of each train and bring in the previous station | A segment needs a start and an end |
| 4 | Calculate travel time = arrival − previous departure | This is the target we predict |
| 5 | Adjust for midnight (`% 1440`) | 11:50 PM to 12:10 AM should be 20 minutes |
| 6 | Remove segments that cannot be used | See below |

**How many rows are left?**

| Stage | Rows |
| --- | --- |
| Raw stops | 85,055 |
| Segments (the first stop of each train has no previous station) | 81,163 |
| After removing segments with a travel time of 0 | 75,343 |
| After removing segments with a wrong distance or a time above 12 hours | **75,335** |

The segments with a travel time of 0 come from **343 trains that show the same clock time at every stop**. Those times are not real, so they cannot be used.

Notebook 1 also removes 2 segments longer than 500 km, which leaves 75,333.

## 2. Exploratory Data Analysis (EDA)

**Route length:** a train makes about 22 stops on average.

![Number of stops and distance](images/eda_stops_and_distance.png)

**Busiest stations:** Kanpur Central, Vadodara and Surat appear in the most routes.

![Top 15 stations](images/eda_top_stations.png)

**Railway zones:** SCR and NR have the most stops.

![Stops by railway zone](images/eda_zones.png)

**Travel time:** half of the segments take 37 minutes or less. Travel time rises almost in a straight line with distance, so distance is the strongest clue.

![Travel time and distance](images/eda_travel_time.png)

## 3. Features

| Feature | Unseen trains (Notebook 1) | Known trains (Notebook 2) |
| --- | :---: | :---: |
| Segment distance, and distance from the first station | ✅ | ✅ |
| Departure hour | ✅ | ✅ |
| Stop number, total stops and stops left | ✅ | ✅ |
| Train type (Rajdhani, Express, ...) | ✅ | ✅ |
| Number series (first two digits of the train number) | ✅ | ✅ |
| Start and end railway zone | ✅ | ✅ |
| Start station, end station and station pair | ✅ | ✅ |
| Full train number and train name | | ✅ |

**Why "stops left" is useful:** the last segment of a route is given about 1.56 minutes per km, while the other segments get about 1.0. Timetables often add spare time just before the last stop.

**No data leakage:** arrival time and speed are never used as features, because the target is calculated from them.

## 4. Model training

**Preparing the features**

| Columns | What we do |
| --- | --- |
| Numbers | Scale them to a similar range |
| Short lists (train type, number series, zones) | One-hot encode: one 0/1 column per category |
| Long lists (stations, station pair, train number and name) | Target encode: replace each value with its average travel time in the training data |

The target-encoding averages come only from the training data, so the validation and test answers stay hidden.

**Splitting the data**

| | Notebook 1: unseen trains | Notebook 2: known trains |
| --- | --- | --- |
| Training | 64% | 70% |
| Validation (to choose the best model) | 16% | 15% |
| Test (one final check) | 20% | 15% |
| Method | By train number, so a train is in only one set | Random rows, so a train can be in all sets |

**Models compared:** Linear Regression, Ridge Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, and the average of the last two (**Extra Trees + Boosting**). A median baseline shows what simple guessing would give.

**Metrics**

- **MAE:** average error in minutes. Lower is better.
- **RMSE:** like MAE, but large errors count more. Lower is better.
- **R²:** how much of the variation is explained. Closer to 1 is better.

## 5. Results

### Notebook 1: unseen trains

The models are first compared on the validation set:

| Model | MAE (min) | RMSE (min) | R² |
| --- | --- | --- | --- |
| **Extra Trees + Boosting** | **7.42** | **12.77** | **0.934** |
| Extra Trees | 7.51 | 13.12 | 0.930 |
| Random Forest | 7.52 | 13.06 | 0.931 |
| Gradient Boosting | 7.69 | 13.00 | 0.932 |
| Decision Tree | 9.21 | 15.67 | 0.901 |
| Ridge Regression | 10.94 | 16.73 | 0.887 |
| Linear Regression | 10.94 | 16.73 | 0.887 |
| Median Baseline | 32.34 | 51.94 | -0.090 |

![Model comparison for unseen trains](images/unseen_model_comparison.png)

The best model is then checked once on the test set:

| Model | MAE (min) | RMSE (min) | R² |
| --- | --- | --- | --- |
| **Extra Trees + Boosting (final test)** | **7.66** | **13.25** | **0.933** |

Each dot below is one segment. Dots close to the red line are good predictions.

<img src="images/unseen_actual_vs_predicted.png" alt="Actual vs predicted for unseen trains" width="480">

Most errors are close to 0:

![Prediction errors for unseen trains](images/unseen_errors.png)

### Notebook 2: known trains

Validation set:

| Model | MAE (min) | RMSE (min) | R² |
| --- | --- | --- | --- |
| **Extra Trees + Boosting** | **7.49** | **12.91** | **0.936** |
| Extra Trees | 7.53 | 13.17 | 0.934 |
| Random Forest | 7.62 | 13.29 | 0.933 |
| Gradient Boosting | 7.76 | 13.22 | 0.933 |
| Decision Tree | 9.26 | 16.00 | 0.902 |
| Ridge Regression | 10.93 | 17.10 | 0.889 |
| Linear Regression | 10.93 | 17.10 | 0.889 |
| Median Baseline | 33.10 | 53.62 | -0.096 |

![Model comparison for known trains](images/known_model_comparison.png)

Final check on the test set:

| Model | MAE (min) | RMSE (min) | R² |
| --- | --- | --- | --- |
| **Extra Trees + Boosting (final test)** | **7.30** | **12.41** | **0.937** |

<img src="images/known_actual_vs_predicted.png" alt="Actual vs predicted for known trains" width="480">

95% of the predictions are within about 25 minutes of the timetable:

![Prediction errors for known trains](images/known_errors.png)

### What we learned

- **Distance matters most, and the station pair comes next.** Knowing how long trains usually take between two stations helps the model a lot.
- **Groups of trees work best.** Extra Trees, Random Forest and Gradient Boosting are far ahead of the linear models.
- **The two scores answer different questions.** Known trains are an easier test, so the two notebooks should not be ranked against each other.

---

## How to run

You need Python 3.12 and Jupyter (or VS Code with the Jupyter extension). Open a terminal in the project folder and run:

```bash
pip install -r requirements.txt
jupyter notebook
```

Open a notebook from the `notebooks/` folder and choose **Run All**. Each notebook takes a few minutes. The results are already saved in the notebooks, so you can also read them without running anything.

## Limitations and future work

- **No real delays.** The timetable only has planned times. Predicting delays needs records of actual arrival and departure times, and is the natural next step.
- **Trains are unseen, but tracks mostly are not.** In Notebook 1, about 88% of the test segments join two stations that another train in the training data also connects. The average error is 7.46 minutes for those and 9.15 minutes for completely new station pairs.
- **Train type is approximate.** It comes from the train name, and about 19% of segments have no clear type.

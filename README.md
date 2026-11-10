
# Football Expected Goals (xG) - Data Mining Project

## Overview

This project explores the application of Data Mining and Machine Learning
techniques to football analytics, focusing on the estimation of Expected
Goals (xG) and its application to player scouting.

The objective is to predict the probability of a shot resulting in a goal
based on its characteristics and context.

## Research Objectives

- Analyse football event data and identify relevant shot characteristics.
- Develop machine learning models to estimate Expected Goals (xG).
- Compare different families of classification algorithms.
- Evaluate the impact of feature selection and preprocessing.
- Conduct an ablation study to assess the importance of different features.
- Explore the application of xG predictions to player scouting.

## Dataset

The project uses the public Wyscout Soccer Match Event Dataset.

Source:
https://figshare.com/collections/Soccer_match_event_dataset/4415000

Scientific reference:
Pappalardo et al. (2019).
A public data set of spatio-temporal match events in soccer competitions.
Scientific Data.

https://doi.org/10.1038/s41597-019-0247-7

The initial analysis focuses on the English Premier League
2017/2018 season.

## Project Structure

football-xg/
    data/
        raw/
        processed/
    src/
        01_explore_data.py
    results/
    requirements.txt
    README.md

## Installation

Install the required Python libraries:

    pip install -r requirements.txt

## Usage

Place the original dataset files in data/raw/.

Run the initial data exploration:

    python src/01_explore_data.py

## Methodology

1. Data exploration
2. Data preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering and selection
5. Model training
6. Model evaluation
7. Ablation study
8. Scouting analysis
9. Conclusions

## Planned Models

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)

## Planned Evaluation Metrics

- ROC-AUC
- PR-AUC
- Log Loss
- Brier Score
- Precision, Recall and F1-score

## Reproducibility

Random seed: 42

Software versions, experimental configurations and validation procedures
will be documented throughout the project.

## Project Status

In development - Initial data exploration.

## Author

Data Mining - Individual Final Project

# TSP

A Python demonstration that compares different approaches to the Traveling Salesman Problem (TSP) on randomly generated cities.

## Overview

The project generates 20 random two-dimensional cities using NumPy and calculates a closed route for each of four methods:

- Nearest Neighbor
- KNN-based nearest neighbor selection
- K-Means clustering followed by Nearest Neighbor
- Logistic Regression with a nearest-unvisited-city fallback

The script prints the total distance produced by each method and displays route plots and a comparison bar chart.

## Features

- Deterministic random city generation with a fixed NumPy seed
- Euclidean distance and total route distance calculations
- Four route construction methods
- Matplotlib visualizations for all routes
- Bar chart comparison of route distances

## Technologies Used

- Python
- NumPy
- Matplotlib
- scikit-learn

## Installation

Run these steps from a terminal:

```powershell
cd $env:USERPROFILE\Desktop\TSP
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy matplotlib scikit-learn
```

## Execution

With the virtual environment activated, run:

```powershell
python TSPML.py
```

The terminal will print the distance calculated by each method. Matplotlib will open plot windows for the Nearest Neighbor, KNN, K-Means, and Logistic Regression routes, followed by a comparison graph.

## Project Structure

```text
TSP/
|-- TSPML.py
|-- TSPML_FINAL.pdf
|-- README.md
`-- .gitignore
```

- `TSPML.py` contains the city generation, route algorithms, distance calculations, and visualizations.
- `TSPML_FINAL.pdf` contains PDF documentation for the project.

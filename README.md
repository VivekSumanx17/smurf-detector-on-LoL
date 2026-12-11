# Smurf Detection System for League of Legends

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Random%20Forest-green)

## Overview

A machine learning-based system designed to identify potential smurfing behavior in League of Legends by analyzing early-game performance statistics.

The system uses a Random Forest Classifier to categorize team performance into three skill tiers: Low, Medium, and High. It identifies suspicious performance patterns by comparing predicted skill levels with expected performance levels.

The project also provides an interactive Streamlit dashboard for individual predictions, batch analysis, and prediction probability visualization.

## Live Demo

[Launch Streamlit Application](https://viveksumanx17-smurf-detector-on-lol-streamlit-demo-cp1g6b.streamlit.app/)

## Problem Statement

Smurfing occurs when experienced or highly skilled players use lower-ranked accounts to compete against less experienced players.

This behavior can negatively impact:

- Fair matchmaking.
- Competitive balance.
- Player experience.
- Ranking system reliability.

Identifying such behavior manually can be difficult due to the large number of matches and variations in player performance.

This project explores a machine learning approach to identifying unusually high performance patterns from match statistics.

## Proposed Solution

The proposed system processes early-game statistics, extracts relevant performance features, and uses supervised machine learning to predict team skill tiers.

The predicted performance tier and associated probabilities are used to flag potentially suspicious teams for further investigation.

## Key Features

### Machine Learning

- Random Forest classification.
- Match data preprocessing.
- Feature extraction and engineering.
- Performance-based skill tier classification.
- Synthetic performance labels.
- Prediction probability estimation.
- Model serialization and reuse.

### Smurf Detection

- Identification of unusually high performance.
- Comparison between expected and predicted skill tiers.
- Probability-based suspicious behavior flagging.
- Batch detection using CSV files.
- Export of flagged results.

### Interactive Dashboard

- User-friendly Streamlit interface.
- Manual match statistics input.
- Individual team performance prediction.
- Batch CSV analysis.
- Prediction probability visualization.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| Scikit-Learn | Machine learning and evaluation |
| Pandas | Data processing and manipulation |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Git & GitHub | Version control |
| Streamlit Community Cloud | Application hosting |

## System Architecture

```mermaid
flowchart TD
    A[League of Legends Match Dataset] --> B[Data Preprocessing]
    B --> C[Team-Level Feature Extraction]
    C --> D[Performance-Based Label Generation]
    D --> E[Feature Scaling]
    E --> F[Random Forest Training]
    F --> G[Model Evaluation]
    G --> H[Saved Model]
    H --> I[Streamlit Dashboard]
    I --> J[Skill Tier Prediction]
    J --> K[Potential Smurf Detection]
```

## Dataset

The project uses a League of Legends match dataset available on Kaggle.

**Dataset Link:**

[League of Legends Dataset](https://www.kaggle.com/datasets/keerthivasankannan/lol-dataset)

The dataset contains gameplay statistics associated with the blue and red teams.

The preprocessing pipeline transforms match-level records into team-level observations suitable for machine learning.

## Feature Engineering

The model analyzes 13 gameplay features:

| Feature | Description |
|---------|-------------|
| Kills | Total enemy eliminations |
| Deaths | Total team deaths |
| Assists | Total team assists |
| TowersDestroyed | Number of destroyed towers |
| TotalGold | Total gold accumulated |
| AvgLevel | Average team level |
| TotalExperience | Total experience gained |
| TotalMinionsKilled | Number of minions killed |
| TotalJungleMinionsKilled | Number of jungle monsters killed |
| GoldDiff | Gold difference between teams |
| ExperienceDiff | Experience difference between teams |
| CSPerMin | Creep score per minute |
| GoldPerMin | Gold earned per minute |

These features provide information about combat efficiency, resource management, objective control, and overall team performance.

## Machine Learning Approach

### Algorithm: Random Forest Classifier

Random Forest is an ensemble learning algorithm that combines multiple decision trees to generate classification predictions.

It was selected because of its ability to:

- Capture nonlinear relationships.
- Process multiple gameplay features.
- Handle complex performance patterns.
- Provide feature importance scores.
- Reduce overfitting compared with individual decision trees.

### Model Configuration

| Parameter | Value |
|-----------|-------|
| Algorithm | Random Forest Classifier |
| Number of Trees | 200 |
| Training Data | 80% |
| Testing Data | 20% |
| Random State | 42 |
| Feature Scaling | StandardScaler |
| Number of Features | 13 |
| Output Classes | Low, Medium, High |

### Output Classes

| Skill Tier | Description |
|------------|-------------|
| Low | Relatively low team performance |
| Medium | Moderate team performance |
| High | Relatively high team performance |

The training pipeline generates performance-based labels using a calculated score and divides observations into three quantile-based categories.

## Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Feature importance

### Confusion Matrix

The confusion matrix visualizes the relationship between actual performance labels and predicted performance categories.

![Confusion Matrix](confusion_matrix.png)

### Feature Importance

Feature importance helps identify which gameplay statistics contribute most strongly to model predictions.

![Feature Importance](feature_importances.png)

## Project Structure

```text
smurf-detector-on-LoL/
│
├── models/
│   └── rank_clf.joblib
│
├── data/                         # Local dataset directory
│   └── matches.csv
│
├── .devcontainer/
├── smurf_pipeline.py
├── detect_smurfs.py
├── generate_synthetic.py
├── streamlit_demo.py
├── confusion_matrix.png
├── feature_importances.png
├── requirements.txt
├── runtime.txt
├── .gitignore
└── README.md
```

### File Description

| File | Description |
|------|-------------|
| smurf_pipeline.py | Data processing, model training and evaluation |
| detect_smurfs.py | Suspicious performance detection |
| generate_synthetic.py | Synthetic data generation |
| streamlit_demo.py | Interactive Streamlit dashboard |
| rank_clf.joblib | Serialized trained model and scaler |
| confusion_matrix.png | Model evaluation visualization |
| feature_importances.png | Feature importance visualization |
| requirements.txt | Python dependencies |
| runtime.txt | Deployment runtime configuration |

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/VivekSumanx17/smurf-detector-on-LoL.git
```

### 2. Navigate to the Project Directory

```bash
cd smurf-detector-on-LoL
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare the Dataset (For Model Training)

Download the dataset from Kaggle.

Create a directory named `data` and place the compatible match dataset inside it as `matches.csv`.

```text
data/matches.csv
```

## Running the Project

### Train the Machine Learning Model

```bash
python smurf_pipeline.py
```

This script performs:

- Dataset loading.
- Data preprocessing.
- Team-level feature extraction.
- Performance label generation.
- Model training.
- Model evaluation.
- Model serialization.

The trained model and scaler are saved to:

```text
models/rank_clf.joblib
```

### Run Smurf Detection

```bash
python detect_smurfs.py
```

### Launch the Streamlit Dashboard

```bash
streamlit run streamlit_demo.py
```

Open the application in your browser:

```text
http://localhost:8501
```

If the saved model is available and compatible with the installed dependencies, the dashboard can be launched without retraining.

## How It Works

1. The user enters team performance statistics or uploads a compatible CSV file.
2. Input features are processed using the saved preprocessing configuration.
3. The Random Forest model predicts the performance tier.
4. Prediction probabilities are calculated.
5. Predicted performance is compared with the expected skill tier.
6. Suspicious performance patterns are flagged for further analysis.

## Real-World Applications

- Competitive gaming analytics.
- Matchmaking quality improvement.
- Esports performance analysis.
- Suspicious gameplay pattern identification.
- Player and team performance monitoring.
- Machine learning research in gaming.

## Limitations

- The model primarily analyzes team-level statistics rather than individual player behavior.
- Training labels are derived from gameplay performance instead of verified player rankings.
- Some input features are also used to construct the training labels, which may inflate apparent evaluation performance.
- High performance does not necessarily indicate smurfing.
- Prediction probabilities should not be interpreted as verified probabilities of smurfing.
- The system is an experimental machine learning prototype and should not be used independently to penalize players.

## Future Improvements

- Integration with the Riot Games API.
- Individual player-level classification.
- Training with verified player rank and account history.
- Improved validation using match-level data splitting.
- Comparison with XGBoost and LightGBM.
- Advanced anomaly detection techniques.
- Explainable AI using SHAP.
- Historical player performance tracking.
- Improved model probability calibration.
- Real-time match analysis.

## Deployment

The interactive dashboard is hosted on Streamlit Community Cloud.

To deploy this project:

1. Fork or clone the repository.
2. Sign in to Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select the repository.
5. Set the main application file to `streamlit_demo.py`.
6. Ensure `requirements.txt` and the trained model are available.
7. Deploy the application.

## Author

**Vivek Suman**

Passionate about Machine Learning, Artificial Intelligence, Software Development, and building practical technology solutions.

- GitHub: [VivekSumanx17](https://github.com/VivekSumanx17)
- Portfolio: [Developer Portfolio](https://portfolio-zeta-mauve-y8av122bey.vercel.app/)

## Disclaimer

This project was developed for educational and research purposes.

It is an independent project and is not affiliated with, endorsed by, or sponsored by Riot Games.

League of Legends is the property of Riot Games.

---

If you find this project useful, consider giving the repository a star.

**Designed and Developed by Vivek Suman**

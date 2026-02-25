# Vibe Classifier

A machine learning project that classifies short scene descriptions into vibe categories: Cozy, Chaotic, Exciting, Dangerous, and Gloomy.

## How it works
Trained on 250 descriptions using TF-IDF vectorization and a Naive Bayes classifier.

## Setup
1. Clone the repo
2. Create a virtual environment: `python -m venv venv`
3. Activate it: `venv\Scripts\activate`
4. Install dependencies: `pip install scikit-learn pandas numpy`
5. Train the model: `python train.py`
6. Run the predictor: `python predict.py`
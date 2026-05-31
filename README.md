# Mining Equipment Failure Predictor

Predicts **Remaining Useful Life (RUL)** of industrial equipment using the NASA CMAPSS turbofan engine dataset — a well-established proxy for mining machinery degradation patterns.

## Tech Stack
- **Python** · **pandas** · **scikit-learn** (Random Forest)
- **Streamlit** for the interactive dashboard

## Project Structure
```
├── data/               # NASA CMAPSS dataset files
├── src/
│   ├── data_processing.py   # Data loading & RUL calculation
│   └── model.py             # Training, evaluation, persistence
├── train.py            # One-time training script
└── app.py              # Streamlit dashboard
```

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download dataset (NASA CMAPSS FD001)
# Place train_FD001.txt and test_FD001.txt in data/

# 3. Train the model
python train.py

# 4. Launch the app
streamlit run app.py
```

## Dataset
NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation).  
Download: https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data/xaut-bemq

## Model Performance (FD001 subset)
| Metric | Score |
|--------|-------|
| MAE    | ~17 cycles |
| RMSE   | ~24 cycles |

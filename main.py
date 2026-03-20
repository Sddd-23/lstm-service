from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import MinMaxScaler

app = FastAPI(title="Airline Passenger Forecaster API")

# ── Model definition (must match training code exactly) ──────────────────────
class LSTMForecaster(nn.Module):
    def __init__(self, input_size=3, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

# ── Load weights ──────────────────────────────────────────────────────────────
device = torch.device("cpu")
model  = LSTMForecaster()
model.load_state_dict(torch.load("lstm_airline_forecaster.pth", map_location=device))
model.eval()

# ── Scaler (fit on the original training range 1949-1960) ─────────────────────
# The model was trained with passengers scaled to [0,1] using the full dataset.
# We recreate the same scaler here using the known min/max of that dataset.
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(np.array([[104], [622]]))   # min and max of the airline dataset

# ── Schema ────────────────────────────────────────────────────────────────────
class ForecastRequest(BaseModel):
    # 12 consecutive monthly passenger counts (raw, in thousands)
    passengers: list[float]
    # Calendar months corresponding to each entry, e.g. [1,2,...,12]
    months: list[int]

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "passengers": [112,118,132,129,121,135,148,148,136,119,104,118],
                "months":     [1,2,3,4,5,6,7,8,9,10,11,12]
            }]
        }
    }

class ForecastResponse(BaseModel):
    predicted_passengers: float
    unit: str

# ── Endpoints ─────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"message": "Airline Passenger Forecaster is running!", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=ForecastResponse)
def predict(req: ForecastRequest):
    if len(req.passengers) != 12 or len(req.months) != 12:
        return {"error": "Both 'passengers' and 'months' must have exactly 12 values."}

    # Scale passenger counts
    passengers_scaled = scaler.transform(
        np.array(req.passengers, dtype=np.float32).reshape(-1, 1)
    )

    # Build cyclical month features
    months = np.array(req.months, dtype=np.float32)
    sin_m  = np.sin(2 * np.pi * months / 12).reshape(-1, 1)
    cos_m  = np.cos(2 * np.pi * months / 12).reshape(-1, 1)

    # Combine into (1, 12, 3) tensor
    features = np.hstack([passengers_scaled, sin_m, cos_m])
    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)

    # Inference
    with torch.no_grad():
        pred_scaled = model(x).cpu().numpy()

    pred = float(scaler.inverse_transform(pred_scaled)[0][0])

    return ForecastResponse(
        predicted_passengers=round(pred, 1),
        unit="thousands"
    )
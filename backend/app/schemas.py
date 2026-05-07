from pydantic import BaseModel


class PredictionRequest(BaseModel):
    age: int
    sex: str
    bmi: float
    children: int
    smoker: str
    region: str


class PredictionResponse(BaseModel):
    risk_category: str
    probability: float

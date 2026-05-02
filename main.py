from fastapi import FastAPI
from pydantic import BaseModel
from model_logic import generate_farming_output

app = FastAPI()

class InputData(BaseModel):
    state: str
    district: str
    city: str
    crop: str

@app.post("/predict")
def predict(data: InputData):
    try:
        result = generate_farming_output(
            data.state,
            data.district,
            data.city,
            data.crop
        )
        return result

    except Exception as e:
        return {"error": str(e)}
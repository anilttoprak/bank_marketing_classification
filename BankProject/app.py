from fastapi import FastAPI, Request, Form
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pickle
import pandas as pd

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

try:
    with open("bank_model_pipeline.pkl", "rb") as f:
        pipe = pickle.load(f)
except Exception as e:
    pipe = None

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    age: int = Form(...),
    balance: float = Form(...),
    day: int = Form(...),
    month: str = Form(...),
    job: str = Form(...),
    marital: str = Form(...),
    education: str = Form(...),
    housing: str = Form(...),
    loan: str = Form(...)
):
    input_dict = {
        "age": age,
        "balance": balance,
        "day": day,
        "job": job,
        "marital": marital,
        "education": education,
        "default": "no",
        "housing": housing,
        "loan": loan,
        "contact": "unknown",
        "month": month,
        "poutcome": "unknown",
        "campaign": 1,
        "pdays": -1,
        "previous": 0,
    }

    input_df = pd.DataFrame([input_dict])

    try:
        prediction = pipe.predict(input_df)[0]
        prob_yes = float(pipe.predict_proba(input_df)[0][1])

    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": f"Tahmin hatası: {e}",
                "form": input_dict
            }
        )

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": prediction,
            "probability_yes": round(prob_yes, 3),
            "form": input_dict
        }
    )


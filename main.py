from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
import numpy as np
from scipy import stats

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {"status": "HypothesisLab Python API is live"}

class ChiSquareInput(BaseModel):
    table: List[List[float]]

@app.post("/chi-square")
def chi_square(data: ChiSquareInput):
    table = np.array(data.table)
    chi2, p, dof, expected = stats.chi2_contingency(table)
    return {
        "test": "Chi-Square",
        "chi2": float(chi2),
        "p_value": float(p),
        "degrees_of_freedom": int(dof),
        "conclusion": "reject" if p < 0.05 else "fail to reject"
    }

class AnovaInput(BaseModel):
    groups: List[List[float]]

@app.post("/anova")
def anova(data: AnovaInput):
    f, p = stats.f_oneway(*data.groups)
    return {
        "test": "ANOVA",
        "f_statistic": float(f),
        "p_value": float(p),
        "conclusion": "reject" if p < 0.05 else "fail to reject"
    }

class CorrelationInput(BaseModel):
    x: List[float]
    y: List[float]

@app.post("/correlation")
def correlation(data: CorrelationInput):
    r, p = stats.pearsonr(data.x, data.y)
    return {
        "test": "Correlation",
        "r": float(r),
        "p_value": float(p),
        "disclaimer": "Correlation does not imply causation",
        "conclusion": "reject" if p < 0.05 else "fail to reject"
    }

class RegressionInput(BaseModel):
    x: List[float]
    y: List[float]

@app.post("/regression")
def regression(data: RegressionInput):
    slope, intercept, r, p, se = stats.linregress(data.x, data.y)
    return {
        "test": "Regression",
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r**2),
        "p_value": float(p),
        "conclusion": "reject" if p < 0.05 else "fail to reject"
    }

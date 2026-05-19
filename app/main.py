import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional

app = FastAPI(
    title="House Price Prediction API",
    description="Predicts Ames Housing sale price using XGBoost",
    version="1.0.0",
)

try:
    model = joblib.load("housing_model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
except FileNotFoundError:
    raise RuntimeError("Run the notebook first to generate housing_model.pkl and feature_columns.pkl")


class HouseFeatures(BaseModel):
    LotArea:       int   = Field(8450,  example=8450)
    OverallQual:   int   = Field(7,     example=7)
    OverallCond:   int   = Field(5,     example=5)
    YearBuilt:     int   = Field(2003,  example=2003)
    YearRemodAdd:  int   = Field(2003,  example=2003)
    TotalBsmtSF:   float = Field(856.0, example=856.0)
    FirstFlrSF:    int   = Field(856,   example=856)
    SecondFlrSF:   int   = Field(854,   example=854)
    GrLivArea:     int   = Field(1710,  example=1710)
    FullBath:      int   = Field(2,     example=2)
    HalfBath:      int   = Field(1,     example=1)
    BsmtFullBath:  int   = Field(1,     example=1)
    BsmtHalfBath:  int   = Field(0,     example=0)
    BedroomAbvGr:  int   = Field(3,     example=3)
    TotRmsAbvGrd:  int   = Field(8,     example=8)
    GarageCars:    int   = Field(2,     example=2)
    GarageArea:    float = Field(548.0, example=548.0)
    YrSold:        int   = Field(2010,  example=2010)
    MSZoning:      str   = Field("RL",      example="RL")
    Street:        str   = Field("Pave",    example="Pave")
    LotShape:      str   = Field("Reg",     example="Reg")
    Neighborhood:  str   = Field("CollgCr", example="CollgCr")
    BldgType:      str   = Field("1Fam",    example="1Fam")
    HouseStyle:    str   = Field("2Story",  example="2Story")
    RoofStyle:     str   = Field("Gable",   example="Gable")
    ExterQual:     str   = Field("Gd",      example="Gd")
    ExterCond:     str   = Field("TA",      example="TA")
    Foundation:    str   = Field("PConc",   example="PConc")
    BsmtQual:      Optional[str] = Field("Gd",     example="Gd")
    BsmtCond:      Optional[str] = Field("TA",     example="TA")
    HeatingQC:     str   = Field("Ex",      example="Ex")
    CentralAir:    str   = Field("Y",       example="Y")
    KitchenQual:   str   = Field("Gd",      example="Gd")
    GarageType:    Optional[str] = Field("Attchd", example="Attchd")
    GarageFinish:  Optional[str] = Field("RFn",    example="RFn")
    SaleCondition: str   = Field("Normal",  example="Normal")


class PredictionResponse(BaseModel):
    predicted_price:  float
    confidence_range: dict


def build_feature_row(h: HouseFeatures) -> pd.DataFrame:
    raw = {
        "LotArea":       h.LotArea,
        "OverallQual":   h.OverallQual,
        "OverallCond":   h.OverallCond,
        "YearBuilt":     h.YearBuilt,
        "YearRemodAdd":  h.YearRemodAdd,
        "TotalBsmtSF":   h.TotalBsmtSF,
        "1stFlrSF":      h.FirstFlrSF,
        "2ndFlrSF":      h.SecondFlrSF,
        "GrLivArea":     h.GrLivArea,
        "FullBath":      h.FullBath,
        "HalfBath":      h.HalfBath,
        "BsmtFullBath":  h.BsmtFullBath,
        "BsmtHalfBath":  h.BsmtHalfBath,
        "BedroomAbvGr":  h.BedroomAbvGr,
        "TotRmsAbvGrd":  h.TotRmsAbvGrd,
        "GarageCars":    h.GarageCars,
        "GarageArea":    h.GarageArea,
        "YrSold":        h.YrSold,
        "MSZoning":      h.MSZoning,
        "Street":        h.Street,
        "LotShape":      h.LotShape,
        "Neighborhood":  h.Neighborhood,
        "BldgType":      h.BldgType,
        "HouseStyle":    h.HouseStyle,
        "RoofStyle":     h.RoofStyle,
        "ExterQual":     h.ExterQual,
        "ExterCond":     h.ExterCond,
        "Foundation":    h.Foundation,
        "BsmtQual":      h.BsmtQual or "None",
        "BsmtCond":      h.BsmtCond or "None",
        "HeatingQC":     h.HeatingQC,
        "CentralAir":    h.CentralAir,
        "KitchenQual":   h.KitchenQual,
        "GarageType":    h.GarageType or "None",
        "GarageFinish":  h.GarageFinish or "None",
        "SaleCondition": h.SaleCondition,
    }

    df = pd.DataFrame([raw])

    df["TotalSF"]           = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["HouseAge"]          = df["YrSold"] - df["YearBuilt"]
    df["YearsSinceRemodel"] = df["YrSold"] - df["YearRemodAdd"]
    df["Has2ndFloor"]       = (df["2ndFlrSF"] > 0).astype(int)
    df["TotalBathrooms"]    = (
        df["FullBath"] + 0.5 * df["HalfBath"] +
        df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    )

    cat_cols = df.select_dtypes(include="object").columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0

    return df[feature_columns]


@app.get("/", tags=["Health"])
def root():
    return {"status": "ok"}


@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "ok",
        "model": type(model).__name__,
        "features": len(feature_columns),
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(house: HouseFeatures):
    try:
        X = build_feature_row(house)
        log_price = model.predict(X)[0]
        price = float(np.expm1(log_price))

        return PredictionResponse(
            predicted_price=round(price, 2),
            confidence_range={
                "low":  round(price * 0.85, 2),
                "high": round(price * 1.15, 2),
            },
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

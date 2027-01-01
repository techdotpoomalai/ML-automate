from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field


class PreprocessRequest(BaseModel):
    col: Union[Dict[str, bool], List[str]] = Field(default_factory=dict)
    prepros: str


class ModelTrainRequest(BaseModel):
    problem: str
    algorithem: str
    splitvalue: Union[str, int, float] = 80
    target: str


class SelectModelRequest(BaseModel):
    variant: str  # "original" | "random" | "grid"


class PredictSingleRequest(BaseModel):
    features: Dict[str, Any]

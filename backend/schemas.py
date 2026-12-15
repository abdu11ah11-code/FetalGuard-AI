"""Pydantic request/response models for the FetalGuard AI API."""
from typing import Literal, Optional

from pydantic import BaseModel, Field

ClassName = Literal["Normal", "Suspect", "Pathological"]
Priority = Literal["Urgent review", "Review", "Routine"]


class CTGFeatures(BaseModel):
    """The 21 CTG measurements (UCI short names)."""
    LB: float = Field(..., ge=50, le=250, description="Baseline fetal heart rate (bpm)")
    AC: float = Field(..., ge=0, le=1, description="Accelerations per second")
    FM: float = Field(..., ge=0, le=1, description="Fetal movements per second")
    UC: float = Field(..., ge=0, le=1, description="Uterine contractions per second")
    DL: float = Field(..., ge=0, le=1, description="Light decelerations per second")
    DS: float = Field(..., ge=0, le=1, description="Severe decelerations per second")
    DP: float = Field(..., ge=0, le=1, description="Prolonged decelerations per second")
    ASTV: float = Field(..., ge=0, le=100, description="% time with abnormal short-term variability")
    MSTV: float = Field(..., ge=0, le=20, description="Mean short-term variability")
    ALTV: float = Field(..., ge=0, le=100, description="% time with abnormal long-term variability")
    MLTV: float = Field(..., ge=0, le=100, description="Mean long-term variability")
    Width: float = Field(..., ge=0, le=300)
    Min: float = Field(..., ge=0, le=300)
    Max: float = Field(..., ge=0, le=300)
    Nmax: float = Field(..., ge=0, le=50)
    Nzeros: float = Field(..., ge=0, le=50)
    Mode: float = Field(..., ge=0, le=300)
    Mean: float = Field(..., ge=0, le=300)
    Median: float = Field(..., ge=0, le=300)
    Variance: float = Field(..., ge=0, le=1000)
    Tendency: float = Field(..., ge=-1, le=1)


class PredictRequest(BaseModel):
    features: CTGFeatures
    source: Literal["manual", "sample"] = "manual"
    record_id: Optional[str] = Field(None, max_length=40)
    reference_label: Optional[ClassName] = None
    notes: Optional[str] = Field(None, max_length=500)
    save: bool = True


class Contribution(BaseModel):
    feature: str
    value: float
    shap: dict[str, float]
    impact: float


class Explanation(BaseModel):
    explained_class: ClassName
    space: str
    base_value: dict[str, float]
    contributions: list[Contribution]


class Assessment(BaseModel):
    id: Optional[int] = None
    record_id: str
    created_at: str
    source: str
    batch_id: Optional[str] = None
    features: dict[str, float]
    predicted_class: ClassName
    probabilities: dict[str, float]
    review_priority: Priority
    priority_reason: str
    reference_label: Optional[ClassName] = None
    agrees_with_reference: Optional[bool] = None
    model_name: str
    notes: Optional[str] = None


class AssessmentDetail(Assessment):
    explanation: Optional[Explanation] = None
    model_comparison: Optional[dict[str, dict[str, float]]] = None


class AssessmentPage(BaseModel):
    total: int
    items: list[Assessment]


class BatchRow(BaseModel):
    row: int
    id: Optional[int]
    record_id: str
    predicted_class: ClassName
    probabilities: dict[str, float]
    review_priority: Priority
    reference_label: Optional[ClassName] = None


class BatchResult(BaseModel):
    batch_id: str
    filename: str
    count: int
    class_counts: dict[str, int]
    flagged: int
    agreement: Optional[float] = None
    rows: list[BatchRow]

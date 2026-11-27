from pydantic import BaseModel, ConfigDict, Field


class TrialCreate(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    label: str = Field(min_length=2, max_length=140)
    dataset_id: int = Field(gt=0)
    candidate_neighbors: int = Field(gt=0, le=25)
    tolerances: dict[str, float] | None = None


class ActualIn(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    reading_id: str = Field(min_length=1, max_length=40)
    field: str
    value: float = Field(allow_inf_nan=False)
    note: str = Field(default='', max_length=500)


class DecisionIn(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    note: str = Field(default='', max_length=500)


class RevertIn(ActualIn):
    """回退必须随附一条对已入账实测的更正，二者同一提交。"""
    pass


class TrialInfo(BaseModel):
    id: int
    label: str
    dataset_id: int
    created_at: str
    state: str
    decision: str | None
    baseline_neighbors: int
    candidate_neighbors: int
    active_neighbors: int | None
    tolerances: dict[str, float]
    progress: dict


class ActualInfo(BaseModel):
    reading_id: str
    field: str
    actual: float
    revision: int
    measured_at: str

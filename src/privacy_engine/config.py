"""Загрузка и валидация политики приватности (config/policy.yaml)."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class DatasetConfig(BaseModel):
    user_id_col: str = "SK_ID_CURR"
    target_col: str = "TARGET"
    raw_applications_path: Path = Path("data/raw/application_train.csv")
    raw_installments_path: Path = Path("data/raw/installments_payments.csv")


class PrivacyParams(BaseModel):
    k: int = Field(..., ge=2, description="Параметр k-анонимности")
    l: int = Field(..., ge=1, description="Параметр l-разнообразия")
    l_diversity_type: Literal["distinct", "entropy"] = "entropy"
    max_suppression_rate: float = Field(0.03, ge=0.0, le=1.0)
    mondrian_mode: Literal["classic", "feature_weighted"] = "feature_weighted"


class QuasiIdentifiersConfig(BaseModel):
    numeric: list[str] = Field(default_factory=list)
    categorical: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_at_least_one_qi(self) -> "QuasiIdentifiersConfig":
        if not self.numeric and not self.categorical:
            raise ValueError("Должен быть указан хотя бы один квази-идентификатор (numeric или categorical).")
        return self

    @property
    def all_columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]


class SensitiveAttributeConfig(BaseModel):
    column: str = Field(..., min_length=1)


class PolicyConfig(BaseModel):
    dataset: DatasetConfig
    privacy: PrivacyParams
    quasi_identifiers: QuasiIdentifiersConfig
    sensitive_attribute: SensitiveAttributeConfig

    @field_validator("privacy")
    @classmethod
    def check_l_not_greater_than_k(cls, v: PrivacyParams) -> PrivacyParams:
        if v.l > v.k:
            raise ValueError(f"Параметр l ({v.l}) не может превышать k ({v.k}).")
        return v


def load_policy(path: str | Path = "config/policy.yaml") -> PolicyConfig:
    """Читает и валидирует YAML-файл политики приватности."""
    policy_path = Path(path)
    with policy_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return PolicyConfig.model_validate(raw)

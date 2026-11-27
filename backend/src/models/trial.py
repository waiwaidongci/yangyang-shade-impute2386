from sqlalchemy import JSON, ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from src.config.database import Base


class Trial(Base):
    __tablename__ = 'neighbor_trials'

    id: Mapped[int] = mapped_column(primary_key=True)
    label: Mapped[str] = mapped_column(String(140))
    dataset_id: Mapped[int] = mapped_column(ForeignKey('datasets.id'), index=True)
    created_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    created_at: Mapped[str] = mapped_column(String(32))
    # 领域试验快照：锁定的两套估值、容差、批次、状态、决定与冻结签交班表。
    payload: Mapped[dict] = mapped_column(JSON)


class TrialActual(Base):
    __tablename__ = 'trial_actuals'

    id: Mapped[int] = mapped_column(primary_key=True)
    trial_id: Mapped[int] = mapped_column(ForeignKey('neighbor_trials.id'), index=True)
    reading_id: Mapped[str] = mapped_column(String(40), index=True)
    field: Mapped[str] = mapped_column(String(16))
    value: Mapped[float] = mapped_column()
    revision: Mapped[int] = mapped_column()
    note: Mapped[str] = mapped_column(Text, default='')
    recorded_by: Mapped[int] = mapped_column(ForeignKey('accounts.id'))
    recorded_at: Mapped[str] = mapped_column(String(32))

"""换参试验应用服务：把纯领域状态持久化到 JSON 快照，并落实鉴权与同提交语义。"""

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified

from src.constants.workflow import Decision, RunStatus
from src.domain import trials as domain
from src.models.review import Review
from src.models.run import Run
from src.models.trial import Trial, TrialActual
from src.services.audit import record
from src.services.catalog import get_dataset
from src.utils.time import utc_stamp


def _get(session, trial_id):
    trial = session.get(Trial, trial_id)
    if trial is None:
        raise LookupError('找不到换参试验')
    return trial


def _baseline_run(session, dataset_id):
    """取该台账最近一个已批准且成功的运行，作为当前在用近邻参数的来源。"""
    run = session.scalar(
        select(Run).join(Review, Run.id == Review.run_id)
        .where(Run.dataset_id == dataset_id, Run.status == RunStatus.COMPLETED,
               Review.decision == Decision.APPROVED)
        .order_by(Run.id.desc()).limit(1))
    if run is None:
        raise HTTPException(409, '需要先有一版复核通过的插补运行，才能锁定当前近邻参数做对照')
    return run


def trial_info(trial):
    payload = trial.payload
    return {
        'id': trial.id, 'label': trial.label, 'dataset_id': trial.dataset_id,
        'created_at': trial.created_at, 'state': payload['state'],
        'decision': payload['decision'],
        'baseline_neighbors': payload['baseline_neighbors'],
        'candidate_neighbors': payload['candidate_neighbors'],
        'active_neighbors': payload.get('active_neighbors'),
        'tolerances': payload['tolerances'], 'progress': domain.progress(payload),
    }


def list_trials(session, actor):
    statement = select(Trial).order_by(Trial.id.desc()).limit(100)
    return [trial_info(trial) for trial in session.scalars(statement)]


def create_trial(session, payload, actor):
    dataset = get_dataset(session, payload.dataset_id)
    run = _baseline_run(session, payload.dataset_id)
    try:
        snapshot = domain.build_trial(
            dataset.rows, run.settings, payload.candidate_neighbors, payload.tolerances)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    trial = Trial(label=payload.label, dataset_id=payload.dataset_id, created_by=actor.id,
                  created_at=utc_stamp(), payload=snapshot)
    session.add(trial)
    session.flush()
    record(session, 'trial.created', trial.id, actor.id)
    session.commit()
    return trial_info(trial)


def get_detail(session, trial_id, actor):
    trial = _get(session, trial_id)
    return {**trial_info(trial), 'payload': trial.payload}


def add_actual(session, trial_id, payload, actor):
    trial = _get(session, trial_id)
    try:
        receipt = domain.record_actual(trial.payload, payload.reading_id, payload.field,
                                       payload.value, payload.note)
    except LookupError as error:
        raise LookupError(str(error)) from error
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    session.add(TrialActual(trial_id=trial_id, reading_id=payload.reading_id, field=payload.field,
                            value=receipt['actual'], revision=receipt['revision'], note=payload.note,
                            recorded_by=actor.id, recorded_at=receipt['measured_at']))
    flag_modified(trial, 'payload')
    record(session, 'trial.actual', trial_id, actor.id)
    session.commit()
    return receipt


def decide_trial(session, trial_id, payload, actor):
    trial = _get(session, trial_id)
    try:
        card, decision = domain.decide(trial.payload, payload.note)
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    flag_modified(trial, 'payload')
    record(session, 'trial.' + decision, trial_id, actor.id)
    session.commit()
    return {'decision': decision, 'score': card, 'trial': trial_info(trial)}


def correct_and_revert(session, trial_id, payload, actor):
    """实测更正与换参/回退在同一提交完成，一律以更正后的已入账实测为准。"""
    trial = _get(session, trial_id)
    try:
        receipt = domain.apply_correction(trial.payload, payload.reading_id, payload.field,
                                          payload.value, payload.note)
        card = domain.revert(trial.payload, payload.note)
    except LookupError as error:
        raise LookupError(str(error)) from error
    except ValueError as error:
        raise HTTPException(409, str(error)) from error
    session.add(TrialActual(trial_id=trial_id, reading_id=payload.reading_id, field=payload.field,
                            value=receipt['actual'], revision=receipt['revision'], note=payload.note,
                            recorded_by=actor.id, recorded_at=receipt['measured_at']))
    flag_modified(trial, 'payload')
    record(session, 'trial.reverted', trial_id, actor.id)
    session.commit()
    return {'decision': 'revert', 'score': card, 'receipt': receipt, 'trial': trial_info(trial)}


def handover_table(session, trial_id, actor):
    trial = _get(session, trial_id)
    handover = trial.payload.get('handover')
    if handover is None:
        raise HTTPException(409, '试验尚未提交换参决定，暂无签交班表')
    return handover


def score_card(session, trial_id, actor):
    trial = _get(session, trial_id)
    return domain.score(trial.payload)

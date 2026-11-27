from fastapi import APIRouter
from fastapi.responses import Response

from src.controllers.dependencies import Actor, Admin, Db, Writer
from src.schemas.trials import (ActualIn, ActualInfo, DecisionIn, RevertIn,
                                TrialCreate, TrialInfo)
from src.services import trials
from src.utils.csv_files import write_rows

router = APIRouter(prefix='/trials')


@router.get('', response_model=list[TrialInfo])
def list_all(session: Db, actor: Actor):
    return trials.list_trials(session, actor)


@router.post('', response_model=TrialInfo, status_code=201)
def create(payload: TrialCreate, session: Db, actor: Writer):
    return trials.create_trial(session, payload, actor)


@router.get('/{trial_id}')
def detail(trial_id: int, session: Db, actor: Actor):
    return trials.get_detail(session, trial_id, actor)


@router.get('/{trial_id}/score')
def score(trial_id: int, session: Db, actor: Actor):
    return trials.score_card(session, trial_id, actor)


@router.post('/{trial_id}/actuals', response_model=ActualInfo, status_code=201)
def add_actual(trial_id: int, payload: ActualIn, session: Db, actor: Writer):
    return trials.add_actual(session, trial_id, payload, actor)


@router.post('/{trial_id}/decision')
def decide(trial_id: int, payload: DecisionIn, session: Db, actor: Admin):
    return trials.decide_trial(session, trial_id, payload, actor)


@router.post('/{trial_id}/revert')
def revert(trial_id: int, payload: RevertIn, session: Db, actor: Admin):
    return trials.correct_and_revert(session, trial_id, payload, actor)


@router.get('/{trial_id}/export/handover')
def export_handover(trial_id: int, session: Db, actor: Actor):
    table = trials.handover_table(session, trial_id, actor)
    return Response(write_rows(table['columns'], table['rows']), media_type='text/csv',
                    headers={'Content-Disposition':
                             f'attachment; filename="trial-{trial_id}-handover.csv"'})

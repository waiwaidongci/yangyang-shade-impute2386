"""换近邻参数的真实补测对照试验。

一套基线近邻数（当前在用）与一套候选近邻数，在同一批冻结训练参照、同一组
待补缺项上各算一份估值。两份估值在第一条真实补测入账前锁定，之后真实补测可
异步晚到、可更正。只有缺项全部补齐的批次（合格批次）才纳入对照，按各字段
容差计算超差率，估不出值的单元一律记为超差；候选超差率严格更低才换参。
"""

from math import isfinite

from .neighbors import fit_reference, predict
from .settings import FIELDS, PARAMETERS, TOLERANCE_DEFAULTS, TOLERANCE_MAX
from .utils_domain import utc_stamp

_NEIGHBOR_SPEC = next(item for item in PARAMETERS if item['key'] == 'neighbors')


def _check_neighbors(value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError('neighbors 必须是整数')
    if not _NEIGHBOR_SPEC['min'] <= value <= _NEIGHBOR_SPEC['max']:
        raise ValueError('neighbors 超出允许范围')
    return value


def parse_tolerances(values):
    if values is None:
        return dict(TOLERANCE_DEFAULTS)
    if not isinstance(values, dict):
        raise ValueError('容差必须按字段提供为对象')
    if set(values) != set(FIELDS):
        raise ValueError('容差必须且只能包含 ' + '、'.join(FIELDS))
    tolerances = {}
    for field in FIELDS:
        value = values[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f'{field} 容差必须是有限数值')
        if not 0 <= value <= TOLERANCE_MAX[field]:
            raise ValueError(f'{field} 容差超出仪器允许的判定上限')
        tolerances[field] = float(value)
    return tolerances


def build_trial(rows, baseline_options, candidate_neighbors, tolerances=None, now=utc_stamp):
    """在首条实测入账前锁定基线与候选两套估值。"""
    candidate_neighbors = _check_neighbors(candidate_neighbors)
    baseline_neighbors = _check_neighbors(baseline_options['neighbors'])
    if candidate_neighbors == baseline_neighbors:
        raise ValueError('候选近邻数必须与当前近邻数不同才需要对照')
    tolerances = parse_tolerances(tolerances)
    training = [row for row in rows if row['partition'] == 'train']
    pending = [row for row in rows if row['partition'] == 'pending']
    # 参照按基线（已投产）近邻数拟合，保证基线估值与已批准运行完全同口径；
    # 候选近邻数更大时 predict 只会取到现有供体，不会让基线被连带判为估不出。
    references = fit_reference(training, baseline_neighbors)
    cells = []
    for row in pending:
        for field in FIELDS:
            if row[field] is not None:
                continue
            base = predict(row, field, references, baseline_neighbors, baseline_options['min_anchors'])
            cand = predict(row, field, references, candidate_neighbors, baseline_options['min_anchors'])
            cells.append({
                'reading_id': row['reading_id'], 'batch_id': row['batch_id'], 'field': field,
                'shade_class': row['shade_class'],
                'baseline': {'value': base.value, 'donors': base.donors,
                             'nearest_distance': base.nearest, 'reason': base.reason},
                'candidate': {'value': cand.value, 'donors': cand.donors,
                              'nearest_distance': cand.nearest, 'reason': cand.reason},
                'actual': None, 'actual_revision': 0, 'measured_at': None,
            })
    if not cells:
        raise ValueError('待补测台账没有缺项，无法组织换参对照')
    batches = sorted({cell['batch_id'] for cell in cells})
    return {
        'baseline_neighbors': baseline_neighbors, 'candidate_neighbors': candidate_neighbors,
        'min_anchors': baseline_options['min_anchors'], 'mask_seed': baseline_options['mask_seed'],
        'tolerances': tolerances, 'cells': cells, 'batches': batches,
        'state': 'open', 'decision': None, 'decision_note': None, 'decided_at': None,
        'reverted_at': None, 'locked_at': now(), 'handover': None,
    }


def _find_cell(trial, reading_id, field):
    for cell in trial['cells']:
        if cell['reading_id'] == reading_id and cell['field'] == field:
            return cell
    raise LookupError('该读数字段不在换参对照的缺项清单内')


def record_actual(trial, reading_id, field, value, note='', now=utc_stamp):
    """录入一条真实补测；补测可晚到，重复录入即按最新修订更正。"""
    if trial['state'] != 'open':
        raise ValueError('试验已结束，不能再录入实测；如需更正请使用实测更正路径')
    return _write_actual(trial, reading_id, field, value, note, now)


def apply_correction(trial, reading_id, field, value, note='', now=utc_stamp):
    """换参决定后对已入账实测做更正，保留修订痕迹，不改动锁定估值与签交班表。

    更正与换参/回退在同一提交内完成，判定一律以更正后的已入账实测为准。
    """
    if trial['state'] not in ('switched', 'held'):
        raise ValueError('仅已提交决定的试验能对已入账实测更正')
    cell = _find_cell(trial, reading_id, field)
    if cell['actual'] is None:
        raise ValueError('只能更正已入账的实测，不能借此补录新缺项')
    return _write_actual(trial, reading_id, field, value, note, now)


def _write_actual(trial, reading_id, field, value, note, now):
    if field not in FIELDS:
        raise ValueError('未知测量字段')
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError('真实补测必须是有限数值')
    low, high = FIELDS[field]
    if not low <= value <= high:
        raise ValueError(f'{field} 真实补测超出仪器量程 {low, high}')
    cell = _find_cell(trial, reading_id, field)
    revision = cell['actual_revision'] + 1
    cell['actual'] = float(value)
    cell['actual_revision'] = revision
    cell['measured_at'] = now()
    cell['last_note'] = note
    return {'reading_id': reading_id, 'field': field, 'actual': float(value),
            'revision': revision, 'measured_at': cell['measured_at']}


def qualified_batches(trial):
    """批次内全部缺项都已实测，才算合格（补齐）批次。"""
    qualified = set()
    for batch in trial['batches']:
        cells = [cell for cell in trial['cells'] if cell['batch_id'] == batch]
        if cells and all(cell['actual'] is not None for cell in cells):
            qualified.add(batch)
    return qualified


def is_complete(trial):
    return qualified_batches(trial) == set(trial['batches'])


def _is_over(cell, estimate_key, tolerance):
    estimate = cell[estimate_key]['value']
    if estimate is None:  # 估不出值的单元一律记为超差
        return True
    return abs(cell['actual'] - estimate) > tolerance


def score(trial):
    """用合格批次的同一组缺项，按各字段容差计算两套估值的超差率。"""
    qualified = qualified_batches(trial)
    scored = [cell for cell in trial['cells'] if cell['batch_id'] in qualified]
    per_field = []
    for field in FIELDS:
        cells = [cell for cell in scored if cell['field'] == field]
        tolerance = trial['tolerances'][field]
        base_over = sum(_is_over(cell, 'baseline', tolerance) for cell in cells)
        cand_over = sum(_is_over(cell, 'candidate', tolerance) for cell in cells)
        per_field.append({
            'field': field, 'cells': len(cells), 'tolerance': tolerance,
            'baseline_over': base_over, 'candidate_over': cand_over,
            'baseline_rate': (base_over / len(cells)) if cells else None,
            'candidate_rate': (cand_over / len(cells)) if cells else None,
        })
    base_total = sum(item['baseline_over'] for item in per_field)
    cand_total = sum(item['candidate_over'] for item in per_field)
    total = len(scored)
    return {
        'qualified_batches': sorted(qualified), 'scored_cells': total,
        'per_field': per_field,
        'baseline_over': base_total, 'candidate_over': cand_total,
        'baseline_rate': (base_total / total) if total else None,
        'candidate_rate': (cand_total / total) if total else None,
        'candidate_strictly_lower': total > 0 and cand_total < base_total,
    }


def _handover_rows(trial, neighbor_key):
    rows = []
    for cell in trial['cells']:
        estimate = cell[neighbor_key]
        rows.append({
            'reading_id': cell['reading_id'], 'batch_id': cell['batch_id'], 'field': cell['field'],
            'shade_class': cell['shade_class'], 'proposed_value': estimate['value'],
            'donors': estimate['donors'], 'nearest_distance': estimate['nearest_distance'],
            'reason': estimate['reason'], 'actual': cell['actual'],
            'actual_revision': cell['actual_revision'],
        })
    return rows


def decide(trial, note='', now=utc_stamp):
    """约定批次补齐后，以已入账实测为准判定是否换参，并冻结签交班表。"""
    if trial['state'] != 'open':
        raise ValueError('只有进行中的试验能提交换参决定')
    if not is_complete(trial):
        raise ValueError('约定批次尚未补齐，不能提交换参决定')
    card = score(trial)
    switch = card['candidate_strictly_lower']
    trial['decision'] = 'switch' if switch else 'hold'
    trial['state'] = 'switched' if switch else 'held'
    trial['decision_note'] = note
    trial['decided_at'] = now()
    chosen_key = 'candidate' if switch else 'baseline'
    trial['active_neighbors'] = trial['candidate_neighbors'] if switch else trial['baseline_neighbors']
    trial['handover'] = {
        'frozen_at': trial['decided_at'], 'decision': trial['decision'],
        'neighbors': trial['active_neighbors'],
        'columns': ['reading_id', 'batch_id', 'field', 'shade_class', 'proposed_value',
                    'donors', 'nearest_distance', 'reason', 'actual', 'actual_revision'],
        'rows': _handover_rows(trial, chosen_key),
    }
    return card, trial['decision']


def revert(trial, note='', now=utc_stamp):
    """换参后若更正实测让候选不再严格占优，恢复原近邻数；签交班表照旧保留。"""
    if trial['state'] != 'switched':
        raise ValueError('只有已换参的试验能因实测更正而恢复原参数')
    card = score(trial)
    if card['candidate_strictly_lower']:
        raise ValueError('候选仍严格占优，无需恢复原参数')
    trial['state'] = 'reverted'
    trial['active_neighbors'] = trial['baseline_neighbors']
    trial['reverted_at'] = now()
    trial['revert_note'] = note
    return card


def progress(trial):
    qualified = qualified_batches(trial)
    return {
        'state': trial['state'], 'decision': trial['decision'],
        'batches': list(trial['batches']), 'qualified_batches': sorted(qualified),
        'complete': is_complete(trial),
        'measured_cells': sum(cell['actual'] is not None for cell in trial['cells']),
        'total_cells': len(trial['cells']),
        'locked_at': trial['locked_at'], 'decided_at': trial['decided_at'],
        'reverted_at': trial['reverted_at'], 'active_neighbors': trial.get('active_neighbors'),
    }

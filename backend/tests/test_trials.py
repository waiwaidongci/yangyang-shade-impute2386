"""换参对照试验领域规则测试，只依赖标准库，可在无第三方依赖时运行。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.domain.project import demo_rows, normalize_rows  # noqa: E402
from src.domain import trials  # noqa: E402

BASE_OPTS = {'neighbors': 5, 'min_anchors': 2, 'mask_seed': 2611}


def _r(rid, batch, mesh, temp, rh, par, part='train'):
    return {'reading_id': rid, 'batch_id': batch, 'partition': part,
            'shade_class': mesh, 'temp_c': temp, 'rh_pct': rh, 'par': par}


def candidate_winning_rows():
    """近簇仅 3 条且目标 temp=20，候选 k=3 全取近簇；基线 k=5 混入中等距离远簇。

    远簇目标 temp=64，把基线加权估值推过 0.5 容差，而候选仍命中真值 20，
    从而确定性产生“候选超差率严格更低”。
    """
    rows = []
    for i, (rh, par) in enumerate([(70.05, 300.5), (69.95, 299.5), (70.02, 300.2)]):
        rows.append(_r(f'TA-{i:02d}', 'TR-A', 'mesh30', 20.0, rh, par))
    for i in range(7):
        rows.append(_r(f'TB-{i:02d}', 'TR-B', 'mesh30', 64.0, 68.0 + i * 0.3, 320.0 + i))
    rows.append(_r('PE-01-01', 'PE-01', 'mesh30', None, 70.0, 300.0, part='pending'))
    return rows


def winning_trial():
    return trials.build_trial(candidate_winning_rows(), BASE_OPTS, 3)


def fresh_trial(candidate=7):
    return trials.build_trial(normalize_rows(demo_rows()), BASE_OPTS, candidate)


def fill_cell(trial, cell, value):
    return trials.record_actual(trial, cell['reading_id'], cell['field'], value)


def fill_all(trial, value_fn):
    for cell in trial['cells']:
        fill_cell(trial, cell, value_fn(cell))


class BuildTrialTests(unittest.TestCase):
    def test_candidate_larger_than_donors_keeps_baseline_estimable(self):
        # 某档训练读数 6 条（>=基线 k=5、<候选 k=8），两套估值都应正常，基线不被连带判失败。
        rows = [_r(f'TR-{i:02d}', 'TR-X', 'mesh30', 20.0 + i, 70.0 + i, 300.0 + 10 * i)
                for i in range(6)]
        rows.append(_r('PE-01-01', 'PE-01', 'mesh30', 20.0, None, 300.0, part='pending'))
        trial = trials.build_trial(rows, BASE_OPTS, 8)
        cell = trial['cells'][0]
        self.assertIsNotNone(cell['baseline']['value'])
        self.assertEqual(cell['baseline']['reason'], '')
        self.assertIsNotNone(cell['candidate']['value'])
        self.assertNotEqual(cell['candidate']['reason'], '同档训练读数不足')

    def test_estimates_locked_before_first_actual(self):
        trial = fresh_trial()
        self.assertEqual(trial['state'], 'open')
        self.assertIsNotNone(trial['locked_at'])
        self.assertTrue(all(cell['actual'] is None for cell in trial['cells']))
        self.assertTrue(all(cell['actual_revision'] == 0 for cell in trial['cells']))
        # 基线与候选各有一份独立估值，邻居数确实不同。
        self.assertEqual(trial['baseline_neighbors'], 5)
        self.assertEqual(trial['candidate_neighbors'], 7)
        self.assertTrue(all('baseline' in cell and 'candidate' in cell for cell in trial['cells']))

    def test_reject_same_neighbor_and_bad_value(self):
        with self.assertRaises(ValueError):
            trials.build_trial(normalize_rows(demo_rows()), BASE_OPTS, 5)
        with self.assertRaises(ValueError):
            trials.build_trial(normalize_rows(demo_rows()), BASE_OPTS, 0)
        with self.assertRaises(ValueError):
            trials.build_trial(normalize_rows(demo_rows()), BASE_OPTS, 26)

    def test_tolerance_validation(self):
        with self.assertRaises(ValueError):
            trials.build_trial(normalize_rows(demo_rows()), BASE_OPTS, 7,
                               tolerances={'temp_c': 0.5, 'rh_pct': 2.0})  # 缺 par
        with self.assertRaises(ValueError):
            trials.build_trial(normalize_rows(demo_rows()), BASE_OPTS, 7,
                               tolerances={'temp_c': -1, 'rh_pct': 2.0, 'par': 30})
        with self.assertRaises(ValueError):
            trials.build_trial(normalize_rows(demo_rows()), BASE_OPTS, 7,
                               tolerances={'temp_c': 99, 'rh_pct': 2.0, 'par': 30})


class ActualRecordingTests(unittest.TestCase):
    def test_lock_precedes_first_actual(self):
        trial = trials.build_trial(candidate_winning_rows(), BASE_OPTS, 3,
                                   now=lambda: '2026-11-27T00:00:00+00:00')
        cell = trial['cells'][0]
        self.assertEqual(trial['locked_at'], '2026-11-27T00:00:00+00:00')
        receipt = trials.record_actual(trial, cell['reading_id'], cell['field'], 20.0,
                                       now=lambda: '2026-11-27T01:30:00+00:00')
        self.assertEqual(receipt['measured_at'], '2026-11-27T01:30:00+00:00')
        self.assertGreater(receipt['measured_at'], trial['locked_at'])
        # 实测入账不改变已锁定的两套估值。
        self.assertIsNotNone(cell['baseline']['value'])
        self.assertIsNotNone(cell['candidate']['value'])

    def test_late_actuals_accepted_and_qualified_batch(self):
        trial = fresh_trial()
        pe1 = [c for c in trial['cells'] if c['batch_id'] == 'PE-01']
        for cell in pe1:
            fill_cell(trial, cell, 20.0 if cell['field'] != 'rh_pct' else 70.0)
        self.assertEqual(trials.qualified_batches(trial), {'PE-01'})
        self.assertFalse(trials.is_complete(trial))
        # 晚到的 PE-02 照收，补齐后整体才合格。
        for cell in [c for c in trial['cells'] if c['batch_id'] == 'PE-02']:
            fill_cell(trial, cell, 20.0 if cell['field'] != 'rh_pct' else 70.0)
        self.assertTrue(trials.is_complete(trial))

    def test_correction_uses_latest_revision(self):
        trial = fresh_trial()
        cell = trial['cells'][0]
        first = fill_cell(trial, cell, 21.0)
        second = fill_cell(trial, cell, 22.5)
        self.assertEqual(first['revision'], 1)
        self.assertEqual(second['revision'], 2)
        self.assertEqual(cell['actual'], 22.5)
        self.assertEqual(cell['actual_revision'], 2)

    def test_actual_range_and_unknown_cell_guards(self):
        trial = fresh_trial()
        cell = trial['cells'][0]
        with self.assertRaises(ValueError):
            fill_cell(trial, cell, float('nan'))
        with self.assertRaises(ValueError):
            fill_cell(trial, cell, 9999.0)
        with self.assertRaises(LookupError):
            trials.record_actual(trial, 'NO-SUCH-01', 'temp_c', 20.0)


class ScoringTests(unittest.TestCase):
    def test_unestimable_counts_as_over(self):
        trial = fresh_trial()
        # 存在估不出的缺项（reason 非空、value 为 None）。
        none_cells = [c for c in trial['cells'] if c['candidate']['value'] is None]
        self.assertTrue(none_cells)
        fill_all(trial, lambda c: 20.0)
        card = trials.score(trial)
        # 估不出的单元对两套估值都计超差。
        self.assertGreaterEqual(card['baseline_over'], 1)
        self.assertGreaterEqual(card['candidate_over'], 1)

    def test_only_qualified_batches_are_scored(self):
        trial = fresh_trial()
        for cell in [c for c in trial['cells'] if c['batch_id'] == 'PE-01']:
            fill_cell(trial, cell, 20.0)
        card = trials.score(trial)
        self.assertEqual(card['qualified_batches'], ['PE-01'])
        self.assertEqual(card['scored_cells'],
                         sum(1 for c in trial['cells'] if c['batch_id'] == 'PE-01'))

    def test_per_field_tolerance_boundary(self):
        trial = fresh_trial()
        # 手工构造：估值恰好在容差边界，<=容差合格，>容差超差。
        cell = next(c for c in trial['cells'] if c['field'] == 'temp_c'
                    and c['baseline']['value'] is not None)
        estimated = cell['baseline']['value']
        tol = trial['tolerances']['temp_c']
        fill_cell(trial, cell, estimated + tol)       # 恰好等于容差 -> 不超差
        self.assertFalse(trials._is_over(cell, 'baseline', tol))
        fill_cell(trial, cell, estimated + tol + 1e-9)  # 越过容差 -> 超差
        self.assertTrue(trials._is_over(cell, 'baseline', tol))


class DecisionTests(unittest.TestCase):
    def test_candidate_strictly_lower_switches_and_freezes_handover(self):
        trial = winning_trial()
        fill_all(trial, lambda c: 20.0)  # 实测取近簇真值
        card, decision = trials.decide(trial)
        self.assertTrue(card['candidate_strictly_lower'])
        self.assertEqual(card['baseline_over'], 1)
        self.assertEqual(card['candidate_over'], 0)
        self.assertEqual(decision, 'switch')
        self.assertEqual(trial['state'], 'switched')
        self.assertEqual(trial['active_neighbors'], trial['candidate_neighbors'])
        # 签交班表使用候选参数并在决定时冻结。
        self.assertIsNotNone(trial['handover'])
        self.assertEqual(trial['handover']['neighbors'], trial['candidate_neighbors'])
        self.assertEqual(len(trial['handover']['rows']), len(trial['cells']))
        self.assertAlmostEqual(trial['handover']['rows'][0]['proposed_value'], 20.0, places=9)

    def test_equal_rate_does_not_switch(self):
        trial = fresh_trial()
        # 取量程内极端值，让两套可估估值都超差；估不出的单元两边也都计超差 -> 相等。
        fill_all(trial, lambda c: 2900.0 if c['field'] == 'par' else 64.0)
        card, decision = trials.decide(trial)
        self.assertEqual(card['baseline_over'], card['candidate_over'])
        self.assertEqual(decision, 'hold')
        self.assertEqual(trial['state'], 'held')
        self.assertEqual(trial['active_neighbors'], trial['baseline_neighbors'])
        # hold 同样冻结一份基线签交班表，保证后续可下载。
        self.assertIsNotNone(trial['handover'])
        self.assertEqual(trial['handover']['neighbors'], trial['baseline_neighbors'])

    def test_decide_requires_complete_batches(self):
        trial = fresh_trial()
        first = trial['cells'][0]
        fill_cell(trial, first, 20.0)
        with self.assertRaises(ValueError):
            trials.decide(trial)

    def test_locked_handover_unchanged_after_correction_then_revert(self):
        trial = winning_trial()
        fill_all(trial, lambda c: 20.0)
        card, decision = trials.decide(trial)
        self.assertEqual(decision, 'switch')
        frozen_rows = [dict(row) for row in trial['handover']['rows']]
        frozen_at = trial['handover']['frozen_at']
        # 换参后通过专用更正路径修改已入账实测（更正与回退同提交，以更正后实测为准）。
        target = trial['cells'][0]
        # 改成让候选也明显偏离的值，候选不再严格占优。
        trials.apply_correction(trial, target['reading_id'], target['field'], 64.0)
        self.assertEqual(target['actual_revision'], 2)
        self.assertEqual(target['actual'], 64.0)
        card2 = trials.score(trial)
        self.assertFalse(card2['candidate_strictly_lower'])
        trials.revert(trial)
        self.assertEqual(trial['state'], 'reverted')
        self.assertEqual(trial['active_neighbors'], trial['baseline_neighbors'])
        self.assertIsNotNone(trial['reverted_at'])
        # 已签交班表照旧保留，内容不被回退改动。
        self.assertEqual(trial['handover']['frozen_at'], frozen_at)
        self.assertEqual(
            [(r['reading_id'], r['field'], r['proposed_value']) for r in trial['handover']['rows']],
            [(r['reading_id'], r['field'], r['proposed_value']) for r in frozen_rows])

    def test_revert_guard_when_candidate_still_wins(self):
        trial = winning_trial()
        fill_all(trial, lambda c: 20.0)
        card, decision = trials.decide(trial)
        self.assertEqual(decision, 'switch')
        # 候选仍严格占优时不允许回退。
        with self.assertRaises(ValueError):
            trials.revert(trial)

    def test_correction_keeps_estimates_locked(self):
        trial = winning_trial()
        fill_all(trial, lambda c: 20.0)
        trials.decide(trial)
        base_value = trial['cells'][0]['baseline']['value']
        cand_value = trial['cells'][0]['candidate']['value']
        trials.apply_correction(trial, trial['cells'][0]['reading_id'], 'temp_c', 21.0)
        # 更正实测不会改动锁定估值。
        self.assertEqual(trial['cells'][0]['baseline']['value'], base_value)
        self.assertEqual(trial['cells'][0]['candidate']['value'], cand_value)

    def test_correction_requires_recorded_actual(self):
        trial = fresh_trial()
        cell = trial['cells'][0]  # open 状态且尚未录入
        with self.assertRaises(ValueError):
            trials.apply_correction(trial, cell['reading_id'], cell['field'], 20.0)

    def test_revert_only_from_switched(self):
        trial = fresh_trial()
        fill_all(trial, lambda c: 2900.0 if c['field'] == 'par' else 64.0)
        trials.decide(trial)  # hold
        with self.assertRaises(ValueError):
            trials.revert(trial)


if __name__ == '__main__':
    unittest.main(verbosity=2)

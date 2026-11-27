"""应用层集成测试：SQLite 内存库 + 服务/路由端到端，redis 以桩替代。"""

import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ['DATABASE_URL'] = 'sqlite://'
os.environ['SEED_DEMO'] = 'false'
os.environ['ARTIFACT_DIR'] = '/tmp/trial-artifacts'

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

import src.config.database as db_config  # noqa: E402

# 全局唯一连接的内存库，供服务层的 Session 与测试共享同一份数据。
engine = create_engine('sqlite://', connect_args={'check_same_thread': False},
                       poolclass=StaticPool)
db_config.engine = engine
db_config.Session.configure(bind=engine)

from fastapi.testclient import TestClient  # noqa: E402

from src.constants.workflow import Decision, Role, RunStatus  # noqa: E402
from src.domain.fixtures import demo_rows  # noqa: E402
from src.main import app  # noqa: E402
from src.models import Review, Run  # noqa: E402
from src.models.account import Account  # noqa: E402
from src.services.catalog import add_dataset  # noqa: E402
from src.utils.security import hash_password, token_for  # noqa: E402
from tests.test_trials import BASE_OPTS, candidate_winning_rows  # noqa: E402


def _rows():
    return candidate_winning_rows()


class TrialApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.config.database import Base
        Base.metadata.create_all(engine)
        cls.client = TestClient(app)
        cls.actors = {}
        with db_config.Session.begin() as session:
            for role in Role:
                account = Account(email=f'{role.value}@t.local', role=role,
                                  password_hash=hash_password('pw-2611'))
                session.add(account)
                session.flush()
                cls.actors[role.value] = account.id
            cls.dataset_id = add_dataset(session, '换参夹具', _rows(), cls.actors['analyst']).id
            # 一版已批准且成功的运行，作为当前在用近邻参数来源。
            run = Run(label='基线运行', dataset_id=cls.dataset_id, created_by=cls.actors['analyst'],
                      created_at='2026-11-27T00:00:00+00:00', status=RunStatus.COMPLETED,
                      settings=dict(BASE_OPTS), result={'tables': []})
            session.add(run)
            session.flush()
            cls.run_id = run.id
            session.add(Review(run_id=run.id, reviewer_id=cls.actors['admin'],
                               decision=Decision.APPROVED, note='ok',
                               created_at='2026-11-27T00:05:00+00:00'))

    def _headers(self, role):
        return {'Authorization': f'Bearer {token_for(self.actors[role])}'}

    def _create_trial(self, role='analyst', candidate=3):
        resp = self.client.post('/api/trials', headers=self._headers(role), json={
            'label': '近邻换参对照', 'dataset_id': self.dataset_id,
            'candidate_neighbors': candidate})
        return resp

    def test_full_switch_correction_revert_and_handover(self):
        with mock.patch('src.services.queue.redis_client'):
            resp = self._create_trial()
        self.assertEqual(resp.status_code, 201, resp.text)
        trial_id = resp.json()['id']
        self.assertEqual(resp.json()['state'], 'open')
        self.assertEqual(resp.json()['progress']['qualified_batches'], [])
        self.assertFalse(resp.json()['progress']['complete'])

        detail = self.client.get(f'/api/trials/{trial_id}', headers=self._headers('analyst')).json()
        cell = detail['payload']['cells'][0]
        reading_id, field = cell['reading_id'], cell['field']

        # 未补齐时决定被拦截。
        resp = self.client.post(f'/api/trials/{trial_id}/decision',
                                headers=self._headers('admin'), json={'note': '提前'})
        self.assertEqual(resp.status_code, 409)

        # 录入真实补测（夹具中只有一个缺项），合格批次出现。
        resp = self.client.post(f'/api/trials/{trial_id}/actuals', headers=self._headers('analyst'),
                                json={'reading_id': reading_id, 'field': field, 'value': 20.0})
        self.assertEqual(resp.status_code, 201, resp.text)
        self.assertEqual(resp.json()['revision'], 1)

        score = self.client.get(f'/api/trials/{trial_id}/score',
                                headers=self._headers('viewer')).json()
        self.assertTrue(score['candidate_strictly_lower'])
        self.assertEqual(score['baseline_over'], 1)
        self.assertEqual(score['candidate_over'], 0)

        # 候选严格更低 -> 换参。
        resp = self.client.post(f'/api/trials/{trial_id}/decision',
                                headers=self._headers('admin'), json={'note': '候选更低'})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()['decision'], 'switch')
        self.assertEqual(resp.json()['trial']['active_neighbors'], 3)

        # 换参后普通实测录入被拒（试验已结束）。
        resp = self.client.post(f'/api/trials/{trial_id}/actuals', headers=self._headers('analyst'),
                                json={'reading_id': reading_id, 'field': field, 'value': 21.0})
        self.assertEqual(resp.status_code, 409)

        # 签交班表冻结并可下载。
        export = self.client.get(f'/api/trials/{trial_id}/export/handover',
                                 headers=self._headers('viewer'))
        self.assertEqual(export.status_code, 200)
        self.assertIn('attachment; filename="trial-%d-handover.csv"' % trial_id,
                      export.headers['content-disposition'])
        self.assertIn(reading_id, export.text)
        frozen_snapshot = export.text

        # 同提交：更正实测使候选不再占优 -> 恢复原参数。
        resp = self.client.post(f'/api/trials/{trial_id}/revert', headers=self._headers('admin'),
                                json={'reading_id': reading_id, 'field': field,
                                      'value': 64.0, 'note': '回台更正'})
        self.assertEqual(resp.status_code, 200, resp.text)
        self.assertEqual(resp.json()['decision'], 'revert')
        self.assertEqual(resp.json()['trial']['state'], 'reverted')
        self.assertEqual(resp.json()['trial']['active_neighbors'], 5)

        # 已签交班表照旧下载，内容不被回退改动。
        export2 = self.client.get(f'/api/trials/{trial_id}/export/handover',
                                  headers=self._headers('viewer'))
        self.assertEqual(export2.text, frozen_snapshot)

        # 持久化：新会话读出的状态与修订号已落库（验证 flag_modified 生效）。
        with db_config.Session() as session:
            from src.models.trial import Trial, TrialActual
            stored = session.get(Trial, trial_id)
            self.assertEqual(stored.payload['state'], 'reverted')
            self.assertEqual(stored.payload['cells'][0]['actual_revision'], 2)
            revisions = [a.revision for a in session.query(TrialActual)
                         .filter_by(trial_id=trial_id).all()]
            self.assertEqual(sorted(revisions), [1, 2])

    def test_permissions(self):
        # viewer 不能建试验。
        resp = self._create_trial(role='viewer')
        self.assertEqual(resp.status_code, 403)
        # 未认证 401。
        bare = self.client.post('/api/trials', json={
            'label': 'x', 'dataset_id': self.dataset_id, 'candidate_neighbors': 3})
        self.assertEqual(bare.status_code, 401)

        with mock.patch('src.services.queue.redis_client'):
            created = self._create_trial().json()
        trial_id = created['id']
        # analyst 不能做换参决定（仅 admin）。
        resp = self.client.post(f'/api/trials/{trial_id}/decision',
                                headers=self._headers('analyst'), json={})
        self.assertEqual(resp.status_code, 403)

    def test_requires_approved_baseline_run(self):
        # 新台账没有已批准运行 -> 不能建换参试验。
        with db_config.Session.begin() as session:
            other = add_dataset(session, '无基线台账', demo_rows(), self.actors['analyst']).id
        resp = self.client.post('/api/trials', headers=self._headers('analyst'), json={
            'label': '缺基线', 'dataset_id': other, 'candidate_neighbors': 3})
        self.assertEqual(resp.status_code, 409)

    def test_same_neighbor_rejected(self):
        resp = self._create_trial(candidate=5)  # 与基线 neighbors=5 相同
        self.assertEqual(resp.status_code, 400)


if __name__ == '__main__':
    unittest.main(verbosity=2)

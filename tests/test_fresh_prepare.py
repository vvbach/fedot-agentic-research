import copy
from pathlib import Path
from unittest.mock import Mock
import pytest
from autoresearch import runner, config as configuration, workspace as workspace_tools, benchmark as benchmarks
from autoresearch.memory import save, read


def setup(tmp_path, monkeypatch):
    c = configuration.load_config(configuration.ROOT/'configs/research.yaml')
    c['experiments_dir'] = str(tmp_path/'experiments')
    c['acceptance']['calibration'] = {p: str(Path(c['experiments_dir'])/'calibration'/f'{p}.json') for p in ('screening','confirmation')}
    monkeypatch.setattr(workspace_tools, 'git', Mock(return_value='b'*40))
    monkeypatch.setattr(runner, 'check', Mock(return_value={'status':'ok','errors':[]}))
    monkeypatch.setattr(runner, 'Agent', Mock(side_effect=AssertionError('No agent calls allowed')))
    def generate(config, phase):
        artifact = Path(config['experiments_dir'])/('raw-'+phase)
        conditions = dict(config['benchmark'][phase], **{k:config['benchmark'][k] for k in ('repetitions','max_runtime_seconds','cores','max_mem_size_mb')})
        save(artifact/'calibration.json', {'signature':benchmarks.calibration_signature(config,phase), 'conditions':conditions,
             'units':[dict(task=d['name'],seed=s,fold=f,metric=d['metric'],noise=.01) for d in conditions['datasets'] for s in conditions['seeds'] for f in conditions['folds']]})
        return artifact
    mocked = Mock(side_effect=generate)
    monkeypatch.setattr(benchmarks,'reproducibility',mocked)
    return c,mocked


def test_prepare_fresh_and_reuse(tmp_path,monkeypatch):
    c, mocked = setup(tmp_path,monkeypatch)
    original=copy.deepcopy(c)
    runner.prepare(c)
    benchmarks.require_calibrations(c)
    assert [call.kwargs['phase'] for call in mocked.call_args_list]==['screening','confirmation']
    before={p:Path(p).read_bytes() for p in c['acceptance']['calibration'].values()}
    runner.prepare(c)
    assert mocked.call_count==2 and c==original
    assert before=={p:Path(p).read_bytes() for p in before}
    runner.Agent.assert_not_called()


def test_prepare_missing_phase_resumes_without_overwriting(tmp_path,monkeypatch):
    c,mocked=setup(tmp_path,monkeypatch)
    generate=mocked.side_effect
    mocked.side_effect=lambda config,phase: generate(config,phase) if phase=='screening' else tmp_path/'failed'
    with pytest.raises(ValueError,match='incomplete'):
        runner.prepare(c)
    assert Path(c['acceptance']['calibration']['screening']).is_file()
    assert not Path(c['acceptance']['calibration']['confirmation']).exists()
    mocked.side_effect=generate
    runner.prepare(c)
    assert [call.kwargs['phase'] for call in mocked.call_args_list]==['screening','confirmation','confirmation']


def test_prepare_rejects_incompatible_existing_before_work(tmp_path,monkeypatch):
    c,mocked=setup(tmp_path,monkeypatch)
    runner.prepare(c)
    p=Path(c['acceptance']['calibration']['confirmation'])
    data=read(p); data['units'].pop(); save(p,data)
    Path(c['acceptance']['calibration']['screening']).unlink()
    mocked.reset_mock()
    with pytest.raises(ValueError,match='calibration'):
        runner.prepare(c)
    mocked.assert_not_called()


def test_run_missing_calibration_fails_before_creation(tmp_path,monkeypatch):
    c,mocked=setup(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='prepare --authorize'):
        runner.experiment(c,'independent')
    assert not Path(c['experiments_dir']).exists()
    runner.Agent.assert_not_called()
    mocked.assert_not_called()

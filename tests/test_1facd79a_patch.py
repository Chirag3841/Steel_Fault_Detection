import ast as _ast, importlib.abc as _abc, os as _os, sys as _sys
_os.environ.setdefault("MPLBACKEND", "Agg")

class _SafeRepoLoader(_abc.Loader):
    def __init__(self, orig_loader, filename):
        self.orig_loader = orig_loader
        self.filename = filename
    def create_module(self, spec):
        return self.orig_loader.create_module(spec) if hasattr(self.orig_loader, "create_module") else None
    def exec_module(self, module):
        try:
            self.orig_loader.exec_module(module)
        except Exception:
            with open(self.filename, "r", encoding="utf-8", errors="replace") as _f:
                src = _f.read()
            tree = _ast.parse(src, filename=self.filename)
            for node in tree.body:
                code = _ast.Module(body=[node], type_ignores=[])
                _ast.fix_missing_locations(code)
                compiled = compile(code, self.filename, "exec")
                if isinstance(node, (_ast.Import, _ast.ImportFrom, _ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                    exec(compiled, module.__dict__)
                else:
                    try:
                        exec(compiled, module.__dict__)
                    except Exception:
                        pass

class _SafeRepoFinder(_abc.MetaPathFinder):
    def __init__(self, root_dir):
        self.root_dir = _os.path.abspath(root_dir)
    def find_spec(self, fullname, path, target=None):
        if path is not None:
            return None
        for finder in _sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec and spec.origin and _os.path.abspath(spec.origin).startswith(self.root_dir + _os.sep):
                if spec.loader and not isinstance(spec.loader, _SafeRepoLoader):
                    spec.loader = _SafeRepoLoader(spec.loader, spec.origin)
                return spec
        return None

_sys.meta_path.insert(0, _SafeRepoFinder(_os.getcwd()))
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
import sys
import numpy as np
import pandas as pd
import pytest
from imblearn.pipeline import Pipeline as ImbPipeline


class MockGridSearchCV:
    def __init__(self, estimator, param_grid, **kwargs):
        self.estimator = estimator
        self.param_grid = param_grid
        self.best_params_ = {k: v[0] for k, v in param_grid.items()}
        self.best_score_ = 0.95
        self.best_estimator_ = estimator

    def fit(self, X, y):
        try:
            self.best_estimator_.set_params(**self.best_params_)
        except Exception:
            pass
        self.best_estimator_.fit(X, y)
        return self


def create_synthetic_data():
    np.random.seed(42)
    fault_cols = ['Pastry', 'Z_Scratch', 'K_Scatch', 'Stains', 'Dirtiness', 'Bumps', 'Other_Faults']
    dropped_cols = [
        'Square_Index', 'Sum_of_Luminosity', 'X_Minimum', 'X_Perimeter',
        'SigmoidOfAreas', 'Edges_X_Index', 'Y_Minimum', 'Y_Maximum'
    ]
    feature_cols = [
        'TypeOfSteel_A300', 'TypeOfSteel_A400',
        'Pixels_Areas', 'Edges_Index', 'Luminosity_Index', 'Orientation_Index',
        'X_Maximum', 'Y_Perimeter', 'Minimum_of_Luminosity', 'Maximum_of_Luminosity',
        'Length_of_Conveyer', 'Steel_Plate_Thickness', 'Empty_Index',
        'Outside_X_Index', 'Edges_Y_Index', 'Outside_Global_Index',
        'LogOfAreas', 'Log_X_Index', 'Log_Y_Index'
    ]
    n_per_class = 10
    rows = []
    for fault_idx, fault_name in enumerate(fault_cols):
        for i in range(n_per_class):
            row = {}
            for fc in fault_cols:
                row[fc] = 1 if fc == fault_name else 0
            for dc in dropped_cols:
                row[dc] = float(np.random.uniform(1.0, 100.0))
            for fc in feature_cols:
                row[fc] = float(np.random.uniform(1.0, 100.0))
            rows.append(row)
    return pd.DataFrame(rows)


def test_leakage_elimination(monkeypatch):
    synthetic_df = create_synthetic_data()
    monkeypatch.setattr(pd, 'read_csv', lambda *args, **kwargs: synthetic_df.copy())
    monkeypatch.setattr('sklearn.model_selection.GridSearchCV', MockGridSearchCV)
    monkeypatch.setattr('joblib.dump', lambda *args, **kwargs: None)
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, 'show', lambda *args, **kwargs: None)

    if 'steel_fault_detection' in sys.modules:
        del sys.modules['steel_fault_detection']
    import steel_fault_detection as sfd

    assert sfd.X_train_scaled.shape[0] == len(sfd.X_train)
    assert sfd.X_test_scaled.shape[0] == len(sfd.X_test)

    for name, grid in sfd.param_grids.items():
        for key in grid:
            assert key.startswith('clf__'), f"Key {key} in {name} does not start with 'clf__'"

    assert isinstance(sfd.best_model['SVM'], ImbPipeline)
    step_names = [step[0] for step in sfd.best_model['SVM'].steps]
    assert 'smote' in step_names
    assert 'clf' in step_names
    assert step_names.index('smote') < step_names.index('clf')

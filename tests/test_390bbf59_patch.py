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
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest


def test_steel_fault_detection_leakage_fix():
    fault_cols = ['Pastry', 'Z_Scratch', 'K_Scatch', 'Stains', 'Dirtiness', 'Bumps', 'Other_Faults']
    n_samples_per_class = 15
    n_total = n_samples_per_class * len(fault_cols)

    data = {
        'Square_Index': np.random.randn(n_total),
        'Sum_of_Luminosity': np.random.randn(n_total),
        'X_Minimum': np.random.randn(n_total),
        'X_Perimeter': np.random.randn(n_total),
        'SigmoidOfAreas': np.random.randn(n_total),
        'Edges_X_Index': np.random.randn(n_total),
        'Y_Minimum': np.random.randn(n_total),
        'Y_Maximum': np.random.randn(n_total),
        'TypeOfSteel_A300': np.random.randint(0, 2, n_total),
        'TypeOfSteel_A400': np.random.randint(0, 2, n_total),
        'Pixels_Areas': np.random.randn(n_total),
        'Edges_Index': np.random.randn(n_total),
        'Luminosity_Index': np.random.randn(n_total),
        'Orientation_Index': np.random.randn(n_total),
        'Feature_Extra_1': np.random.randn(n_total),
        'Feature_Extra_2': np.random.randn(n_total),
    }
    for fc in fault_cols:
        data[fc] = [0] * n_total

    for i, fc in enumerate(fault_cols):
        for j in range(i * n_samples_per_class, (i + 1) * n_samples_per_class):
            data[fc][j] = 1

    synthetic_df = pd.DataFrame(data)

    class MockGridSearchCV:
        def __init__(self, estimator, param_grid=None, cv=None, scoring=None, verbose=0, n_jobs=None):
            self.estimator = estimator
            self.param_grid = param_grid
            self.best_params_ = {}
            self.best_score_ = 1.0
            self.best_estimator_ = estimator

        def fit(self, X, y):
            self.estimator.fit(X, y)
            return self

    if 'steel_fault_detection' in sys.modules:
        del sys.modules['steel_fault_detection']

    with patch('pandas.read_csv', return_value=synthetic_df), \
         patch('sklearn.model_selection.GridSearchCV', MockGridSearchCV), \
         patch('joblib.dump'), \
         patch('matplotlib.pyplot.show'):
        import steel_fault_detection

    from imblearn.pipeline import Pipeline as ImbPipeline
    assert steel_fault_detection.X_train_scaled.shape[0] == len(steel_fault_detection.X_train)
    assert steel_fault_detection.X_test_scaled.shape[0] == len(steel_fault_detection.X_test)

    for model_name, grid in steel_fault_detection.param_grids.items():
        for key in grid:
            assert key.startswith('clf__'), f"{key} in {model_name} does not start with clf__"

    best_svm = steel_fault_detection.best_model['SVM']
    assert isinstance(best_svm, ImbPipeline)
    step_names = [name for name, _ in best_svm.steps]
    assert 'smote' in step_names
    assert 'clf' in step_names
    assert step_names.index('smote') < step_names.index('clf')

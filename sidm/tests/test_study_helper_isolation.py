"""Study helpers may share sidm.tools, but never import another study's code."""
from pathlib import Path
import ast
import json
import subprocess
import sys
import unittest
import warnings

from IPython.core.inputtransformer2 import TransformerManager


SIDM = Path(__file__).resolve().parents[1]
STUDIES = SIDM / 'studies'


class StudyHelperIsolation(unittest.TestCase):
    def test_study_imports_stay_in_their_directory(self):
        owners = {}
        for directory in STUDIES.iterdir():
            if directory.is_dir():
                for source in directory.glob('*.py'):
                    owners.setdefault(source.stem, set()).add(directory.name)
        transformer = TransformerManager()
        for directory in STUDIES.iterdir():
            if not directory.is_dir():
                continue
            for path in [*directory.glob('*.py'), *directory.glob('*.ipynb')]:
                if path.suffix == '.py':
                    sources = [path.read_text()]
                else:
                    notebook = json.loads(path.read_text())
                    sources = [transformer.transform_cell(''.join(cell['source']))
                               for cell in notebook['cells'] if cell['cell_type'] == 'code']
                for source in sources:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter('ignore', SyntaxWarning)
                            tree = ast.parse(source)
                    except SyntaxError:
                        # Older exploratory notebooks contain incomplete cells.
                        # All helper sources and the two maintained studies stay strict.
                        if path.suffix == '.py' or directory.name in ('ABCD_AN', 'ABCD_finalize'):
                            raise
                        continue
                    for node in ast.walk(tree):
                        imports = ([item.name for item in node.names] if isinstance(node, ast.Import)
                                   else [node.module] if isinstance(node, ast.ImportFrom) and node.module
                                   else [])
                        for name in imports:
                            other = owners.get(name, set()) - {directory.name}
                            self.assertFalse(other, f'{path}: import {name} crosses into {other}')

    def test_finalize_contains_only_two_helpers(self):
        self.assertEqual({p.name for p in (STUDIES / 'ABCD_finalize').glob('*.py')},
                         {'abcd_finalize_common.py', 'abcd_finalize_plots.py'})

    def test_an_contains_only_two_static_helpers(self):
        directory = STUDIES / 'ABCD_AN'
        self.assertEqual({p.name for p in directory.glob('*.py')},
                         {'abcd_an_common.py', 'abcd_an_plots.py'})
        for path in directory.glob('*.py'):
            tree = ast.parse(path.read_text())
            runtime_source_execution = [node for node in ast.walk(tree)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == 'exec']
            self.assertFalse(runtime_source_execution, path)

    def test_fresh_imports_do_not_load_other_study_code(self):
        script = r'''
import importlib.abc
import importlib.machinery
from pathlib import Path
import sys

sidm = Path(sys.argv[1])
directory = sidm / 'studies' / sys.argv[2]
sys.path[:0] = [str(directory), str(sidm.parent)]

class LocalStudyOnly(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec and spec.origin and spec.origin not in ('built-in', 'frozen'):
            origin = Path(spec.origin).resolve()
            if origin.is_relative_to(sidm / 'studies') and not origin.is_relative_to(directory):
                raise ImportError(f'Cross-study helper import: {fullname} from {origin}')
        return spec

sys.meta_path.insert(0, LocalStudyOnly())
for name in sys.argv[3:]:
    __import__(name)
for source in sorted(directory.glob('*.py')):
    __import__(source.stem)
print('Independent helper imports passed:', directory.name)
'''
        cases = [('ABCD_finalize', 'abcd_finalize_plots', 'abcd_finalize_common'),
                 ('ABCD_finalize', 'abcd_finalize_common', 'abcd_finalize_plots'),
                 ('ABCD_AN', 'abcd_an_plots', 'abcd_an_common'),
                 ('ABCD_AN', 'abcd_an_common', 'abcd_an_plots')]
        for directory, first, second in cases:
            with self.subTest(directory=directory, first=first):
                result = subprocess.run([sys.executable, '-B', '-c', script,
                    str(SIDM), directory, first, second], text=True, capture_output=True,
                    timeout=120, cwd=SIDM)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()

"""Offline hardware profiles and setup/desktop guards. No models or account required."""
import contextlib
import io
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ['QT_QPA_PLATFORM'] = 'offscreen'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pc_specs as specs
from install import setup_windows as setup
import lens
import local_engine
from qa_style.logos import Settings

cpu = specs.Machine(8, 16)
basic = specs.Machine(2, 4)
small = specs.Machine(8, 16, '6GB test', 6144, 12040)
mid = specs.Machine(8, 16, '8GB test', 8188, 12040)
large = specs.Machine(12, 32, '12GB test', 12284, 12050)
old = specs.Machine(12, 32, 'older driver', 16384, 11080)
assert not specs.advice('light', cpu) and not specs.advice('restore', cpu)
assert not specs.advice('api', basic) and specs.advice('light', basic)
assert all(specs.cuda_problem(pc) for pc in (cpu, small, old))
assert not specs.cuda_problem(mid) and specs.advice('precise', mid)
assert not specs.cuda_problem(large) and not specs.advice('precise', large)

for pc, keys, wanted in [
    (cpu, ['2', '1'], 'light'), (small, ['2', '0'], None),
    (old, ['2', '3'], 'api'), (basic, ['1', '', '0'], None),
    (mid, ['2', '', '1'], 'light'), (mid, ['2', 'Y'], 'precise'),
    (large, ['2'], 'precise'), (cpu, ['4'], 'restore'),
]:
    with patch.object(specs, 'machine', return_value=pc), patch('builtins.input', side_effect=keys), \
         patch.object(setup, 'install') as install, contextlib.redirect_stdout(io.StringIO()):
        assert setup.main() == 0
        if wanted:
            install.assert_called_once_with(wanted)
        else:
            install.assert_not_called()

with patch.object(specs, 'machine', return_value=large):
    with patch.object(specs, 'free_vram', return_value=6400):
        assert specs.load_problem(True) and not specs.load_problem(False)
        with patch.object(local_engine, '_Server') as server:
            try:
                local_engine._acquire(lambda s: None, True)
            except RuntimeError as exc:
                assert '7GB' in str(exc)
            else:
                raise AssertionError('cold load should be blocked')
            server.assert_not_called()
    with patch.object(specs, 'free_vram', return_value=None):
        assert not specs.load_problem(True)

app = lens.app()
with patch.object(lens, 'QSettings', return_value=Settings()), \
     patch.object(lens.C.windll.user32, 'RegisterHotKey', return_value=False), \
     patch.object(specs, 'machine', return_value=small):
    w = lens.Lens()
    assert w.provider.currentIndex() == 2
    w.provider.setCurrentIndex(0)
    assert w.provider.currentIndex() == 2 and '8GB' in w.note.text()
    w.hand.setChecked(True)
    assert not w.hand.isChecked()
    with patch.object(lens.QMessageBox, 'information') as show:
        w.showSpecs()
        assert '6GB test' in show.call_args.args[2]
    with patch.object(specs, 'machine', return_value=basic), \
         patch.object(lens.QMessageBox, 'warning', return_value=lens.QMessageBox.Cancel) as warn:
        assert not w.checkSpecs()
        w.styleBox.setCurrentIndex(lens.API_WHOLE)
        assert w.checkSpecs() and warn.call_count == 1
        w.styleBox.setCurrentIndex(1)
        warn.return_value = lens.QMessageBox.Yes
        assert w.checkSpecs() and w.checkSpecs() and warn.call_count == 2
    w.close()
print('PASS setup, desktop, mixed modes, GPU capacity, driver and cold-load checks')

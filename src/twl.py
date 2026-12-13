"""Compatibility shim: the TWL06 dictionary module now lives in scrabble_vision/twl.py."""
import importlib.util as _ilu
import pathlib as _pl

_path = _pl.Path(__file__).resolve().parents[1] / "scrabble_vision" / "twl.py"
_spec = _ilu.spec_from_file_location("_twl06", _path)
_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

check, iterator, children, anagram = _mod.check, _mod.iterator, _mod.children, _mod.anagram

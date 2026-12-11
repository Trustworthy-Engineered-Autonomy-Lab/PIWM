import sys
import runpy
import pathlib
import types

# Compatibility for checkpoints serialized with pathlib._local
compat = types.ModuleType("pathlib._local")

for name in (
    "Path",
    "PurePath",
    "PosixPath",
    "WindowsPath",
    "PurePosixPath",
    "PureWindowsPath",
):
    if hasattr(pathlib, name):
        setattr(compat, name, getattr(pathlib, name))

sys.modules["pathlib._local"] = compat
setattr(pathlib, "_local", compat)

script = "/home/anish.mannem/tea-lab/PIWM/spatial_ae/evaluate_spatial_ae_v2_4.py"

sys.argv = [script] + sys.argv[1:]
runpy.run_path(script, run_name="__main__")

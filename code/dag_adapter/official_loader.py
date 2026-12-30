"""Load official baseline sources read-only, with explicit, recorded rewrites.

Several official repositories contain research code with hard-coded devices,
node counts or import roots.  P38 never edits `official_repositories/`; instead
the source text is loaded here and a *declared* list of string substitutions is
applied.  Every substitution is returned with the module so that
`reports/BASELINE_ADAPTER_DIFF.md` can list it verbatim.
"""
import hashlib
import types
from pathlib import Path

import torch.nn as nn

HERE = Path(__file__).resolve().parent
P38_ROOT = HERE.parent
from .paths import REPO_ROOT  # P38.0 official sources, read-only


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_official(relative_path, module_name, replacements=None):
    """Exec an official file under `module_name` after declared replacements.

    replacements: list of (old, new) exact substrings.  Each must occur at
    least once, otherwise a ValueError is raised (protects against silently
    stale patches).
    """
    path = REPO_ROOT / relative_path
    source = path.read_text(encoding="utf-8")
    original_sha = sha256_text(source)
    applied = []
    for old, new in replacements or []:
        count = source.count(old)
        if count == 0:
            raise ValueError(f"declared rewrite not found in {relative_path}: {old!r}")
        source = source.replace(old, new)
        applied.append(dict(file=relative_path, old=old, new=new, occurrences=count))
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    module.P38_SOURCE_SHA256 = original_sha
    module.P38_REWRITES = applied
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


class BaseModel(nn.Module):
    """Minimal stand-in for CauAir's `src/base/model.py` (same constructor)."""

    def __init__(self, node_num, input_dim, output_dim, seq_len=24, horizon=24):
        super().__init__()
        self.node_num = node_num
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.horizon = horizon


def cauair_base_module():
    """A module object exposing BaseModel for rewritten CauAir model sources."""
    module = types.ModuleType("p38_cauair_base_model")
    module.BaseModel = BaseModel
    return module

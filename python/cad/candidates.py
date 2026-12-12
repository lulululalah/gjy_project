"""CAD operator profiles and stable source identities."""

from __future__ import annotations

import re

from pathlib import Path

def stage_stem(model_name):
    stem=Path(model_name).stem
    stem=re.sub(r'_wing_rivets(?:_decals)?$', '', stem)
    return re.sub(r'[^A-Za-z0-9._-]+', '_', stem).strip('_')

def verified_route(stem):
    if stem.startswith('27-_DC-10'):
        return 'split'
    if stem.startswith(('Airbus','Airplane_body','AULIRA_2','Gulfstream_G280')):
        return 'embedded'
    return 'generic'

def reconstruction_profile(stem):
    """Resolve the operator profile from the source identity, before renaming."""
    for prefix, profile in [('Gulfstream_G280', 'gulfstream-g280'),
                            ('Airplane_body', 'airplane-body'),
                            ('AULIRA_2', 'aulira'), ('Airbus', 'airbus')]:
        if stem.startswith(prefix):
            return profile
    return 'generic'

def intermediate_step_name(stem):
    if Path(stem).name != stem or not stem:
        raise ValueError('An intermediate STEP requires a single source stem')
    return f'{stem}_rivet_removed.step'

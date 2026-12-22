"""Verify canonical source/interval bindings and generated manuscript references."""
import hashlib
import json
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]


def main():
    cfg=json.loads((ROOT/'artifact/code/canonical_config.json').read_text())
    gen=ROOT/cfg['output_directory']
    prov=json.loads((gen/'asset_provenance.json').read_text())
    for group in ('inputs','outputs'):
        for name,expected in prov[group].items():
            name=name.replace('\\','/')
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,(group,name)
    source=json.loads((ROOT/'artifact/results'/cfg['source_run']/'x_effects.json').read_text())
    expected=source[cfg['effect_key']]['otsu_rai']['rho_hat']
    macros=dict(re.findall(r'\\csname res@([^\\]+)\\endcsname\{(.*)\}',(gen/'numbers.tex').read_text()))
    assert macros['e-rho']==f"{100*expected['point']:.1f}"
    assert macros['e-rho-ci']=='['+', '.join(f'{100*x:.1f}' for x in expected['ci'])+']'
    assert cfg['effect_key']=='noted_biascorr_xfit' and cfg['placebo_key']=='placebo_biascorr_xfit'
    assert cfg['queue_effect']==.461,'Observational estimate must not silently replace queue scenario'
    missing=[]
    for f in [ROOT/'manuscript/main.tex',*(ROOT/'manuscript/sections').glob('*.tex')]:
        for key in re.findall(r'\\res\{([^}]+)\}',f.read_text()):
            if key not in macros:missing.append((f.name,key))
    assert not missing,missing
    diagnostic=json.loads((ROOT/'artifact/results'/cfg['joint_file']).read_text())
    assert all(x['passed'] for x in diagnostic['reproduction'].values())
    for name,expected_hash in diagnostic['provenance']['binding'].items():
        name=name.replace('\\','/')
        # Raw panel is not distributed; check it when locally available.
        path=ROOT/name
        if name.startswith('artifact/data/') and not path.exists():continue
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected_hash,name
    assert diagnostic['eligibility']['treated_main']['n_excluded_union']==0
    assert diagnostic['eligibility']['treated_back8']['n_retained']==25777
    assert 'stopped' not in (ROOT/'manuscript/sections/01-introduction.tex').read_text()
    print('Canonical verification passed: source hashes, primary unit intervals, reproduction gates, eligibility and referenced macros.')


if __name__=='__main__':main()

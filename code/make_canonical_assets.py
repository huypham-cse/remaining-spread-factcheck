"""Generate primary assets from a named lineage, keeping received assets intact."""
import copy
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
os.environ.setdefault('SOURCE_DATE_EPOCH',str(int(datetime(2026,11,5,tzinfo=timezone.utc).timestamp())))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import make_paper_assets as legacy

ROOT=Path(__file__).resolve().parents[2]
RES=ROOT/'artifact/results'
CONFIG=Path(__file__).with_name('canonical_config.json')


def load(path):return json.loads(path.read_text(encoding='utf-8'))
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def fmt(x):return f'{x:.2f}'
def interval(x):return '['+', '.join(fmt(y) for y in x)+']' if x is not None else 'unsupported'


def project_unit_intervals(block):
    """Explicitly project archived unit-contribution summaries to the display schema.

    Top-5/top-20 values are points only. Displayed top-10 intervals and decile
    intervals use the named unit procedure, never the target-only fallback.
    """
    b=copy.deepcopy(block);u=b['otsu_rai']
    b['rho_hat_ci']=u['rho_hat']['ci']
    for rule,ci in u['capture10'].items():
        b['capture'][rule+'@0.1']['lo'],b['capture'][rule+'@0.1']['hi']=ci['ci']
    for name,ci in u['paired10'].items():
        b['paired'][name+'@0.1']={'mean':ci['point'],'lo':ci['ci'][0],'hi':ci['ci'][1]}
    for name,ci in u['strat'].items():b['strat'][name]={'mean':ci['point'],'lo':ci['ci'][0],'hi':ci['ci'][1]}
    for d,ci in u['deciles_rho'].items():b['deciles']['pred_remaining'][int(d)-1]['rho_ci']=ci['ci']
    return b


def figure_one(gen):
    """Numerical schematic, not an empirical individual potential-outcome plot."""
    plt.rcParams.update({'font.family':'sans-serif','font.size':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,1,figsize=(3.25,2.65),gridspec_kw={'height_ratios':[1.25,1]},layout='constrained')
    t=np.arange(37);past=400*(1-np.exp(-t/5));base=past[12]
    observed=np.where(t<=12,past,base+70*(1-np.exp(-(t-12)/8)))
    estimated=np.where(t<=12,past,base+180*(1-np.exp(-(t-12)/8)))
    ax=axes[0];ax.plot(t,observed,color='#0072B2',label='Observed trajectory (schematic)')
    ax.plot(t[t>=12],estimated[t>=12],ls='--',color='#CC79A7',label='Estimated no-note trajectory')
    ax.fill_between(t,observed,estimated,where=t>=12,color='#CC79A7',alpha=.16)
    ax.axvline(12,color='#777777',ls=':',lw=.8);ax.text(12.5,25,'Note displayed',fontsize=6.5)
    ax.annotate('Estimated\nreduction',xy=(28,470),xytext=(25,260),ha='center',color='#8b3e78',fontsize=6.5,
                arrowprops={'arrowstyle':'->','color':'#8b3e78','lw':.7})
    ax.set(xlim=(0,36),ylim=(0,800),yticks=[0,400,800],xticks=[0,12,24,36],ylabel='Cumulative reposts',xlabel='Post age (hours)')
    ax.legend(fontsize=5.8,loc='upper left',frameon=False)
    ax=axes[1]
    ax.barh([1,0],[25,180],color=['#E69F00','#009E73'],height=.55)
    ax.set(yticks=[1,0],yticklabels=['Large, mostly finished','Smaller, still growing'],xlabel='Remaining reposts (illustrative)',xlim=(0,220))
    ax.text(30,1,'Less left to prevent',va='center',fontsize=6.3);ax.text(184,0,'More',va='center',fontsize=6.3)
    fig.savefig(gen/'fig1_overview.pdf',bbox_inches='tight');fig.savefig(gen/'fig1_overview.png',dpi=300,bbox_inches='tight');plt.close(fig)


def main():
    cfg=load(CONFIG);gen=ROOT/cfg['output_directory'];gen.mkdir(parents=True,exist_ok=True)
    epath=RES/cfg['source_run']/'x_effects.json';qpath=RES/cfg['queue_file'];jpath=RES/cfg['joint_file']
    e=load(epath);q=load(qpath);j=load(jpath)
    if not all(x['passed'] for x in j['reproduction'].values()):raise ValueError('Canonical promotion requires passed reproduction')
    e['noted_biascorr']=project_unit_intervals(e[cfg['effect_key']]);e['placebo_biascorr']=project_unit_intervals(e[cfg['placebo_key']])
    # Legacy builder is reused only as a deterministic formatting library.
    # The primary effect/placebo and queue inputs are explicitly replaced here.
    original=legacy.L
    legacy.L=lambda name:e if name=='x_effects.json' else q if name=='x_queue.json' else original(name)
    legacy.GEN=str(gen)
    legacy.BLUE,legacy.ORANGE,legacy.AQUA,legacy.YELLOW,legacy.MAGENTA,legacy.VIOLET='#0072B2','#D55E00','#009E73','#E69F00','#CC79A7','#56B4E9'
    legacy.main()
    plt.gcf().savefig(gen/'fig_main.png',dpi=300,bbox_inches='tight');plt.close('all')
    queue_tex=(gen/'tab_queue.tex').read_text().replace('Hawkes intensity $\\hat\\lambda$','Decayed-count proxy').replace('Published & Stress','Legacy-source & Stress').replace('Constant effect $\\rho=0.461$','Constant effect $a=0.461$').replace('true $\\rho_i$','true $a_i$')
    (gen/'tab_queue.tex').write_text(queue_tex,encoding='utf-8')
    primary=j['results'][j['primary_strata']]['gbm_xfit'];group=j['results']['group_specific_rank_deciles']['gbm_xfit']
    macros={
        'JointSlope':fmt(primary['treated_minus_placebo_slope_pp_per_decile']['point']),
        'JointSlopeRange':interval(primary['treated_minus_placebo_slope_pp_per_decile']['percentile_sensitivity_range']),
        'JointPolicy':fmt(primary['treated_minus_placebo_policy']['point']),
        'JointPolicyRange':interval(primary['treated_minus_placebo_policy']['percentile_sensitivity_range']),
        'GroupSlope':fmt(group['treated_minus_placebo_slope_pp_per_decile']['point']),
        'GroupSlopeRange':interval(group['treated_minus_placebo_slope_pp_per_decile']['percentile_sensitivity_range']),
        'JointBlocks':str(j['block_count']),
        'CorrectedPreT':f"{100*j['revised_pre_display']['treated_back4']['observed_over_corrected_minus_one']:.1f}",
        'CorrectedPreP':f"{100*j['revised_pre_display']['placebo_back4']['observed_over_corrected_minus_one']:.1f}"}
    (gen/'joint_numbers.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in macros.items())+'\n',encoding='utf-8')
    rows=[]
    for strata,label in [('common_treated_score_thresholds','Common score bins'),('group_specific_rank_deciles','Group rank bins')]:
        for cor in ['gbm_xfit','gbm','linear','plain_H2']:
            r=j['results'][strata][cor];v=r['treated_minus_placebo_slope_pp_per_decile'];p=r['treated_minus_placebo_policy']
            rows.append(f"{label} & {cor.replace('_',r'\_')} & {fmt(v['point'])} {interval(v['percentile_sensitivity_range'])} & {fmt(p['point'])} {interval(p['percentile_sensitivity_range'])}\\\\")
    (gen/'tab_joint.tex').write_text('\\begin{tabular}{llrr}\n\\toprule\nStrata & Correction & Slope difference (pp/decile) & Policy difference (reposts)\\\\\n\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\n\\end{tabular}\n',encoding='utf-8')
    rows=[]
    for lineage,label in [('','Legacy paths'),('rerun-20261011','Corrected paths')]:
        qq=load(RES/lineage/'x_queue.json');c=next(x for x in qq['cells'] if x['variant']=='const' and x['capacity']==.1 and x['lag_h']==0)
        for key,name in [('velocity','Velocity'),('pred_virality_pois_minus_N','Final size minus count'),('hoarc','HOaRC-style')]:
            v=c['paired']['pred_remaining-'+key]
            rows.append(f"{label} & {name} & {100*v['mean']:.2f} [{100*v['lo']:.2f}, {100*v['hi']:.2f}]\\\\")
    (gen/'tab_queue_paired.tex').write_text('\\begin{tabular}{llr}\n\\toprule\nPaths & Comparator & Paired gap (pp of greedy)\\\\\n\\midrule\n'+'\n'.join(rows)+'\n\\bottomrule\n\\end{tabular}\n',encoding='utf-8')
    monthly=ROOT/'manuscript/generated/revision_monthly_queue.tex'
    (gen/'revision_monthly_queue.tex').write_text(monthly.read_text().replace('Hawkes','Decay'),encoding='utf-8')
    figure_one(gen)
    inputs=[CONFIG,epath,qpath,jpath,Path(__file__),Path(legacy.__file__),monthly]
    secondary=[RES/x for x in ['x_main.json','x_iid.json','x_matched_all.json','x_h24.json','x_scaled.json','x_fixed.json','semi_twitter_main.json','semi_weibo_main.json','prep_x_stats.json','cn_delays.json','descriptives.json','prep_twitter_stats.json','prep_weibo_stats.json','sim_families.json','theory_check.json']]
    (gen/'asset_provenance.json').write_text(json.dumps({'config':cfg,'primary_interval_scope':'unit contributions; fixed forecasts/matches; q10 and decile display intervals explicitly projected','secondary_scope':'Received legacy secondary studies retain their source lineage','inputs':{p.resolve().relative_to(ROOT).as_posix():digest(p) for p in inputs+secondary},'outputs':{p.resolve().relative_to(ROOT).as_posix():digest(p) for p in gen.iterdir() if p.is_file() and p.name!='asset_provenance.json'}},indent=2)+'\n',encoding='utf-8')
    print('Canonical assets:',gen)


if __name__=='__main__':main()

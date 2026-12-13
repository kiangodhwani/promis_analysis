#!/usr/bin/env python3
"""AMP-SCZ baseline PROMIS clusters vs 60-day pooled post-baseline actigraphy.

Uses the original baseline PROMIS-only k=3 CHR assignments and daily actigraphy
reconstructed for CHR and healthy controls. For each person include all usable
actigraphy days +1 through +60 after baseline PROMIS, require at least 14 usable
days total, and compute pooled participant-level features directly from those days.

Two tables: between baseline CHR clusters, and HC vs baseline CHR clusters.
Run: python scripts/08_actigraphy_60day_comparisons.py
"""
from pathlib import Path
from paths import PROJECT_ROOT, input_path
import argparse
import warnings
import shutil
import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from patsy import dmatrix
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment

ROOT = PROJECT_ROOT
SRI_M2 = input_path("PROMIS_MONTH2")
SOCDEM = input_path("SOCDEM")
IDS = ['subjectkey', 'src_subject_id']
SRC = {
 'sleep_duration': 'sleep_duration (hrs)',
 'sleep_onset': 'sleep_onset_from6pm (hrs)',
 'wake_time': 'wake_time_from6pm (hrs)',
 'sleep_immobility': 'sleep_immobility (%)',
 'wake_activity': 'wake_activity (%)',
 'off_wrist': 'off_wrist (mins)',
}
LABELS = {
 'sleep_duration_mean': 'Sleep duration (hours)',
 'sleep_onset_mean': 'Sleep onset timing (hours from 6 PM)',
 'wake_time_mean': 'Wake time (hours from 6 PM)',
 'sleep_immobility_mean': 'Sleep immobility (%)',
 'wake_activity_mean': 'Wake activity (%)',
 'sleep_duration_sd': 'Sleep duration variability (SD hours)',
 'sleep_onset_sd': 'Sleep onset variability (circular SD hours)',
 'wake_time_sd': 'Wake time variability (circular SD hours)',
 'sleep_immobility_sd': 'Sleep immobility variability (SD)',
 'wake_activity_sd': 'Wake activity variability (SD)',
 'off_wrist_mean': 'Off-wrist time (minutes)',
 'off_wrist_sd': 'Off-wrist variability (SD minutes)',
}
SUBSTANTIVE = list(LABELS)[:10]

def read(path):
    if not path.is_file(): raise FileNotFoundError(f'Required file not found: {path}')
    df = pd.read_csv(path, low_memory=False, dtype={x:'string' for x in IDS})
    for x in IDS: df[x] = df[x].str.strip()
    return df

def unique(df, name):
    if df.duplicated(IDS).any(): raise ValueError(f'{name}: duplicate participant IDs, investigate before rerunning')

def circ(series, sd=False):
    v = pd.to_numeric(series, errors='coerce').dropna().to_numpy(dtype=float)
    if len(v) < (2 if sd else 1): return np.nan
    a = v * (2*np.pi/24)
    sine, cosine = np.sin(a).mean(), np.cos(a).mean()
    if sd:
        r = np.clip(np.hypot(sine, cosine), 1e-12, 1)
        return float(np.sqrt(-2*np.log(r))*24/(2*np.pi))
    return float(np.mod(np.arctan2(sine, cosine), 2*np.pi)*24/(2*np.pi))

def load_daily(path, label):
    d = read(path)
    needed = IDS + ['calendar_date','days_from_baseline','data_availability', *SRC.values()]
    absent = set(needed) - set(d.columns)
    if absent:
        raise ValueError(f'{label} reconstructed daily data missing columns: {sorted(absent)}')
    d['calendar_date'] = pd.to_datetime(d['calendar_date'], errors='coerce').dt.normalize()
    for col in ['days_from_baseline','data_availability', *SRC.values()]:
        d[col] = pd.to_numeric(d[col], errors='coerce').replace([-300,-900,-99],np.nan)
    if d.duplicated(IDS+['calendar_date']).any():
        raise ValueError(f'{label}: duplicate participant/calendar date rows; investigate reconstruction')
    # Confirm each participant's reconstructed baseline anchor is internally consistent.
    known = d.loc[d['calendar_date'].notna() & d['days_from_baseline'].notna(), IDS+['calendar_date','days_from_baseline']].copy()
    known['anchor'] = known['calendar_date'] - pd.to_timedelta(known['days_from_baseline'],unit='D')
    inconsistent = known.groupby(IDS, dropna=False)['anchor'].nunique()
    if (inconsistent>1).any():
        raise ValueError(f'{label}: inconsistent reconstructed baseline dates for some participants')
    return d

def pooled_features(daily, label, min_day=1, max_day=60, min_usable=14):
    window = daily.loc[daily['days_from_baseline'].between(min_day,max_day)].copy()
    window['usable'] = (window['data_availability'].fillna(0).gt(0)
        & window['off_wrist (mins)'].fillna(1440).lt(1440)
        & window['sleep_duration (hrs)'].notna())
    counts = window.groupby(IDS,dropna=False).agg(
        days_recorded=('calendar_date','nunique'),usable_days=('usable','sum')
    ).reset_index()
    all_ids=daily[IDS].drop_duplicates().copy()
    audit=all_ids.merge(counts,on=IDS,how='left',validate='one_to_one')
    audit[['days_recorded','usable_days']]=audit[['days_recorded','usable_days']].fillna(0).astype(int)
    audit['eligible']=audit['usable_days'].ge(min_usable)
    audit['population']=label
    audit['window_start_day']=min_day
    audit['window_end_day']=max_day
    usable = window.loc[window['usable']].merge(audit.loc[audit['eligible'],IDS],on=IDS,how='inner',validate='many_to_one')
    result=[]
    for key,g in usable.groupby(IDS):
        record=dict(zip(IDS,key));record['usable_days']=len(g)
        record['first_usable_day']=int(g['days_from_baseline'].min())
        record['last_usable_day']=int(g['days_from_baseline'].max())
        for name,col in SRC.items():
            record[name+'_mean']=circ(g[col]) if name in ('sleep_onset','wake_time') else g[col].mean()
            record[name+'_sd']=circ(g[col],True) if name in ('sleep_onset','wake_time') else g[col].std(ddof=1)
        result.append(record)
    result=pd.DataFrame(result,columns=IDS+['usable_days','first_usable_day','last_usable_day']+list(LABELS))
    return result,audit

def format_p(v):
    return '' if pd.isna(v) else ('< .001' if v<0.001 else f'{v:.3f}')

def contrasts(frame, outcome, order, covariates):
    x = frame[['group','age_years','sex',outcome]].dropna().copy()
    actual=[g for g in order if (x['group']==g).any()]
    x['group'] = pd.Categorical(x['group'], categories=actual)
    if x['group'].nunique() < 2 or len(x)<12: return None
    fit = smf.ols(f'{outcome} ~ C(group) + age_years + C(sex)',data=x).fit(cov_type='HC3')
    # Estimate marginal means standardized over pooled observed age/sex distribution.
    # Each group's hypothetical members have the same covariate distribution.
    matrices={}; means={}; ses={}
    for grp in order:
        if (x['group']==grp).sum()==0: continue
        hypothetical=x[['age_years','sex','group']].copy()
        hypothetical['group']=pd.Categorical([grp]*len(hypothetical), categories=actual)
        # Rebuild from the same model formula. PandasData has no design_info
        # attribute in some statsmodels versions. Align columns explicitly.
        design=dmatrix('C(group) + age_years + C(sex)', hypothetical, return_type='dataframe')
        unknown=set(design.columns)-set(fit.params.index)
        if unknown: raise ValueError(f'Unexpected marginal-mean design columns: {unknown}')
        design=design.reindex(columns=fit.params.index, fill_value=0.0)
        v=design.to_numpy().mean(axis=0)
        matrices[grp]=v
        means[grp]=float(v@fit.params)
        ses[grp]=float(np.sqrt(max(0,v@fit.cov_params()@v)))
    # Joint robust Wald test for all group coefficients, using actual fitted design.
    group_idx=[i for i,n in enumerate(fit.params.index) if n.startswith('C(group)')]
    if not group_idx: return None
    R=np.eye(len(fit.params))[group_idx,:]
    try: omnibus=float(fit.wald_test(R,scalar=True,use_f=False).pvalue)
    except Exception: omnibus=np.nan
    pairs=[]
    for i,a in enumerate(order):
        for b in order[i+1:]:
            if a not in matrices or b not in matrices: continue
            v=matrices[a]-matrices[b]
            diff=float(v@fit.params)
            se=float(np.sqrt(max(0,v@fit.cov_params()@v)))
            p=float(2*norm.sf(abs(diff/se))) if se>0 else np.nan
            pairs.append({'variable':outcome,'comparison':f'{a} vs {b}', 'group_a':a,'group_b':b,
                          'adjusted_difference':diff,'robust_se':se,'p_raw':p})
    if pairs:
        pvals=[r['p_raw'] for r in pairs]
        good=np.isfinite(pvals)
        adjusted=np.full(len(pairs),np.nan)
        if np.any(good): adjusted[good]=multipletests(np.array(pvals)[good],method='holm')[1]
        for r,p in zip(pairs,adjusted): r['p_holm']=p
    return {'n':len(x),'n_by_group':x.groupby('group',observed=True).size().to_dict(),
            'omnibus_p':omnibus,'means':means,'ses':ses,'pairs':pairs}

def tabulate(data, order, output, label):
    output.mkdir(parents=True, exist_ok=True)
    frame=data.copy()
    frame['group']=pd.Categorical(frame['group'],categories=order)
    frame.to_csv(output/'analysis_dataset.csv',index=False)
    overall_sizes = frame.groupby('group', observed=True).size().to_dict()
    omni=[]; pair=[]; rows=[]
    for outcome,desc in LABELS.items():
        res=contrasts(frame,outcome,order,['age_years','sex'])
        o={'variable':outcome,'label':desc,'omnibus_hc3_p':res['omnibus_p'] if res else np.nan,
           'n_analytic':res['n'] if res else 0}
        omni.append(o)
        if res: pair.extend(res['pairs'])
        row={'Variable':desc}
        for grp in order:
            n= int(res['n_by_group'].get(grp,0)) if res else 0
            row[f'{grp} (n)']=n
            row[grp] = f"{res['means'][grp]:.2f} ± {res['ses'][grp]:.2f}" if res and grp in res['means'] else ''
        row['p-value']=format_p(o['omnibus_hc3_p'])
        rows.append(row)
    omnibus=pd.DataFrame(omni)
    # Multiplicity across ten substantive outcomes (QC reported separately).
    mask=omnibus['variable'].isin(SUBSTANTIVE)&omnibus['omnibus_hc3_p'].notna()
    omnibus['p_bh_fdr']=np.nan
    if mask.any(): omnibus.loc[mask,'p_bh_fdr']=multipletests(omnibus.loc[mask,'omnibus_hc3_p'],method='fdr_bh')[1]
    pairs=pd.DataFrame(pair)
    if not pairs.empty: pairs.to_csv(output/'pairwise_hc3_holm.csv',index=False)
    else: pd.DataFrame(columns=['variable','comparison','p_raw','p_holm']).to_csv(output/'pairwise_hc3_holm.csv',index=False)
    omnibus.to_csv(output/'omnibus_hc3_fdr.csv',index=False)
    for row,o in zip(rows,omni):
        match=omnibus.loc[omnibus['variable']==o['variable']].iloc[0]
        row['BH-FDR p']=format_p(match['p_bh_fdr'])
        if not pairs.empty:
            significant=pairs[(pairs['variable']==o['variable']) & (pairs['p_holm']<.05)]
            def directional_label(r):
                # adjusted_difference = mean(group_a) - mean(group_b)
                left = r.group_a.replace('Cluster ', '')
                right = r.group_b.replace('Cluster ', '')
                if r.adjusted_difference > 0:
                    return f'{left} > {right}'
                if r.adjusted_difference < 0:
                    return f'{right} > {left}'
                return f'{left} = {right}'
            row['Post-hoc (Holm p < .05)']='; '.join(directional_label(r) for r in significant.itertuples())
        else: row['Post-hoc (Holm p < .05)']=''
    # Match baseline publication layout, retaining full numeric inference in Omnibus/Post-hoc sheets.
    table = pd.DataFrame(rows)
    table['p-value, adjusted p-value'] = [
        f"{row['p-value']}, {row['BH-FDR p'] or 'N/A'}" for _, row in table.iterrows()
    ]
    table['Post-hoc'] = table['Post-hoc (Holm p < .05)']
    rename_groups = {grp: f'{grp} (N={overall_sizes.get(grp, 0)})' for grp in order}
    table = table[['Variable'] + order + ['p-value, adjusted p-value', 'Post-hoc']]
    table = table.rename(columns=rename_groups)
    table.to_csv(output/'publication_table.csv',index=False)
    try:
        with pd.ExcelWriter(output/'publication_table.xlsx',engine='openpyxl') as writer:
            table.to_excel(writer,index=False,sheet_name='Table')
            omnibus.to_excel(writer,index=False,sheet_name='Omnibus')
            if not pairs.empty: pairs.to_excel(writer,index=False,sheet_name='Post-hoc')
            ws=writer.sheets['Table'];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
            from openpyxl.styles import Font,PatternFill,Alignment
            for c in ws[1]: c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='214567')
            for col in ws.columns:
                letter=col[0].column_letter
                ws.column_dimensions[letter].width=min(64,max(17,max(len(str(c.value or '')) for c in col)+2))
            for row_ in ws.iter_rows(min_row=2):
                for c in row_: c.alignment=Alignment(vertical='top',wrap_text=True)
    except ImportError: warnings.warn('openpyxl not installed; CSV tables saved instead')
    with open(output/'README.txt','w') as f:
        f.write(f'{label}\nOriginal BASELINE PROMIS k=3 clusters; actigraphy days +1 to +60 after BASELINE, >=14 usable days in full window.\n'
                'Usable: availability>0, off-wrist<1440 min, duration observed.\n'
                'Adjusted marginal mean ± HC3 robust SE; age/sex-adjusted OLS.\n'
                'Omnibus robust Wald chi-square p; BH-FDR on ten sleep outcomes only.\n'
                'Pairwise two-sided HC3 normal-Wald p; Holm across group pairs per outcome.\n'
                'Timing means circular (hours from 6 PM); timing SD circular.\n'
                'Participant features computed from all usable days in +1 to +60 window; not averages of 28-day summaries. Outcome-specific complete cases.\n'
                'Publication table header N is the eligible group N; see Omnibus for outcome-specific analytic N.\n'
                'N/A in BH-FDR column identifies QC outcomes excluded from the ten-outcome FDR family.\n'
                f"Analytic group sizes: {frame.groupby('group',observed=True).size().to_dict()}\n")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--socdem',type=Path,default=SOCDEM)
    parser.add_argument('--max-day',type=int,default=60,help='End of analysis window, days after baseline (default 60)')
    args=parser.parse_args();root=args.root
    if args.max_day < 14: raise ValueError('--max-day must be at least 14')
    output=root/f'baseline_clusters_{args.max_day}day_actigraphy'
    output.mkdir(parents=True,exist_ok=True)
    cluster_path=root/'promis_clustering_results/k3/tables/k3_cluster_assignments.csv'
    assignments=read(cluster_path)
    if 'cluster' not in assignments: raise ValueError('Cluster assignment file lacks cluster column')
    assignments=assignments[IDS+['cluster']].copy()
    unique(assignments,'baseline k=3 cluster assignments')
    assignments['cluster']=pd.to_numeric(assignments['cluster'],errors='raise').astype(int)
    if not assignments['cluster'].isin([1,2,3]).all(): raise ValueError('Expected original k=3 clusters 1,2,3')
    chr_daily=load_daily(root/'actigraphy_feature_set/daily/actigraphy_daily_reconstructed_dates.csv','CHR')
    hc_daily=load_daily(root/'hc_actigraphy_feature_set/daily/hc_actigraphy_daily_reconstructed_dates.csv','HC')
    chr_feat,chr_audit=pooled_features(chr_daily,'CHR',max_day=args.max_day)
    hc_feat,hc_audit=pooled_features(hc_daily,'HC',max_day=args.max_day)
    chr_feat.to_csv(output/'chr_pooled_actigraphy_features.csv',index=False)
    hc_feat.to_csv(output/'hc_pooled_actigraphy_features.csv',index=False)
    audit=pd.concat([chr_audit,hc_audit],ignore_index=True)
    audit.to_csv(output/'actigraphy_eligibility_audit.csv',index=False)
    soc=read(args.socdem)
    necessary=IDS+['chrdemo_age_mos_chr','sex']
    missing=set(necessary)-set(soc)
    if missing: raise ValueError(f'SOCDEM missing columns: {sorted(missing)}')
    soc=soc[necessary].copy()
    soc['age_years']=pd.to_numeric(soc['chrdemo_age_mos_chr'],errors='coerce')/12
    soc=soc[IDS+['age_years','sex']].drop_duplicates()
    unique(soc,'SOCDEM demographics')
    master=read(root/'promis_clustering/ampscz_promis_sleep_master.csv')
    unique(master,'PROMIS master')
    backup=master[IDS+['age_years','sex']].copy()
    demo=backup.merge(soc,on=IDS,how='left',validate='one_to_one',suffixes=('_master','_soc'))
    demo['age_years']=demo['age_years_soc'].combine_first(pd.to_numeric(demo['age_years_master'],errors='coerce'))
    demo['sex']=demo['sex_soc'].combine_first(demo['sex_master'])
    demo=demo[IDS+['age_years','sex']]
    ch=assignments.merge(chr_feat,on=IDS,how='inner',validate='one_to_one').merge(demo,on=IDS,how='left',validate='one_to_one')
    ch['group']='Cluster '+ch['cluster'].astype(str)
    hc=hc_feat.merge(soc,on=IDS,how='left',validate='one_to_one')
    hc['group']='HC'
    order=['Cluster 1','Cluster 2','Cluster 3']
    tabulate(ch,order,output/'between_clusters','Baseline PROMIS clusters; pooled 60-day actigraphy')
    tabulate(pd.concat([hc,ch],ignore_index=True),['HC']+order,output/'hc_vs_clusters','HC vs baseline PROMIS clusters; pooled 60-day actigraphy')
    pub=output/'publication_tables';pub.mkdir(exist_ok=True)
    for category,short in [('between_clusters','BaselineClusters_Comparison'),('hc_vs_clusters','HC_vs_BaselineClusters')]:
        for ext in ('csv','xlsx'):
            src=output/category/f'publication_table.{ext}'
            if src.exists(): shutil.copy2(src,pub/f'{args.max_day}DayActigraphy_{short}.{ext}')
    (pub/'README.txt').write_text(
       f'Original BASELINE PROMIS-only k=3 clusters. Pooled actigraphy from days +1 through +{args.max_day} after BASELINE PROMIS date.\n'
       'Eligibility: at least 14 usable daily records anywhere in the entire window.\n'
       'Usable day: positive availability; off-wrist <1440 minutes; observed sleep duration.\n'
       'Metrics recomputed across all usable days, including circular timing statistics.\n'
       'The tables report adjusted marginal means ± HC3 robust SE, age/sex adjusted; Holm posthoc; BH-FDR across ten substantive outcomes only.\n'
       'The two off-wrist QC outcomes are not FDR adjusted.\n'
       'Header N is eligible cohort size; see omnibus outputs for model-specific N.\n'
       'Observations across a 60-day window may be unevenly distributed; consult the eligibility audit and participant features.\n'
       'Comparisons are cross-sectional associations with baseline group labels, not a within-person longitudinal model.\n', encoding='utf-8')
    summary={'window_days':args.max_day,'n_original_baseline_clusters':len(assignments),
       'n_chr_eligible_and_clustered':len(ch),'n_hc_eligible':len(hc),
       **{f'n_cluster_{k}':int((ch['cluster']==k).sum()) for k in [1,2,3]}}
    pd.DataFrame([summary]).to_csv(output/'sample_summary.csv',index=False)
    print('\nBASELINE CLUSTERS + POOLED ACTIGRAPHY\n',pd.DataFrame([summary]).to_string(index=False))
    print('Publication tables:',pub)

if __name__=='__main__': main()

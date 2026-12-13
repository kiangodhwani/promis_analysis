#!/usr/bin/env python3
"""Publication Table 1 for complete-case baseline PROMIS sleep clustering (CHR).

Only original PROMIS k=3 cluster assignment IDs define the sample; the clusters
are NOT used for grouping. Reads raw SOCDEM; never uses the old master age field.
Outputs Table1.xlsx (formatted), Table1.md, Table1.csv and audit files.
"""
from pathlib import Path
from paths import PROJECT_ROOT, input_path
import argparse
import numpy as np
import pandas as pd

DEFAULT_ROOT = PROJECT_ROOT
DEFAULT_SOCDEM = input_path("SOCDEM")
IDS = ['subjectkey', 'src_subject_id']
MISSING = [-900, -300, -999, -99, -5]
RACE_CODES = {
    1: 'Indigenous/Aboriginal (includes some American Indian/Alaska Native)',
    2: 'East Asian', 3: 'Southeast Asian', 4: 'South Asian',
    5: 'Black/African/African American', 6: 'West/Central Asian or Middle Eastern',
    7: 'White/European/North American/Australian',
    8: 'Race code 8 — label unavailable in supplied dictionary',
    9: 'Mexican American', 10: 'Two or more races/mixed race',
    11: 'Prefer to self-describe', 12: 'Central/South American',
    99: 'Prefer not to answer',
}
EDUCATION = {
    4: 'Completed high school/secondary school (12th grade)',
    5: 'Partial college training',
    6: 'College or university education',
    3: 'Some high school/secondary school (grade 9–11)',
    7: 'Graduate or professional training',
    2: 'Junior high school (up to and including 8th grade)',
    1: 'Less than seven years of school',
}

def numeric(series):
    return pd.to_numeric(series, errors='coerce').replace(MISSING, np.nan)

def normalized_sex(row):
    sex = str(row.get('sex', '')).strip().upper()
    if sex in {'F', 'FEMALE'}: return 'Female'
    if sex in {'M', 'MALE'}: return 'Male'
    if sex == 'O': return 'Other'
    if sex == 'NR': return 'Not reported'
    alt = pd.to_numeric(row.get('chrdemo_sexassigned', np.nan), errors='coerce')
    return {1: 'Male', 2: 'Female', 3: 'Intersex', 4: 'Not reported', 5: 'Other'}.get(alt, np.nan)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--socdem', type=Path, default=DEFAULT_SOCDEM)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    assignment_path = args.root / 'promis_clustering_results/k3/tables/k3_cluster_assignments.csv'
    out = args.output or args.root / 'baseline_demographics_table1'
    out.mkdir(parents=True, exist_ok=True)
    for path in (assignment_path, args.socdem):
        if not path.exists(): raise FileNotFoundError(f'Cannot find: {path}')
    assignments = pd.read_csv(assignment_path, low_memory=False)
    soc = pd.read_csv(args.socdem, low_memory=False)
    for label, df in [('cluster assignments', assignments), ('SOCDEM', soc)]:
        missing = [col for col in IDS if col not in df.columns]
        if missing: raise ValueError(f'{label} missing ID columns: {missing}')
        for id_col in IDS:
            df[id_col] = df[id_col].astype('string').str.strip()
    if assignments[IDS].isna().any().any(): raise ValueError('Null IDs in cluster assignments')
    if assignments.duplicated(IDS).any(): raise ValueError('Duplicate participant IDs in assignments')
    if 'cluster' in assignments and not assignments['cluster'].isin([1,2,3]).all():
        raise ValueError('Cluster assignments contain invalid cluster IDs')
    n = len(assignments)
    if n != 1657: print(f'WARNING: expected 1,657 baseline complete PROMIS participants, observed {n}')

    # SOCDEM sometimes contains multiple visits. Select a baseline row where possible,
    # then the row with the most populated fields. Audit duplicates.
    needed = ['sex','chrdemo_sexassigned','chrdemo_age_mos_chr','chrdemo_age_yrs_chr',
              'chrdemo_age_mos3','chrdemo_edu_max','chrdemo_education','visit'] + [f'chrdemo_racial_back___{i}' for i in RACE_CODES]
    for col in needed:
        if col not in soc.columns: soc[col] = np.nan
    soc['_baseline_priority'] = soc['visit'].astype('string').str.contains(r'baseline|(?:^|[^a-z])bl(?:[^a-z]|$)', case=False, regex=True, na=False).astype(int)
    check_cols = ['sex','chrdemo_age_mos_chr','chrdemo_age_yrs_chr','chrdemo_age_mos3','chrdemo_edu_max'] + [f'chrdemo_racial_back___{i}' for i in RACE_CODES]
    soc['_completeness'] = soc[check_cols].notna().sum(axis=1)
    duplicate_rows = int(soc.duplicated(IDS, keep=False).sum())
    soc = soc.sort_values(['_baseline_priority','_completeness'], ascending=False).drop_duplicates(IDS,keep='first')
    sample = assignments[IDS].merge(soc, on=IDS, how='left', validate='one_to_one', indicator=True)
    matched = int((sample['_merge']=='both').sum())

    age_mos = numeric(sample['chrdemo_age_mos_chr']) / 12
    age_year = numeric(sample['chrdemo_age_yrs_chr'])
    manual_age = numeric(sample['chrdemo_age_mos3'])
    age = age_mos.combine_first(age_year).combine_first(manual_age)
    # Flag unusual ages rather than silently dropping them.
    age_suspicious = int(((age < 12) | (age > 65)).fillna(False).sum())
    age_source = np.select([age_mos.notna(), age_year.notna(), manual_age.notna()], ['age_months','age_years','manual_years'], default='missing')
    sex = sample.apply(normalized_sex, axis=1)
    education = numeric(sample['chrdemo_edu_max'])
    education_valid = education.isin(EDUCATION)
    edu_years = numeric(sample['chrdemo_education'])
    edu_years = edu_years.where(edu_years.between(0,20))  # 20 represents 20+ years (top coded)

    # A race response is available when at least one checkbox is explicitly 0 or 1;
    # prefer-not-to-answer alone is NOT counted as a race response.
    raw_race = pd.DataFrame(index=sample.index)
    for code in RACE_CODES:
        raw_race[code] = numeric(sample[f'chrdemo_racial_back___{code}']).where(lambda s: s.isin([0,1]))
    substantive = [c for c in RACE_CODES if c != 99]
    has_race_answer = (raw_race[substantive] == 1).any(axis=1)
    declined = raw_race[99] == 1
    # Denominator: respondents with at least one substantive selection, or an explicit all-zero answer.
    # In practice checkboxes may be 0 for a non-respondent, so the all-zero case is flagged in audit.
    any_coded = raw_race[substantive].notna().any(axis=1)
    race_den = int(has_race_answer.sum())
    if race_den == 0:
        raise ValueError('No affirmative race responses in the SOCDEM file: check coding and columns')
    race_unknown = (~has_race_answer) | declined

    records = []
    def add(label, value='', available=None, category=''):
        records.append({'Characteristic': label, f'Full sample, N = {n}': value,
                        'available_n': available, 'category': category})
    def fmt_count(count, denom):
        return f'{int(count)} ({100*count/denom:.1f}%)' if denom else 'NA'
    def subheading(title, available): add(title, '', int(available), title)

    subheading('Age, years', age.notna().sum())
    add('Mean ± SD', f'{age.mean():.2f} ± {age.std(ddof=1):.2f}' if age.notna().sum()>1 else 'NA', int(age.notna().sum()))
    subheading('Sex, n (%)', sex.notna().sum())
    sex_den=int(sex.notna().sum())
    for category in ['Female','Male','Other','Intersex','Not reported']:
        count=int((sex==category).sum())
        if count or category in ['Female','Male']: add(category,fmt_count(count,sex_den),sex_den)

    subheading('Race/background, n (%) — multiple selections permitted',race_den)
    race_categories = [
        ('White/European/North American/Australian', [7]),
        ('Asian (East, Southeast, South, West/Central Asian and Middle Eastern)', [2,3,4,6]),
        ('Two or more races/mixed race',[10]),
        ('Black/African/African American',[5]),
        ('Indigenous/Aboriginal persons',[1]),
        ('Mexican American',[9]),
        ('Central/South American',[12]),
        ('Prefer to self-describe',[11]),
        ('Race code 8 — label unverified',[8]),
    ]
    for label, codes in race_categories:
        selected=(raw_race[codes]==1).any(axis=1)
        add(label,fmt_count(selected.sum(),race_den),race_den)
    add('Unknown/not reported/prefer not to answer',fmt_count(race_unknown.sum(),n),n)
    add('Native Hawaiian/Pacific Islander — not separately identifiable', 'Not available',None)

    subheading('Highest educational attainment, n (%)',education_valid.sum())
    edu_den=int(education_valid.sum())
    for code,label in EDUCATION.items():
        add(label,fmt_count((education==code).sum(),edu_den),edu_den)
    # Optional years of education from SOCDEM; 20 means 20+ and is top-coded.
    subheading('Years of education (20 = 20+; top-coded)',edu_years.notna().sum())
    add('Mean ± SD', f'{edu_years.mean():.2f} ± {edu_years.std(ddof=1):.2f}' if edu_years.notna().sum()>1 else 'NA',int(edu_years.notna().sum()))

    table=pd.DataFrame(records)
    table[['Characteristic',f'Full sample, N = {n}']].to_csv(out/'Table1.csv',index=False)
    table.to_csv(out/'Table1_with_denominators.csv',index=False)
    with (out/'Table1.md').open('w') as f:
        f.write(f'| **Characteristic** | **Full sample, N = {n}** |\n|---|---:|\n')
        for _,r in table.iterrows():
            label=r['Characteristic']
            if label in ['Age, years','Sex, n (%)','Race/background, n (%) — multiple selections permitted','Highest educational attainment, n (%)','Years of education (20 = 20+; top-coded)']:
                label=f'**{label} (available n = {int(r["available_n"])})**'
            f.write(f'| {label} | {r[f"Full sample, N = {n}"]} |\n')
        f.write('\n*Note.* Percentages are calculated among available responses for each measure. Race categories may overlap; race category percentages use participants with at least one affirmative race selection as denominator. Unknown/not reported is relative to the full clustering sample. The dictionary does not identify a Native Hawaiian/Pacific Islander category separately. Education years are top-coded at 20+.\n')
    audit = {
        'baseline_clustering_sample_N':n,
        'SOCDEM_matched_N':matched,
        'SOCDEM_unmatched_N':n-matched,
        'SOCDEM_duplicate_rows_before_deduplication':duplicate_rows,
        'age_available_N':int(age.notna().sum()),
        'age_from_months_N':int((age_source=='age_months').sum()),
        'age_from_years_fallback_N':int((age_source=='age_years').sum()),
        'age_from_manual_years_fallback_N':int((age_source=='manual_years').sum()),
        'age_outside_12_to_65_N':age_suspicious,
        'sex_available_N':sex_den,
        'education_level_available_N':edu_den,
        'education_years_available_N':int(edu_years.notna().sum()),
        'race_respondents_at_least_one_selected_N':race_den,
        'race_declined_N':int(declined.sum()),
        'race_no_affirmative_selection_N':int((~has_race_answer).sum()),
        'race_zero_only_or_incomplete_checkbox_records_N':int((any_coded & ~has_race_answer).sum()),
        'race_multiple_substantive_categories_N':int(((raw_race[substantive]==1).sum(axis=1)>1).sum()),
        'race_unknown_code_8_selected_N':int((raw_race[8]==1).sum()),
        'education_unrecognized_nonmissing_codes_N':int((education.notna() & ~education_valid).sum()),
    }
    # Formatted Excel workbook built with openpyxl (locally installable).
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    except ImportError as exc:
        raise SystemExit(
            'Excel export requires openpyxl. Install with: '
            'python -m pip install openpyxl'
        ) from exc

    wb = Workbook()
    ws = wb.active
    ws.title = 'Table 1'
    val_col = f'Full sample, N = {n}'
    ws.append(['Characteristic', val_col])
    headings = {
        'Age, years', 'Sex, n (%)',
        'Race/background, n (%) — multiple selections permitted',
        'Highest educational attainment, n (%)',
        'Years of education (20 = 20+; top-coded)'
    }
    for _, r in table.iterrows():
        label = str(r['Characteristic'])
        heading = label in headings
        if heading:
            label += f' (available n = {int(r["available_n"])})'
        value = str(r[val_col]) if pd.notna(r[val_col]) else ''
        ws.append([label, value])
        row = ws.max_row
        if heading:
            for cell in ws[row]:
                cell.fill = PatternFill('solid', fgColor='E8F0F7')
                cell.font = Font(bold=True, color='17324D')
            ws.row_dimensions[row].height = 24

    for cell in ws[1]:
        cell.fill = PatternFill('solid', fgColor='17324D')
        cell.font = Font(bold=True, color='FFFFFF')
        cell.alignment = Alignment(vertical='center')
    ws.row_dimensions[1].height = 28
    ws.column_dimensions['A'].width = 78
    ws.column_dimensions['B'].width = 29
    ws.freeze_panes = 'A2'
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical='center', wrap_text=True)
    note = ('Note. Continuous variables are mean ± SD; categorical variables are n (%). '
            'Percentages use available responses; race selections may overlap. '
            'Race category percentages use participants with ≥1 affirmative selection; '
            'unknown/not reported uses the full N. Code 8 label is unverified; '
            'Native Hawaiian/Pacific Islander is not separately identifiable. '
            'Education years are top-coded at 20+.')
    note_row = ws.max_row + 2
    ws.merge_cells(start_row=note_row, start_column=1, end_row=note_row, end_column=2)
    cell = ws.cell(note_row, 1, note)
    cell.alignment = Alignment(wrap_text=True, vertical='top')
    cell.font = Font(italic=True, color='505050', size=10)
    ws.row_dimensions[note_row].height = 52

    audit_ws = wb.create_sheet('Data audit')
    audit_ws.append(['Check', 'Value'])
    for k, v in audit.items():
        audit_ws.append([str(k), int(v) if isinstance(v,(int,np.integer)) else str(v)])
    audit_ws.column_dimensions['A'].width = 54
    audit_ws.column_dimensions['B'].width = 24
    audit_ws.freeze_panes = 'A2'
    for cell in audit_ws[1]:
        cell.fill = PatternFill('solid', fgColor='17324D')
        cell.font = Font(bold=True, color='FFFFFF')
    audit_ws.row_dimensions[1].height = 27
    wb.save(out / 'Table1.xlsx')
    pd.DataFrame([{'check':k,'value':v} for k,v in audit.items()]).to_csv(out/'Table1_audit.csv',index=False)
    print('\n',table[['Characteristic',f'Full sample, N = {n}']].to_string(index=False))
    print('\nAUDIT:',audit)
    print('\nSaved:',out)
    if matched!=n: print('WARNING: Some baseline cluster participants did not match SOCDEM')
    if age_suspicious: print('WARNING: Ages outside 12-65; inspect source values')
    if audit['race_unknown_code_8_selected_N']: print('WARNING: Race code 8 has an unknown label; check full dictionary before publication')

if __name__ == '__main__':
    main()

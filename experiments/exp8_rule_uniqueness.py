"""E8: is the recovered rule uniquely determined? Threshold perturbation and
condition ablation, both over all 24,000 records."""
import json, numpy as np, pandas as pd
import cr_common as C
raw = pd.read_csv(f'{C.UP}/loan_data.csv')
y = (raw.Approval == 'Approved').astype(int).values
emp = (raw.Employment_Status == 'employed').values
cs = raw.Credit_Score.values.astype(float); dti = raw.DTI_Ratio.values.astype(float)
lti = (raw.Loan_Amount / raw.Income).values
def rule(cs_t=551.0, dti_t=50.0, lti_t=0.6, use=(1, 1, 1, 1)):
    c = np.ones(len(y), bool)
    if use[0]: c &= emp
    if use[1]: c &= cs >= cs_t
    if use[2]: c &= dti <= dti_t
    if use[3]: c &= lti < lti_t
    return c.astype(int)
agree = lambda p: float((p == y).mean())
out = {'base': agree(rule()), 'n': int(len(y)), 'perturb': [], 'ablate': []}
for name, kw, grid, centre in [
    ('Credit_Score \u2265 551', 'cs_t', [541, 546, 550, 551, 552, 556, 561], 551),
    ('DTI_Ratio \u2264 50', 'dti_t', [45, 48, 49.5, 50, 50.5, 52, 55], 50),
    ('Loan/Income < 0.60', 'lti_t', [.55, .58, .595, .6, .605, .62, .65], .6)]:
    pts = [{'value': v, 'agreement': round(agree(rule(**{kw: v})), 6),
            'errors': int(round((1 - agree(rule(**{kw: v}))) * len(y)))} for v in grid]
    out['perturb'].append({'condition': name, 'centre': centre, 'points': pts})
for i, name in enumerate(['employed', 'Credit_Score \u2265 551', 'DTI_Ratio \u2264 50', 'Loan/Income < 0.60']):
    use = [1, 1, 1, 1]; use[i] = 0
    a = agree(rule(use=tuple(use)))
    out['ablate'].append({'dropped': name, 'agreement': round(a, 6), 'errors': int(round((1 - a) * len(y)))})
json.dump(out, open('res_rule.json', 'w'), indent=1)
print('base', out['base'])
for r in out['perturb']: print(r['condition'], [(p['value'], p['errors']) for p in r['points']])
for r in out['ablate']: print('drop', r['dropped'], '->', r['errors'])

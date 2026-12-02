# Flat copy of src/credaudit/core.py, so that the experiment scripts run from this folder
# without installing the package (a forwarding module named credaudit would shadow it).
"""
credaudit -- a pre-submission audit tool for tabular classification pipelines.

Implements eight checks, each of which targets a documented failure mode in the
applied machine-learning literature. Every check is designed to run in time
linear or near-linear in the size of the input so that auditing is cheap enough
to be run by default.

Checks
------
D1 label determinism          pure-leaf tree fit + rule extraction O(d^2 n log n)
D2 partition overlap          64-bit row hashing                  O(n d) expected
D2b interpolation overlap     segment test against k nearest      O(n k^2 d)
D3 pipeline order (static)    estimator graph walk                O(|V|)
D4 trivial baselines          single-attribute rule enumeration   O(n d)
D5 kappa consistency          closed-form identity on a table     O(r)
D6 power attainability        closed form                         O(1)
D7 schema overlap             set intersection                    O(sum |A_i|)
"""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

__all__ = ['audit', 'Finding', 'label_determinism', 'partition_overlap',
           'interpolation_overlap', 'fold_interpolation',
           'pipeline_order', 'trivial_baselines', 'kappa_consistency',
           'power_attainable', 'schema_overlap', 'kappa_deviation']

SEVERITY = ('ok', 'warn', 'critical')


@dataclass
class Finding:
    check: str
    severity: str
    summary: str
    detail: dict = field(default_factory=dict)

    def __repr__(self):
        mark = {'ok': '  ok  ', 'warn': ' WARN ', 'critical': ' CRIT '}[self.severity]
        return f'[{mark}] {self.check}: {self.summary}'


# ------------------------------------------------------------------ D1
def _rule_from_tree(tree, names, target_class=1):
    """Extract the disjunction of conjunctions leading to target_class leaves."""
    t = tree.tree_
    out = []

    def walk(node, conds):
        if t.children_left[node] == -1:
            if int(np.argmax(t.value[node][0])) == target_class:
                out.append(list(conds))
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        walk(t.children_left[node], conds + [f'{f} <= {thr:.4g}'])
        walk(t.children_right[node], conds + [f'{f} > {thr:.4g}'])

    walk(0, [])
    return out


def _augment_ratios(X, names, max_pairs=60):
    """Axis-aligned trees cannot express a quotient of two attributes, so a rule
    containing a ratio is invisible to D1 on raw features. We therefore append
    pairwise ratios of the numeric attributes. Cost O(n d^2) with d capped."""
    Xv = np.asarray(X, dtype=float)
    num = [i for i in range(Xv.shape[1])
           if np.isfinite(Xv[:, i]).all() and len(np.unique(Xv[:, i])) > 2]
    cols, nn = [], []
    for a in num:
        for b in num:
            if a == b or len(cols) >= max_pairs:
                continue
            den = Xv[:, b]
            if np.all(np.abs(den) > 1e-12):
                cols.append(Xv[:, a] / den)
                nn.append(f'({names[a]}/{names[b]})')
    if not cols:
        return Xv, list(names)
    return np.column_stack([Xv] + cols), list(names) + nn


def label_determinism(X, y, max_depth=6, test_size=0.2, threshold=0.995, holdout_pure=0.95,
                      shallow_depth=4, random_state=0, augment_ratios=True):
    """D1. Detect targets that are a deterministic function of the features.

    Two routes to a critical finding, either sufficient:

    pure fit   some tree of depth <= max_depth fits the training partition with
               every leaf pure, and still reaches holdout_pure on held-out data;
    shallow    some tree of depth <= shallow_depth reaches `threshold` on
               held-out data (the original criterion).

    The first route exists because the second is too strict on small data. A
    held-out partition of 123 rows can pass 0.995 only with no error at all, so
    a single test point falling between a learned threshold and the true one is
    enough to miss a rule. Pure leaves on the training data are the direct
    signature of a deterministic label; the held-out bar then guards against a
    deep tree that merely memorised. The defaults were chosen on development
    seeds kept apart from the evaluation in the article.
    """
    names = list(X.columns) if hasattr(X, 'columns') else [f'x{i}' for i in range(X.shape[1])]
    Xv = X.values if hasattr(X, 'values') else np.asarray(X)
    if augment_ratios:
        Xv, names = _augment_ratios(Xv, names)
    a, b, ya, yb = train_test_split(Xv, y, test_size=test_size, stratify=y,
                                    random_state=random_state)
    best, hit = None, None
    for d in range(1, max_depth + 1):
        t = DecisionTreeClassifier(max_depth=d, random_state=random_state).fit(a, ya)
        acc, pure = t.score(b, yb), t.score(a, ya) == 1.0
        if best is None or acc > best[1]:
            best = (d, acc, t)
        if d <= shallow_depth and acc >= threshold:
            hit = (d, acc, t, 'shallow tree reaches the held-out threshold'); break
        if pure and acc >= holdout_pure:
            hit = (d, acc, t, 'pure leaves on training data'); break
        if pure:
            break                     # deeper trees cannot fit the training data better
    if hit:
        depth, acc, tree, why = hit
        rules = _rule_from_tree(tree, names)
        return Finding('D1 label determinism', 'critical',
                       f'depth-{depth} tree, {why}, held-out accuracy {acc:.4f} '
                       f'-- the label appears to be rule-generated',
                       dict(depth=depth, accuracy=float(acc), rules=rules, criterion=why))
    depth, acc, tree = best
    sev = 'warn' if acc >= 0.98 else 'ok'
    return Finding('D1 label determinism', sev,
                   f'depth-{depth} tree reaches {acc:.4f}; no determinism detected',
                   dict(depth=depth, accuracy=float(acc), rules=[], criterion=None))


# ------------------------------------------------------------------ D2
def _row_hashes(A):
    """Stable 64-bit hash per row. Expected O(n d)."""
    A = np.ascontiguousarray(np.asarray(A, dtype=np.float64))
    return np.array([int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(),
                                    'big') for r in A], dtype=np.uint64)


def partition_overlap(X_train, X_test, tol_warn=0.0, baseline=False, source=None):
    """D2. Count test rows that occur verbatim in the training partition.

    Data with discrete or low-cardinality attributes contain legitimate repeated rows,
    and a random split puts some on both sides, so a fixed threshold can false-alarm.

    source : the dataset the partitions were drawn from. When given, D2 counts injected
             copies instead of overlap: a row occurring k times in the source and more than
             k times across training and test was copied in. Natural duplicates cancel
             exactly, so a clean split of any data scores zero. Critical when injected
             copies reach the test partition in more than 1% of its rows.
    baseline : without the source, a weaker correction that subtracts the share of
             training rows repeating another training row (reported, not recommended).
    """
    Htr, h_te = _row_hashes(X_train), _row_hashes(X_test)
    h_tr = set(Htr.tolist())
    dup = int(sum(1 for h in h_te.tolist() if h in h_tr))
    frac = dup / max(1, len(h_te))
    _, cnt = np.unique(Htr, return_counts=True)
    within = float(cnt[cnt > 1].sum() / max(1, len(Htr)))
    detail = dict(duplicates=dup, n_test=int(len(h_te)), fraction=float(frac), within_train=within,
                  baseline=bool(baseline), source_aware=source is not None)
    if source is not None:
        from collections import Counter
        src = Counter(_row_hashes(source).tolist())
        both = Counter(Htr.tolist()) + Counter(h_te.tolist())
        extra = {h: c - src.get(h, 0) for h, c in both.items() if c > src.get(h, 0)}
        te_cnt = Counter(h_te.tolist())
        injected_test = int(sum(min(te_cnt[h], e) for h, e in extra.items() if h in te_cnt and h in h_tr))
        frac_inj = injected_test / max(1, len(h_te))
        detail.update(injected_copies=int(sum(extra.values())), injected_in_test=injected_test,
                      injected_fraction=float(frac_inj))
        sev = 'critical' if frac_inj > 0.01 else ('warn' if injected_test else 'ok')
        msg = (f'{injected_test}/{len(h_te)} test rows ({frac_inj:.1%}) are copies not present in the source data '
               f'({dup} overlap in all, {within:.1%} of training rows repeat naturally)')
        return Finding('D2 partition overlap', sev, msg, detail)
    excess = frac - within if baseline else frac
    sev = 'critical' if excess > 0.01 else ('warn' if frac > tol_warn else 'ok')
    msg = f'{dup}/{len(h_te)} test rows ({frac:.1%}) also occur in training'
    if baseline:
        msg += f'; {within:.1%} of training rows repeat another training row'
    return Finding('D2 partition overlap', sev, msg, detail)


# ------------------------------------------------------------------ D2b
def _interpolated_mask(Xtr, Xte, k=10, tol=1e-6):
    """Which rows of Xte lie on a segment between two of their k nearest Xtr rows.

    Random oversampling copies rows verbatim, which D2 finds by hashing. The
    synthetic oversamplers do not: SMOTE, ADASYN and SMOTE-Tomek place a new row
    at x_i + lambda (x_j - x_i) for two training rows x_i, x_j and lambda in
    [0, 1], so no validation row is ever a verbatim copy and hashing finds
    nothing at all. The geometry survives, though: a leaked synthetic row is
    still collinear with, and between, the pair that generated it.
    """
    Xtr = np.ascontiguousarray(np.asarray(Xtr, dtype=np.float64))
    Xte = np.ascontiguousarray(np.asarray(Xte, dtype=np.float64))
    if len(Xtr) < 2 or len(Xte) == 0:
        return np.zeros(len(Xte), dtype=bool)
    k = int(min(k, len(Xtr)))
    nn = NearestNeighbors(n_neighbors=k).fit(Xtr)
    idx = nn.kneighbors(Xte, return_distance=False)
    hit = np.zeros(len(Xte), dtype=bool)
    for r in range(len(Xte)):
        v, P = Xte[r], Xtr[idx[r]]
        # every unordered pair of the k neighbours, as the two segment endpoints
        i, j = np.triu_indices(len(P), k=1)
        A, B = P[i], P[j]
        AB = B - A
        L2 = np.einsum('ij,ij->i', AB, AB)
        ok = L2 > 0
        if not ok.any():
            continue
        t = np.einsum('ij,ij->i', v - A, AB, optimize=True) / np.where(ok, L2, 1.0)
        on = ok & (t >= 0.0) & (t <= 1.0)
        if not on.any():
            continue
        resid = v - (A[on] + t[on, None] * AB[on])
        # relative to the segment length, so the tolerance means the same thing
        # whatever the scale of the features
        if (np.sqrt(np.einsum('ij,ij->i', resid, resid)) <= tol * np.sqrt(L2[on])).any():
            hit[r] = True
    return hit


def _interpolated_mask_fast(Xtr, Xte, k=10, tol=1e-6, batch=512):
    """Vectorised form of _interpolated_mask with identical semantics.

    The reference implementation loops over validation rows in Python, which is
    fine for one audit but too slow for the replicate experiments, where D2b runs
    thousands of times. This version evaluates every (row, pair) combination of a
    batch at once. tests/test_d2b.py asserts the two agree row for row.
    """
    Xtr = np.ascontiguousarray(np.asarray(Xtr, dtype=np.float64))
    Xte = np.ascontiguousarray(np.asarray(Xte, dtype=np.float64))
    if len(Xtr) < 2 or len(Xte) == 0:
        return np.zeros(len(Xte), dtype=bool)
    k = int(min(k, len(Xtr)))
    nn = NearestNeighbors(n_neighbors=k).fit(Xtr)
    idx = nn.kneighbors(Xte, return_distance=False)
    pi, pj = np.triu_indices(k, k=1)
    hit = np.zeros(len(Xte), dtype=bool)
    for s in range(0, len(Xte), batch):
        V = Xte[s:s + batch]                       # (m, d)
        P = Xtr[idx[s:s + batch]]                  # (m, k, d)
        A, B = P[:, pi], P[:, pj]                  # (m, q, d)
        AB = B - A
        L2 = np.einsum('mqd,mqd->mq', AB, AB)
        ok = L2 > 0
        VA = V[:, None, :] - A
        t = np.einsum('mqd,mqd->mq', VA, AB) / np.where(ok, L2, 1.0)
        on = ok & (t >= 0.0) & (t <= 1.0)
        resid = VA - t[..., None] * AB
        r = np.sqrt(np.einsum('mqd,mqd->mq', resid, resid))
        hit[s:s + batch] = (on & (r <= tol * np.sqrt(L2))).any(axis=1)
    return hit


def continuous_columns(X, min_levels=3):
    """Boolean mask of columns with at least min_levels distinct values, i.e. not
    binary or one-hot indicators."""
    Xv = np.asarray(X, dtype=np.float64)
    return np.array([len(np.unique(Xv[:, j][np.isfinite(Xv[:, j])])) >= min_levels
                     for j in range(Xv.shape[1])])


def interpolation_overlap(X_train, y_train, X_test, y_test, k=10, tol=1e-6,
                          threshold=0.01, fast=True, columns=None, min_columns=3):
    """D2b. Validation rows that are an interpolation of two training rows.

    Neighbours are searched within the same class, because that is how the
    synthetic oversamplers generate: they interpolate between minority rows.

    columns : optional boolean mask. SMOTE-NC interpolates only the continuous
    columns and copies categorical ones from the neighbours, so with
    columns=continuous_columns(X) the segment test is applied to the continuous
    columns alone. Fewer than min_columns such columns make the test meaningless
    (any row lies on a segment in one dimension), and it then reports not applicable.
    """
    ytr, yte = np.asarray(y_train), np.asarray(y_test)
    Xtr = np.asarray(X_train, dtype=np.float64)
    Xte = np.asarray(X_test, dtype=np.float64)
    if columns is not None:
        columns = np.asarray(columns, dtype=bool)
        if columns.sum() < min_columns:
            return Finding('D2b interpolation overlap', 'ok',
                           f'not applicable: {int(columns.sum())} continuous columns, fewer than {min_columns}',
                           dict(interpolated=0, n_test=int(len(Xte)), fraction=0.0, exact_copies=0,
                                k=int(k), tol=float(tol), applicable=False))
        copied_full = np.isin(_row_hashes(Xte), _row_hashes(Xtr))
        Xtr, Xte = Xtr[:, columns], Xte[:, columns]
    # A verbatim copy trivially lies on a segment through itself, so counting it
    # here would just restate D2. D2b answers the complementary question: which
    # validation rows are interpolations that are NOT copies. The two checks are
    # therefore disjoint, and the pair covers both families of resampler.
    copied = np.isin(_row_hashes(Xte), _row_hashes(Xtr)) if columns is None else copied_full
    hit = np.zeros(len(Xte), dtype=bool)
    for c in np.unique(yte):
        m_te = (yte == c) & ~copied
        m_tr = (ytr == c)
        if m_te.sum() == 0 or m_tr.sum() < 2:
            continue
        mask = _interpolated_mask_fast if fast else _interpolated_mask
        hit[m_te] = mask(Xtr[m_tr], Xte[m_te], k=k, tol=tol)
    n = int(hit.sum())
    frac = n / max(1, len(Xte))
    sev = 'critical' if frac > threshold else ('warn' if n else 'ok')
    return Finding('D2b interpolation overlap', sev,
                   f'{n}/{len(Xte)} validation rows ({frac:.1%}) are an interpolation '
                   f'of two same-class training rows without being a copy of either',
                   dict(interpolated=n, n_test=int(len(Xte)), fraction=float(frac),
                        exact_copies=int(copied.sum()), k=int(k), tol=float(tol)))


def fold_interpolation(X, y, cv, k=10, tol=1e-6, threshold=0.01):
    """D2b applied across every fold of a splitter."""
    Xv = X.values if hasattr(X, 'columns') else np.asarray(X)
    yv = np.asarray(y)
    per = []
    for tr, te in cv.split(Xv, yv):
        f = interpolation_overlap(Xv[tr], yv[tr], Xv[te], yv[te], k=k, tol=tol)
        per.append(f.detail['fraction'])
    worst = max(per) if per else 0.0
    sev = 'critical' if worst > threshold else 'ok'
    return Finding('D2b fold interpolation', sev,
                   f'worst fold has {worst:.1%} of its validation rows interpolated '
                   f'from training (mean {np.mean(per) if per else 0:.1%})',
                   dict(worst=float(worst), mean=float(np.mean(per)) if per else 0.0,
                        per_fold=[float(x) for x in per]))


def fold_integrity(X, y, cv):
    """D2 applied across every fold of a splitter."""
    Xv = X.values if hasattr(X, 'values') else np.asarray(X)
    H = _row_hashes(Xv)
    worst, tot = 0.0, []
    for tr, te in cv.split(Xv, y):
        s = set(H[tr].tolist())
        dup = int(sum(1 for h in H[te].tolist() if h in s))
        f = dup / max(1, len(te))
        tot.append(f); worst = max(worst, f)
    sev = 'critical' if worst > 0.01 else 'ok'
    return Finding('D2 fold integrity', sev,
                   f'worst fold has {worst:.1%} of its validation rows duplicated '
                   f'from training (mean {np.mean(tot):.1%})',
                   dict(worst=float(worst), mean=float(np.mean(tot)),
                        per_fold=[float(x) for x in tot]))


# ------------------------------------------------------------------ D3
_SAMPLER_HINTS = ('sampler', 'smote', 'adasyn', 'nearmiss', 'tomek', 'resample',
                  'oversampl', 'undersampl')


def _is_sampler(obj):
    return hasattr(obj, 'fit_resample') or \
        any(h in type(obj).__name__.lower() for h in _SAMPLER_HINTS)


def pipeline_order(estimator):
    """D3. Static walk of the estimator graph for resamplers outside a pipeline."""
    findings, seen = [], set()

    def walk(obj, path, inside_pipe):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if _is_sampler(obj):
            findings.append((path, type(obj).__name__, inside_pipe))
        steps = getattr(obj, 'steps', None)
        if steps:
            for nm, sub in steps:
                walk(sub, f'{path}.{nm}', True)
        for attr in ('estimators', 'estimators_', 'base_estimator', 'final_estimator'):
            v = getattr(obj, attr, None)
            if isinstance(v, (list, tuple)):
                for it in v:
                    sub = it[1] if isinstance(it, tuple) and len(it) == 2 else it
                    if hasattr(sub, 'fit'):
                        walk(sub, f'{path}.{attr}', inside_pipe)
            elif v is not None and hasattr(v, 'fit'):
                walk(v, f'{path}.{attr}', inside_pipe)

    walk(estimator, type(estimator).__name__, isinstance(getattr(estimator, 'steps', None), list))
    loose = [f for f in findings if not f[2]]
    if not findings:
        return Finding('D3 pipeline order', 'ok', 'no resampler found in the estimator graph')
    if loose:
        return Finding('D3 pipeline order', 'critical',
                       f'{len(loose)} resampler(s) not enclosed in a Pipeline: '
                       + ', '.join(f[1] for f in loose),
                       dict(loose=[f[0] for f in loose]))
    return Finding('D3 pipeline order', 'ok',
                   f'{len(findings)} resampler(s) found, all enclosed in a Pipeline',
                   dict(found=[f[0] for f in findings]))


# ------------------------------------------------------------------ D3s
# D3 inspects a fitted estimator object, which catches a resampler left outside a
# Pipeline but cannot see the commonest form of the error, where the data are
# resampled in a script before any estimator exists. D3s reads the source instead.
# It is an intraprocedural data-flow analysis over the statements in program
# order: values produced by resampling, or by a transformer fitted on whatever it
# was given, are tagged, tags propagate through assignments, and a finding is
# raised when a tagged value reaches a call that partitions data for evaluation.
_RESAMPLE_METHODS = {'fit_resample', 'fit_sample'}
_SPLIT_FUNCS = {'train_test_split', 'cross_val_score', 'cross_validate',
                'cross_val_predict', 'learning_curve', 'validation_curve',
                'permutation_test_score'}


def _notebook_source(text):
    import json as _json
    nb = _json.loads(text)
    cells = []
    for c in nb.get('cells', []):
        if c.get('cell_type') != 'code':
            continue
        src = c.get('source', '')
        src = ''.join(src) if isinstance(src, list) else src
        # IPython magics and shell escapes are not Python
        lines = [('pass' if l.lstrip().startswith(('%', '!', '?')) else l)
                 for l in src.splitlines()]
        cells.append('\n'.join(lines))
    return cells


def _statements(body):
    """Statements in source order, descending into compound statements."""
    import ast
    for st in body:
        yield st
        for field_name in ('body', 'orelse', 'finalbody', 'handlers'):
            sub = getattr(st, field_name, None)
            if isinstance(sub, list):
                for s in sub:
                    if isinstance(s, ast.ExceptHandler):
                        yield from _statements(s.body)
                    elif isinstance(s, ast.stmt):
                        yield from _statements([s])


def pipeline_order_source(source, filename='<source>'):
    """D3s. Static check of a script or notebook for data resampled, or passed
    through a transformer fitted on it, before it is partitioned for evaluation.

    source : Python source text, or the JSON text of a Jupyter notebook.
    Returns a Finding; detail['events'] lists (line, kind, sink, variable).
    """
    import ast
    text = source
    if text.lstrip().startswith('{') and '"cells"' in text[:4000]:
        cells = _notebook_source(text)
    else:
        cells = [text]
    trees, skipped = [], 0
    joined = '\n'.join(cells)
    try:
        trees = [ast.parse(joined)]
    except SyntaxError:
        for c in cells:               # salvage what parses, cell by cell
            try:
                trees.append(ast.parse(c))
            except SyntaxError:
                skipped += 1

    tags = {}            # variable -> set of {'resampled','preproc','sup','train','test'}
    fitted = {}          # transformer variable -> tags of the data it was fitted on
    searchers = set()    # variables holding a *SearchCV / *CV estimator
    ctor = {}            # variable -> name of the class it was constructed from
    events = []
    # Fitting these on all the data leaks nothing a model could use: the set of
    # category levels, or the mapping of label names to integers.
    HARMLESS = {'LabelEncoder', 'OneHotEncoder', 'OrdinalEncoder', 'LabelBinarizer',
                'MultiLabelBinarizer', 'DictVectorizer', 'FunctionTransformer'}
    # Unsupervised: they ignore y even when it is passed, so passing it does not
    # make the transform label-dependent.
    UNSUPERVISED = {'StandardScaler', 'MinMaxScaler', 'RobustScaler', 'MaxAbsScaler',
                    'Normalizer', 'PCA', 'TruncatedSVD', 'SimpleImputer', 'KNNImputer',
                    'IterativeImputer', 'PolynomialFeatures', 'QuantileTransformer',
                    'PowerTransformer', 'KBinsDiscretizer', 'TfidfVectorizer',
                    'CountVectorizer', 'HashingVectorizer'}

    def transformer_class(base):
        """Class name of the object a method is called on, where knowable."""
        if isinstance(base, ast.Call):
            f = base.func
            return f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
        if isinstance(base, ast.Name):
            return ctor.get(base.id)
        return None

    def header_nodes(st):
        """The parts of a statement evaluated where it stands. For a compound
        statement that is its header only; its body is visited statement by
        statement, after the assignments that precede each one."""
        if isinstance(st, ast.If) or isinstance(st, ast.While):
            return [st.test]
        if isinstance(st, (ast.For, ast.AsyncFor)):
            return [st.iter]
        if isinstance(st, (ast.With, ast.AsyncWith)):
            return [i.context_expr for i in st.items]
        if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Try)):
            return []
        return [st]

    def names_in(node):
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    def tags_of(node):
        out = set()
        for nm in names_in(node):
            out |= tags.get(nm, set())
        return out

    def call_name(call):
        f = call.func
        if isinstance(f, ast.Attribute):
            return f.attr, f.value
        if isinstance(f, ast.Name):
            return f.id, None
        return None, None

    def data_args(call):
        return list(call.args) + [k.value for k in call.keywords
                                  if k.arg not in ('random_state', 'n_jobs', 'cv', 'scoring')]

    def kw(call, name):
        for k in call.keywords:
            if k.arg == name:
                return k.value
        return None

    def is_true(node):
        return isinstance(node, ast.Constant) and node.value is True

    def check_sink(call, line):
        nm, base = call_name(call)
        is_split = nm in _SPLIT_FUNCS
        is_cv_split = nm == 'split' and base is not None and call.args
        is_search_fit = nm == 'fit' and (
            (isinstance(base, ast.Name) and base.id in searchers) or
            (isinstance(base, ast.Call) and (transformer_class(base) or '').endswith('SearchCV')))
        if not (is_split or is_cv_split or is_search_fit):
            return
        args = data_args(call)
        if nm in ('cross_val_score', 'cross_validate', 'cross_val_predict', 'learning_curve',
                  'validation_curve', 'permutation_test_score') and args:
            args = args[1:]                      # first argument is the estimator
        t = set()
        for a in args:
            t |= tags_of(a)
        sink = nm if not is_search_fit else 'fit of a cross-validated search'
        for kind in ('resampled', 'sup', 'preproc'):
            if kind in t:
                var = next((n for a in args for n in names_in(a)
                            if kind in tags.get(n, set())), '?')
                events.append((line, kind, sink, var))

    func_tags = {}       # user-defined function -> tags of what it returns

    def value_tags(value, line, record=True):
        """Tags carried by an expression, including those its own call adds."""
        t = tags_of(value)
        for node in ast.walk(value):
            if not isinstance(node, ast.Call):
                continue
            nm, base = call_name(node)
            if base is None and nm in func_tags:
                t |= func_tags[nm]
                continue
            args = data_args(node)
            argtags = set().union(*[tags_of(a) for a in args]) if args else set()
            if nm in _RESAMPLE_METHODS or \
               (nm == 'resample' and is_true(kw(node, 'replace'))) or \
               (nm == 'resample' and kw(node, 'replace') is None and kw(node, 'n_samples') is not None) or \
               (nm == 'sample' and is_true(kw(node, 'replace'))):
                # Rebalancing an evaluation partition is an error; bootstrapping it
                # (sklearn.utils.resample at the original size) is how confidence
                # intervals on a test metric are made, so only the rebalancing
                # APIs count here.
                if 'test' in argtags and record and nm in _RESAMPLE_METHODS:
                    var = next((n for a in args for n in names_in(a)
                                if 'test' in tags.get(n, set())), '?')
                    events.append((line, 'resampled_test', nm, var))
                t.add('resampled')
            elif nm == 'fit_transform':
                cls = transformer_class(base)
                if cls in HARMLESS:
                    continue
                supervised = (len(node.args) >= 2 or kw(node, 'y') is not None) \
                    and cls not in UNSUPERVISED
                t.add('sup' if supervised else 'preproc')
            elif nm == 'transform' and isinstance(base, ast.Name) and base.id in fitted \
                    and ctor.get(base.id) not in HARMLESS:
                # fitted on a training partition: a correct transform, no tag
                if 'train' not in fitted[base.id]:
                    t.add('preproc')
            if nm and (nm.endswith('SearchCV') or (nm.endswith('CV') and nm[:1].isupper())):
                t.add('_searcher')
        return t

    def bind(target, t, replace):
        if isinstance(target, (ast.Tuple, ast.List)):
            for e in target.elts:
                bind(e, t, replace)
            return
        if isinstance(target, ast.Starred):
            return bind(target.value, t, replace)
        base = target
        while isinstance(base, (ast.Attribute, ast.Subscript)):
            base = base.value
            replace = False                  # writing a field adds to the container
        if isinstance(base, ast.Name):
            if '_searcher' in t:
                searchers.add(base.id)
            t = {x for x in t if not x.startswith('_')}
            tags[base.id] = set(t) if replace else tags.get(base.id, set()) | t

    def summarise_function(fn):
        """What a helper returns: the tags its return values carry, following
        assignments inside the body. One level deep, which covers the usual
        notebook helper such as def balance(X, y): return SMOTE().fit_resample(X, y)."""
        local, out, returns = {}, set(), False
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                k = {x for x in value_tags(node.value, 0, record=False) if not x.startswith('_')}
                for nm in names_in(node.value):
                    k |= local.get(nm, set())
                if k:
                    for tg in node.targets:
                        for nm in names_in(tg):
                            local[nm] = local.get(nm, set()) | k
            elif isinstance(node, ast.Return) and node.value is not None:
                k = {x for x in value_tags(node.value, 0, record=False) if not x.startswith('_')}
                for nm in names_in(node.value):
                    k |= local.get(nm, set())
                k &= {'resampled', 'sup', 'preproc'}
                if k:
                    out |= k
                    returns = True
        return out if returns else set()

    for tree in trees:
        for fn in ast.walk(tree):
            if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                s = summarise_function(fn)
                if s:
                    func_tags[fn.name] = s

    for tree in trees:
        for st in _statements(tree.body):
            line = getattr(st, 'lineno', 0)
            calls = [n for h in header_nodes(st) for n in ast.walk(h) if isinstance(n, ast.Call)]
            for c in calls:                       # sinks see the state before this statement
                check_sink(c, line)
            # remember what class each variable was constructed from
            if isinstance(st, ast.Assign) and isinstance(st.value, ast.Call):
                f = st.value.func
                cname = f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)
                for tg in st.targets:
                    if isinstance(tg, ast.Name) and cname and cname[:1].isupper():
                        ctor[tg.id] = cname
            # transformer.fit(X): remember what it saw
            for c in calls:
                nm, base = call_name(c)
                if nm == 'fit' and isinstance(base, ast.Name) and base.id not in searchers:
                    fitted[base.id] = set().union(*[tags_of(a) for a in c.args]) if c.args else set()
            if isinstance(st, ast.Assign):
                v = st.value
                # train_test_split marks its outputs train / test, alternately
                if isinstance(v, ast.Call) and call_name(v)[0] == 'train_test_split' \
                        and len(st.targets) == 1 and isinstance(st.targets[0], (ast.Tuple, ast.List)):
                    inherited = tags_of(v)
                    for i, e in enumerate(st.targets[0].elts):
                        bind(e, inherited | {'train' if i % 2 == 0 else 'test'}, True)
                    continue
                t = value_tags(v, line)
                for tg in st.targets:
                    bind(tg, t, True)
            elif isinstance(st, ast.AugAssign):
                bind(st.target, value_tags(st.value, line), False)
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                bind(st.target, value_tags(st.value, line), True)
            elif isinstance(st, (ast.For, ast.AsyncFor)):
                bind(st.target, tags_of(st.iter), True)
            elif isinstance(st, ast.Expr):
                value_tags(st.value, line)        # records resampling of a test partition

    crit = [e for e in events if e[1] in ('resampled', 'sup', 'resampled_test')]
    warn = [e for e in events if e[1] == 'preproc']
    describe = {'resampled': 'resampled data reach', 'sup': 'label-fitted transform output reaches',
                'preproc': 'transform fitted on all data reaches', 'resampled_test': 'test partition resampled by'}
    if crit:
        e = crit[0]
        sev, msg = 'critical', f'line {e[0]}: {describe[e[1]]} {e[2]} (via {e[3]})'
    elif warn:
        e = warn[0]
        sev, msg = 'warn', f'line {e[0]}: {describe[e[1]]} {e[2]} (via {e[3]})'
    else:
        sev, msg = 'ok', 'no resampled or pre-fitted data reach a partitioning call'
    if skipped:
        msg += f'; {skipped} cell(s) did not parse and were skipped'
    return Finding('D3s static pipeline order', sev, msg,
                   dict(events=[list(e) for e in events], skipped_cells=skipped,
                        filename=filename))


# ------------------------------------------------------------------ D4
def trivial_baselines(X, y, max_levels=40):
    """D4. Majority rate and best single-attribute rule."""
    y = np.asarray(y)
    maj = float(max(np.mean(y == 0), np.mean(y == 1)))
    cols = X.columns if hasattr(X, 'columns') else range(X.shape[1])
    best, bestd = maj, 'majority class'
    for c in cols:
        v = X[c] if hasattr(X, 'columns') else X[:, c]
        v = pd.Series(np.asarray(v))
        u = v.dropna().unique()
        if len(u) <= max_levels:                       # categorical / low-cardinality
            for lev in u:
                p = (v == lev).astype(int).values
                for pred in (p, 1 - p):
                    a = float(np.mean(pred == y))
                    if a > best:
                        best, bestd = a, (f'{c} == {lev:g}' if isinstance(lev, (int, float, np.number)) else f'{c} == {lev!r}') + (' -> positive' if pred is p else ' -> negative')
        if np.issubdtype(v.dtype, np.number):          # numeric threshold
            qs = np.nanquantile(v.values.astype(float), np.linspace(.05, .95, 19))
            for t in np.unique(qs):
                p = (v.values.astype(float) <= t).astype(int)
                for pred in (p, 1 - p):
                    a = float(np.mean(pred == y))
                    if a > best:
                        best, bestd = a, f'{c} <= {t:.4g}' + (' -> positive' if pred is p else ' -> negative')
    return Finding('D4 trivial baselines', 'ok',
                   f'majority {maj:.4f}; best single-attribute rule {best:.4f} ({bestd})',
                   dict(majority=maj, best_rule_acc=best, rule=bestd))


# ------------------------------------------------------------------ D5
def kappa_deviation(accuracy, pi, q):
    """Closed form for kappa - (2*accuracy - 1). See Proposition 2."""
    pe = 0.5 + (2 * pi - 1) * (q - 0.5)
    return (1 - accuracy) * (1 - 2 * pe) / (1 - pe)


def kappa_consistency(rows, tol=0.025, pi=None, min_informative=3, margin=1.5):
    """D5. Forensic test on a published (accuracy, kappa) table.

    rows : iterable of (label, accuracy, kappa)
    pi   : the positive rate the publication reports for its evaluation data.
           Optional, but without it the test cannot tell a balanced partition
           from a very accurate classifier (see below).

    On a balanced validation partition kappa == 2*accuracy - 1 exactly. Off
    balance the gap is delta = (1 - a)(1 - 2 p_e)/(1 - p_e) (kappa_deviation),
    which vanishes as a -> 1 whatever the partition. A row whose expected gap
    under the reported composition is inside the tolerance would satisfy the
    identity whether or not the partition was balanced, so it carries no
    evidence. Given pi, such rows are set aside, and the test is decided on the
    informative rows only, or declared inconclusive if fewer than
    min_informative remain. The reference predicted rate is q = pi, which is
    what a calibrated classifier produces. A row counts as informative when
    that expected gap exceeds margin * tol; the default margin of 1.5 was set
    on simulated tables (s2_d5sim.py) as the smallest that produced no false
    alarm in any regime tested, because a D5 finding is an accusation and
    should be made only on decisive evidence.
    """
    rows = list(rows)
    dev = [abs((2 * a - 1) - k) for _, a, k in rows]
    if pi is not None:
        expect = [abs(kappa_deviation(a, pi, pi)) for _, a, _ in rows]
        use = [i for i in range(len(rows)) if expect[i] > margin * tol]
    else:
        expect, use = None, list(range(len(rows)))
    fit = sum(1 for i in use if dev[i] <= tol)
    n_use = len(use)
    frac = fit / max(1, n_use)
    if pi is not None and n_use < min_informative:
        sev = 'ok'
        msg = (f'inconclusive: only {n_use} of {len(rows)} rows are accurate enough to '
               f'separate a balanced partition from the reported rate {pi:.2f}')
    else:
        sev = 'critical' if frac >= 0.8 else ('warn' if frac >= 0.5 else 'ok')
        scope = f' of {n_use} informative' if pi is not None else ''
        msg = (f'{fit}{scope}/{len(rows)} rows satisfy kappa = 2a-1 -- the validation '
               f'partition was balanced' if sev == 'critical'
               else f'{fit}{scope}/{len(rows)} rows satisfy kappa = 2a-1')
        if pi is not None:
            msg = msg.replace(f'{fit}{scope}/{len(rows)}', f'{fit}/{n_use} informative')
    return Finding('D5 kappa consistency', sev, msg,
                   dict(fit=fit, n=len(rows), informative=n_use, fraction=float(frac),
                        inconclusive=bool(pi is not None and n_use < min_informative),
                        max_dev=float(max(dev)) if dev else 0.0,
                        expected_dev=expect,
                        outliers=[(rows[i][0], rows[i][1], rows[i][2], round(dev[i], 3))
                                  for i in range(len(rows)) if dev[i] > tol]))


def scored_rate_check(rows, pi, round_to=0.005, min_decisive=3):
    """D5 with sensitivity and specificity (D5s). Identifies the evaluated partition.

    rows : iterable of (label, accuracy, sensitivity, specificity), as printed.
    pi   : the positive rate the publication reports for its evaluation data.

    Accuracy is the class-weighted mean of sensitivity and specificity,
    a = pi_s * sens + (1 - pi_s) * spec, so the positive rate of the partition actually
    scored is pi_s = (a - spec) / (sens - spec). Unlike the kappa identity, this does not
    depend on how often the classifier predicts the positive class, so a classifier
    trained on rebalanced data, which predicts about half positives on a correct
    partition, is not mistaken for a balanced evaluation partition. Each printed value
    is known only to within +-round_to; a row is decisive when the resulting interval
    for pi_s contains exactly one of 0.5 and pi.
    """
    import itertools
    rows = list(rows)
    bal = rep = 0
    spans = []
    for lab, a, se, sp in rows:
        vals = []
        for da, ds, dp in itertools.product((-round_to, round_to), repeat=3):
            den = (se + ds) - (sp + dp)
            if abs(den) < 1e-9:
                vals = None
                break
            vals.append(((a + da) - (sp + dp)) / den)
        if not vals or min(se, sp) < 0:
            spans.append((lab, None, None)); continue
        lo, hi = max(0.0, min(vals)), min(1.0, max(vals))
        spans.append((lab, round(lo, 3), round(hi, 3)))
        has_b, has_p = lo <= 0.5 <= hi, lo <= pi <= hi
        if has_b and not has_p:
            bal += 1
        elif has_p and not has_b:
            rep += 1
    dec = bal + rep
    if dec < min_decisive:
        sev, msg = 'ok', f'inconclusive: {dec} of {len(rows)} rows identify the scored positive rate'
    else:
        frac = bal / dec
        sev = 'critical' if frac >= 0.8 else ('warn' if frac >= 0.5 else 'ok')
        msg = (f'{bal}/{dec} decisive rows imply a balanced scored partition, not the reported {pi:.2f}'
               if sev != 'ok' else f'{rep}/{dec} decisive rows match the reported positive rate {pi:.2f}')
    return Finding('D5s scored positive rate', sev, msg,
                   dict(balanced=bal, reported=rep, decisive=dec, n=len(rows), intervals=spans,
                        inconclusive=dec < min_decisive))


# ------------------------------------------------------------------ D6
def power_attainable(n_folds, n_contrasts, alpha=0.05):
    """D6. Is any Holm-corrected Wilcoxon result attainable with this design?"""
    p_min = 2.0 / (2 ** n_folds)               # two-sided signed-rank minimum
    holm_min = min(1.0, n_contrasts * p_min)
    ok = holm_min < alpha
    return Finding('D6 power attainability', 'ok' if ok else 'critical',
                   f'smallest attainable Holm-adjusted p is {holm_min:.3g} '
                   f'with {n_folds} folds and {n_contrasts} contrasts'
                   + ('' if ok else ' -- no contrast can ever reach significance'),
                   dict(p_min=float(p_min), holm_min=float(holm_min),
                        attainable=bool(ok),
                        folds_required=int(np.ceil(np.log2(2 * n_contrasts / alpha)))))


# ------------------------------------------------------------------ D7
def _norm_name(name):
    """credit_history, CreditHistory, 'Credit History' and credit-history all -> credithistory."""
    import re as _re
    n = _re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', str(name))
    return _re.sub(r'[^a-z0-9]', '', n.lower())


def schema_overlap(schemas, normalise=True):
    """D7 (utility). Pairwise attribute-name intersection across datasets.

    With normalise=True names are compared after lower-casing and removing case
    boundaries, spaces and punctuation, so CreditHistory and credit_history match. The
    check reports shared names only; whether two shared names mean the same thing, and
    are coded the same way, needs the data dictionary and is reported for the reader.
    """
    keys, pairs = list(schemas), {}
    norm = (lambda c: _norm_name(c)) if normalise else (lambda c: c)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            A = {norm(c): c for c in schemas[keys[i]]}
            B = {norm(c): c for c in schemas[keys[j]]}
            pairs[f'{keys[i]} | {keys[j]}'] = sorted((A[k], B[k]) for k in set(A) & set(B))
    empty = [k for k, v in pairs.items() if not v]
    sev = 'critical' if empty else 'ok'
    return Finding('D7 schema overlap', sev,
                   (f'{len(empty)} of {len(pairs)} dataset pairs share no attributes -- '
                    f'cross-dataset transfer is undefined') if empty
                   else 'all dataset pairs share at least one attribute',
                   dict(pairs={k: v for k, v in pairs.items()}, normalised=normalise))


# ------------------------------------------------------------------ driver
def audit(X=None, y=None, estimator=None, cv=None, table=None, schemas=None,
          n_folds=None, n_contrasts=None, verbose=True):
    """Run every applicable check and return the findings."""
    out = []
    if X is not None and y is not None:
        out.append(label_determinism(X, y))
        out.append(trivial_baselines(X, y))
        if cv is not None:
            out.append(fold_integrity(X, y, cv))
            out.append(fold_interpolation(X, y, cv))
    if estimator is not None:
        out.append(pipeline_order(estimator))
    if table is not None:
        out.append(kappa_consistency(table))
    if n_folds and n_contrasts:
        out.append(power_attainable(n_folds, n_contrasts))
    if schemas is not None:
        out.append(schema_overlap(schemas))
    if verbose:
        for f in out:
            print(f)
    return out

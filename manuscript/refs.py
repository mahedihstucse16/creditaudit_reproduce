"""Reference database for the MLWA manuscript and its supplement.

Machine Learning with Applications asks for APA 7th-edition references: author-year
citations in the text, a list ordered alphabetically and then chronologically, DOIs
where they exist, [dataset] before data references, and software cited with its
version and identifier. Each record here is structured so the list can be rendered
in that style, and so every field can be checked against the published record.

status:
  'verified'  checked against the publisher's or indexer's record in this project
  'known'     standard reference whose details are stable and widely reproduced
  'check'     a field is uncertain; listed in the verification sheet for the authors
A DOI is given only where it was confirmed or is certain; an unconfirmed DOI is
left out rather than guessed, because a wrong DOI is worse than none.
"""

# authors are (family, initials) pairs; 'org' is used for corporate authors
R = {}


def ref(key, **kw):
    assert key not in R, key
    R[key] = dict(key=key, **kw)


A = lambda *names: [tuple(n.split(', ')) for n in names]

# ------------------------------------------------------------- leakage, evaluation
ref('kapoor', type='article', authors=A('Kapoor, S.', 'Narayanan, A.'), year=2023,
    title='Leakage and the reproducibility crisis in machine-learning-based science',
    journal='Patterns', volume='4', issue='9', article='100804',
    doi='10.1016/j.patter.2023.100804', status='known')
ref('reforms', type='article', authors=A(
    'Kapoor, S.', 'Cantrell, E. M.', 'Peng, K.', 'Pham, T. H.', 'Bail, C. A.', 'Gundersen, O. E.',
    'Hofman, J. M.', 'Hullman, J.', 'Lones, M. A.', 'Malik, M. M.', 'Nanayakkara, P.',
    'Poldrack, R. A.', 'Raji, I. D.', 'Roberts, M.', 'Salganik, M. J.', 'Serra-Garcia, M.',
    'Stewart, B. M.', 'Vandewiele, G.', 'Narayanan, A.'), year=2024,
    title='REFORMS: Consensus-based recommendations for machine-learning-based science',
    journal='Science Advances', volume='10', issue='18', article='eadk3452',
    doi='10.1126/sciadv.adk3452', status='verified')
ref('kaufman', type='article', authors=A('Kaufman, S.', 'Rosset, S.', 'Perlich, C.', 'Stitelman, O.'),
    year=2012, title='Leakage in data mining: Formulation, detection, and avoidance',
    journal='ACM Transactions on Knowledge Discovery from Data', volume='6', issue='4',
    article='15', doi='10.1145/2382577.2382579', status='verified')
ref('yang', type='inproceedings', authors=A('Yang, C.', 'Brower-Sinning, R. A.', 'Lewis, G.', 'K\u00e4stner, C.'),
    year=2022, title='Data leakage in notebooks: Static detection and better processes',
    booktitle='Proceedings of the 37th IEEE/ACM International Conference on Automated Software Engineering',
    article='44', publisher='ACM', doi='10.1145/3551349.3556918', status='known',
    note='article 44 of ASE 2022; DOI per referee report')
ref('subotic', type='inproceedings', authors=A('Suboti\u0107, P.', 'Milikić, L.', 'Stoji\u0107, M.'), year=2022,
    title='A static analysis framework for data science notebooks',
    booktitle='Proceedings of the 44th International Conference on Software Engineering: Software Engineering in Practice',
    pages='13\u201322', publisher='ACM', doi='10.1145/3510457.3513032', status='known',
    note='pages and DOI per referee report')
ref('truong', type='preprint', authors=A('Truong, O.', 'Zhang, T.', 'Marchareddy, A.', 'Lee, R.', 'Busold, J.',
    'Socas, M.', 'AlOmar, E. A.'), year=2025,
    title='LeakageDetector 2.0: Analyzing data leakage in Jupyter-driven machine learning pipelines',
    server='arXiv', doi='10.48550/arXiv.2509.15971', status='verified')
ref('blagus', type='article', authors=A('Blagus, R.', 'Lusa, L.'), year=2015,
    title='Joint use of over- and under-sampling techniques and cross-validation for the development and assessment of prediction models',
    journal='BMC Bioinformatics', volume='16', article='363', doi='10.1186/s12859-015-0784-9', status='known')
ref('chorev', type='article', authors=A(
    'Chorev, S.', 'Tannor, P.', 'Ben Israel, D.', 'Bressler, N.', 'Gabbay, I.', 'Hutnik, N.',
    'Liberman, J.', 'Perlmutter, M.', 'Romanyshyn, Y.', 'Rokach, L.'), year=2022,
    title='Deepchecks: A library for testing and validating machine learning models and data',
    journal='Journal of Machine Learning Research', volume='23', issue='285', pages='1\u20136',
    url='https://jmlr.org/papers/v23/22-0281.html', status='verified')
ref('fazekas', type='article', authors=A('Fazekas, A.', 'Kov\u00e1cs, G.'), year=2024,
    title='Testing the consistency of performance scores reported for binary classification problems',
    journal='Applied Soft Computing', volume='164', article='111993',
    doi='10.1016/j.asoc.2024.111993', status='verified')
ref('mlscorecheck', type='preprint', authors=A('Kov\u00e1cs, G.', 'Fazekas, A.'), year=2023,
    title='mlscorecheck: Testing the consistency of reported performance scores and experiments in machine learning',
    server='arXiv', doi='10.48550/arXiv.2311.07541', status='known')
ref('vandewiele', type='article', authors=A(
    'Vandewiele, G.', 'Dehaene, I.', 'Kov\u00e1cs, G.', 'Sterckx, L.', 'Janssens, O.', 'Ongenae, F.',
    'De Backere, F.', 'De Turck, F.', 'Roelens, K.', 'Decruyenaere, J.', 'Van Hoecke, S.',
    'Demeester, T.'), year=2021,
    title='Overly optimistic prediction results on imbalanced data: A case study of flaws and benefits when applying over-sampling',
    journal='Artificial Intelligence in Medicine', volume='111', article='101987',
    doi='10.1016/j.artmed.2020.101987', status='verified')
ref('santos', type='article', authors=A('Santos, M. S.', 'Soares, J. P.', 'Abreu, P. H.', 'Ara\u00fajo, H.', 'Santos, J.'),
    year=2018, title='Cross-validation for imbalanced datasets: Avoiding overoptimistic and overfitting approaches',
    journal='IEEE Computational Intelligence Magazine', volume='13', issue='4', pages='59\u201376',
    doi='10.1109/MCI.2018.2866730', status='known')
ref('rosenblatt', type='article', authors=A('Rosenblatt, M.', 'Tejavibulya, L.', 'Jiang, R.', 'Noble, S.', 'Scheinost, D.'),
    year=2024, title='Data leakage inflates prediction performance in connectome-based machine learning models',
    journal='Nature Communications', volume='15', article='1829',
    doi='10.1038/s41467-024-46150-w', status='check', note='article number 1829 to confirm')
ref('whalen', type='article', authors=A('Whalen, S.', 'Schreiber, J.', 'Noble, W. S.', 'Pollard, K. S.'),
    year=2022, title='Navigating the pitfalls of applying machine learning in genomics',
    journal='Nature Reviews Genetics', volume='23', issue='3', pages='169\u2013181',
    doi='10.1038/s41576-021-00434-9', status='known')
ref('lones', type='article', authors=A('Lones, M. A.'), year=2024,
    title='Avoiding common machine learning pitfalls', journal='Patterns', volume='5', issue='10',
    article='101046', doi='10.1016/j.patter.2024.101046', status='verified')
ref('cawley', type='article', authors=A('Cawley, G. C.', 'Talbot, N. L. C.'), year=2010,
    title='On over-fitting in model selection and subsequent selection bias in performance evaluation',
    journal='Journal of Machine Learning Research', volume='11', pages='2079\u20132107', status='known')
ref('varma', type='article', authors=A('Varma, S.', 'Simon, R.'), year=2006,
    title='Bias in error estimation when using cross-validation for model selection',
    journal='BMC Bioinformatics', volume='7', article='91', doi='10.1186/1471-2105-7-91', status='known')
ref('varoquaux', type='article', authors=A('Varoquaux, G.'), year=2018,
    title='Cross-validation failure: Small sample sizes lead to large error bars',
    journal='NeuroImage', volume='180', pages='68\u201377', doi='10.1016/j.neuroimage.2017.06.061', status='known')
ref('bouthillier', type='article', authors=A(
    'Bouthillier, X.', 'Delaunay, P.', 'Bronzi, M.', 'Trofimov, A.', 'Nichyporuk, B.', 'Szeto, J.',
    'Mohammadi Sepahvand, N.', 'Raff, E.', 'Madan, K.', 'Voleti, V.', 'Kahou, S. E.', 'Michalski, V.',
    'Arbel, T.', 'Pal, C.', 'Varoquaux, G.', 'Vincent, P.'), year=2021,
    title='Accounting for variance in machine learning benchmarks',
    journal='Proceedings of Machine Learning and Systems', volume='3', pages='747\u2013769', status='known')
ref('pineau', type='article', authors=A(
    'Pineau, J.', 'Vincent-Lamarre, P.', 'Sinha, K.', 'Larivi\u00e8re, V.', 'Beygelzimer, A.',
    "d'Alch\u00e9-Buc, F.", 'Fox, E.', 'Larochelle, H.'), year=2021,
    title='Improving reproducibility in machine learning research (a report from the NeurIPS 2019 reproducibility program)',
    journal='Journal of Machine Learning Research', volume='22', issue='164', pages='1\u201320', status='known')
ref('gundersen', type='inproceedings', authors=A('Gundersen, O. E.', 'Kjensmo, S.'), year=2018,
    title='State of the art: Reproducibility in artificial intelligence',
    booktitle='Proceedings of the AAAI Conference on Artificial Intelligence', volume='32',
    pages='1644\u20131651', doi='10.1609/aaai.v32i1.11503', status='known')
ref('breck', type='article', authors=A('Breck, E.', 'Polyzotis, N.', 'Roy, S.', 'Whang, S. E.', 'Zinkevich, M.'),
    year=2019, title='Data validation for machine learning',
    journal='Proceedings of Machine Learning and Systems', volume='1', pages='334\u2013347',
    status='check', note='volume and pages to confirm')
ref('schelter', type='article', authors=A('Schelter, S.', 'Lange, D.', 'Schmidt, P.', 'Celikel, M.', 'Biessmann, F.', 'Grafberger, A.'),
    year=2018, title='Automating large-scale data quality verification',
    journal='Proceedings of the VLDB Endowment', volume='11', issue='12', pages='1781\u20131794',
    doi='10.14778/3229863.3229867', status='known')
ref('gama', type='article', authors=A('Gama, J.', '\u017dliobait\u0117, I.', 'Bifet, A.', 'Pechenizkiy, M.', 'Bouchachia, A.'),
    year=2014, title='A survey on concept drift adaptation', journal='ACM Computing Surveys',
    volume='46', issue='4', article='44', doi='10.1145/2523813', status='known')
ref('roberts', type='article', authors=A(
    'Roberts, D. R.', 'Bahn, V.', 'Ciuti, S.', 'Boyce, M. S.', 'Elith, J.', 'Guillera-Arroita, G.',
    'Hauenstein, S.', 'Lahoz-Monfort, J. J.', 'Schr\u00f6der, B.', 'Thuiller, W.', 'Warton, D. I.',
    'Wintle, B. A.', 'Hartig, F.', 'Dormann, C. F.'), year=2017,
    title='Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure',
    journal='Ecography', volume='40', issue='8', pages='913\u2013929', doi='10.1111/ecog.02881', status='known')

# ------------------------------------------------------------- imbalance
ref('smote', type='article', authors=A('Chawla, N. V.', 'Bowyer, K. W.', 'Hall, L. O.', 'Kegelmeyer, W. P.'),
    year=2002, title='SMOTE: Synthetic minority over-sampling technique',
    journal='Journal of Artificial Intelligence Research', volume='16', pages='321\u2013357',
    doi='10.1613/jair.953', status='known')
ref('adasyn', type='inproceedings', authors=A('He, H.', 'Bai, Y.', 'Garcia, E. A.', 'Li, S.'), year=2008,
    title='ADASYN: Adaptive synthetic sampling approach for imbalanced learning',
    booktitle='2008 IEEE International Joint Conference on Neural Networks', pages='1322\u20131328',
    publisher='IEEE', doi='10.1109/IJCNN.2008.4633969', status='known')
ref('batista', type='article', authors=A('Batista, G. E. A. P. A.', 'Prati, R. C.', 'Monard, M. C.'), year=2004,
    title='A study of the behavior of several methods for balancing machine learning training data',
    journal='ACM SIGKDD Explorations Newsletter', volume='6', issue='1', pages='20\u201329',
    doi='10.1145/1007730.1007735', status='known')
ref('tomek', type='article', authors=A('Tomek, I.'), year=1976, title='Two modifications of CNN',
    journal='IEEE Transactions on Systems, Man, and Cybernetics', volume='SMC-6', issue='11',
    pages='769\u2013772', doi='10.1109/TSMC.1976.4309452', status='known')
ref('imblearn', type='article', authors=A('Lema\u00eetre, G.', 'Nogueira, F.', 'Aridas, C. K.'), year=2017,
    title='Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning',
    journal='Journal of Machine Learning Research', volume='18', issue='17', pages='1\u20135', status='known')
ref('goorbergh', type='article', authors=A('van den Goorbergh, R.', 'van Smeden, M.', 'Timmerman, D.', 'Van Calster, B.'),
    year=2022, title='The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression',
    journal='Journal of the American Medical Informatics Association', volume='29', issue='9',
    pages='1525\u20131534', doi='10.1093/jamia/ocac093', status='known', sortname='Goorbergh')
ref('carriero', type='article', authors=A(
    'Carriero, A.', 'Luijken, K.', 'de Hond, A.', 'Moons, K. G. M.', 'van Calster, B.', 'van Smeden, M.'),
    year=2025, title='The harms of class imbalance corrections for machine learning based prediction models: A simulation study',
    journal='Statistics in Medicine', volume='44', issue='3\u20134', article='e10320',
    doi='10.1002/sim.10320', status='verified')
ref('elor', type='preprint', authors=A('Elor, Y.', 'Averbuch-Elor, H.'), year=2022,
    title='To SMOTE, or not to SMOTE?', server='arXiv', doi='10.48550/arXiv.2201.08528', status='known')

# ------------------------------------------------------------- statistics, metrics
ref('cohen', type='article', authors=A('Cohen, J.'), year=1960,
    title='A coefficient of agreement for nominal scales', journal='Educational and Psychological Measurement',
    volume='20', issue='1', pages='37\u201346', doi='10.1177/001316446002000104', status='known')
ref('delgado', type='article', authors=A('Delgado, R.', 'Tibau, X.-A.'), year=2019,
    title="Why Cohen's kappa should be avoided as performance measure in classification",
    journal='PLoS ONE', volume='14', issue='9', article='e0222916',
    doi='10.1371/journal.pone.0222916', status='known')
ref('wilson', type='article', authors=A('Wilson, E. B.'), year=1927,
    title='Probable inference, the law of succession, and statistical inference',
    journal='Journal of the American Statistical Association', volume='22', issue='158', pages='209\u2013212',
    doi='10.1080/01621459.1927.10502953', status='known')
ref('holm', type='article', authors=A('Holm, S.'), year=1979,
    title='A simple sequentially rejective multiple test procedure', journal='Scandinavian Journal of Statistics',
    volume='6', issue='2', pages='65\u201370', status='known')
ref('demsar', type='article', authors=A('Dem\u0161ar, J.'), year=2006,
    title='Statistical comparisons of classifiers over multiple data sets',
    journal='Journal of Machine Learning Research', volume='7', pages='1\u201330', status='known')
ref('nadeau', type='article', authors=A('Nadeau, C.', 'Bengio, Y.'), year=2003,
    title='Inference for the generalization error', journal='Machine Learning', volume='52', issue='3',
    pages='239\u2013281', doi='10.1023/A:1024068626366', status='known')

# ------------------------------------------------------------- credit scoring
ref('lessmann', type='article', authors=A('Lessmann, S.', 'Baesens, B.', 'Seow, H.-V.', 'Thomas, L. C.'), year=2015,
    title='Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research',
    journal='European Journal of Operational Research', volume='247', issue='1', pages='124\u2013136',
    doi='10.1016/j.ejor.2015.05.030', status='known')
ref('baesens', type='article', authors=A('Baesens, B.', 'Van Gestel, T.', 'Viaene, S.', 'Stepanova, M.', 'Suykens, J.', 'Vanthienen, J.'),
    year=2003, title='Benchmarking state-of-the-art classification algorithms for credit scoring',
    journal='Journal of the Operational Research Society', volume='54', issue='6', pages='627\u2013635',
    doi='10.1057/palgrave.jors.2601545', status='known')
ref('brownmues', type='article', authors=A('Brown, I.', 'Mues, C.'), year=2012,
    title='An experimental comparison of classification algorithms for imbalanced credit scoring data sets',
    journal='Expert Systems with Applications', volume='39', issue='3', pages='3446\u20133453',
    doi='10.1016/j.eswa.2011.09.033', status='known')
ref('gunnarsson', type='article', authors=A('Gunnarsson, B. R.', 'vanden Broucke, S.', 'Baesens, B.', '\u00d3skarsd\u00f3ttir, M.', 'Lemahieu, W.'),
    year=2021, title="Deep learning for credit scoring: Do or don't?",
    journal='European Journal of Operational Research', volume='295', issue='1', pages='292\u2013305',
    doi='10.1016/j.ejor.2021.03.006', status='known')
ref('dastile', type='article', authors=A('Dastile, X.', 'Celik, T.', 'Potsane, M.'), year=2020,
    title='Statistical and machine learning models in credit scoring: A systematic literature review',
    journal='Applied Soft Computing', volume='91', article='106263', doi='10.1016/j.asoc.2020.106263', status='known')
ref('breiman', type='article', authors=A('Breiman, L.'), year=2001, title='Random forests',
    journal='Machine Learning', volume='45', issue='1', pages='5\u201332', doi='10.1023/A:1010933404324', status='known')

# ------------------------------------------------------------- data
ref('hofmann', type='dataset', authors=A('Hofmann, H.'), year=1994, title='Statlog (German Credit Data)',
    publisher='UCI Machine Learning Repository', doi='10.24432/C5NC77', status='verified')
ref('wdbc', type='dataset', authors=A('Wolberg, W.', 'Mangasarian, O.', 'Street, N.', 'Street, W.'), year=1993,
    title='Breast Cancer Wisconsin (Diagnostic)', publisher='UCI Machine Learning Repository',
    doi='10.24432/C5DW2B', status='verified')
ref('hfdata', type='dataset', authors=[('UCI Machine Learning Repository', '')], org=True, year=2020,
    title='Heart failure clinical records', publisher='UCI Machine Learning Repository',
    doi='10.24432/C5Z89R', status='check', note='creator field as UCI lists it to confirm')
ref('ahmad', type='article', authors=A('Ahmad, T.', 'Munir, A.', 'Bhatti, S. H.', 'Aftab, M.', 'Raza, M. A.'), year=2017,
    title='Survival analysis of heart failure patients: A case study', journal='PLoS ONE', volume='12',
    issue='7', article='e0181001', doi='10.1371/journal.pone.0181001', status='known')
ref('chiccohf', type='article', authors=A('Chicco, D.', 'Jurman, G.'), year=2020,
    title='Machine learning can predict survival of patients with heart failure from serum creatinine and ejection fraction alone',
    journal='BMC Medical Informatics and Decision Making', volume='20', article='16',
    doi='10.1186/s12911-020-1023-5', status='known')
ref('ospidata', type='dataset', authors=A('Sakar, C.', 'Kastro, Y.'), year=2018,
    title='Online Shoppers Purchasing Intention Dataset', publisher='UCI Machine Learning Repository',
    doi='10.24432/C5F88Q', status='verified')
ref('sakar', type='article', authors=A('Sakar, C. O.', 'Polat, S. O.', 'Katircioglu, M.', 'Kastro, Y.'), year=2019,
    title="Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks",
    journal='Neural Computing and Applications', volume='31', issue='10', pages='6893\u20136908',
    doi='10.1007/s00521-018-3523-0', status='known')
ref('strokedata', type='dataset', authors=[('fedesoriano', '')], org=True, year=2021,
    title='Stroke prediction dataset', publisher='Kaggle',
    url='https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset',
    status='check', note='year and access date to confirm when the file is supplied')
ref('telcodata', type='dataset', authors=[('IBM', '')], org=True, year=2019,
    title='Telco customer churn', publisher='Kaggle',
    url='https://www.kaggle.com/datasets/blastchar/telco-customer-churn',
    status='check', note='creator and year to confirm when the file is supplied')
ref('mishra', type='dataset', authors=A('Mishra, A.'), year=2022,
    title='Loan approval datasets for prediction', publisher='Kaggle',
    url='https://www.kaggle.com/datasets/abhishekmishra08/loan-approval-datasets',
    accessed='October 19, 2026', status='check',
    note='file loan_data.csv, SHA-256 f818e574f6a7e4ce3101a5c1ba8ebf404d768d681169e9985b5e45a7565ea97c; page title as shown on Kaggle, author name and year as supplied by the authors')
ref('dhldata', type='dataset', authors=[('altruistdelhite04', '')], org=True, year=2019,
    title='Loan prediction problem dataset', publisher='Kaggle',
    url='https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset',
    accessed='September 29, 2026', status='check', note='publication year on the Kaggle page to confirm')

# ------------------------------------------------------------- software
ref('sklearn', type='article', authors=A(
    'Pedregosa, F.', 'Varoquaux, G.', 'Gramfort, A.', 'Michel, V.', 'Thirion, B.', 'Grisel, O.',
    'Blondel, M.', 'Prettenhofer, P.', 'Weiss, R.', 'Dubourg, V.', 'Vanderplas, J.', 'Passos, A.',
    'Cournapeau, D.', 'Brucher, M.', 'Perrot, M.', 'Duchesnay, \u00c9.'), year=2011,
    title='Scikit-learn: Machine learning in Python', journal='Journal of Machine Learning Research',
    volume='12', pages='2825\u20132830', status='known')
ref('numpy', type='article', authors=A(
    'Harris, C. R.', 'Millman, K. J.', 'van der Walt, S. J.', 'Gommers, R.', 'Virtanen, P.', 'Cournapeau, D.',
    'Wieser, E.', 'Taylor, J.', 'Berg, S.', 'Smith, N. J.', 'Kern, R.', 'Picus, M.', 'Hoyer, S.',
    'van Kerkwijk, M. H.', 'Brett, M.', 'Haldane, A.', 'del R\u00edo, J. F.', 'Wiebe, M.', 'Peterson, P.',
    "G\u00e9rard-Marchant, P.", 'Sheppard, K.', 'Reddy, T.', 'Weckesser, W.', 'Abbasi, H.', 'Gohlke, C.',
    'Oliphant, T. E.'), year=2020, title='Array programming with NumPy', journal='Nature', volume='585',
    issue='7825', pages='357\u2013362', doi='10.1038/s41586-020-2649-2', status='known')
ref('scipy', type='article', authors=A('Virtanen, P.', 'Gommers, R.', 'Oliphant, T. E.', 'Haberland, M.', 'Reddy, T.',
    'Cournapeau, D.', 'Burovski, E.', 'Peterson, P.', 'Weckesser, W.', 'Bright, J.'), etal=True, year=2020,
    title='SciPy 1.0: Fundamental algorithms for scientific computing in Python', journal='Nature Methods',
    volume='17', issue='3', pages='261\u2013272', doi='10.1038/s41592-019-0686-2', status='known')
ref('pandas', type='inproceedings', authors=A('McKinney, W.'), year=2010,
    title='Data structures for statistical computing in Python',
    booktitle='Proceedings of the 9th Python in Science Conference', pages='56\u201361',
    doi='10.25080/Majora-92bf1922-00a', status='known')
ref('matplotlib', type='article', authors=A('Hunter, J. D.'), year=2007,
    title='Matplotlib: A 2D graphics environment', journal='Computing in Science & Engineering',
    volume='9', issue='3', pages='90\u201395', doi='10.1109/MCSE.2007.55', status='known')
ref('sklearnsw', type='software', authors=[('The scikit-learn developers', '')], org=True, year=2025,
    title='scikit-learn', version='1.6.1', publisher='Zenodo', doi='10.5281/zenodo.591564',
    status='check', note='concept DOI; the version-specific DOI for 1.6.1 can replace it')
ref('credaudit', type='software', authors=A('Hassan, M. M.', 'Sadi, A. H. M. S.', 'Jamil, M. H.', 'Al Rian, A.', 'Hossen, A.', 'Sayeed, M. S.'),
    year=2026, title='credaudit: An audit battery for machine-learning evaluation pipelines', version='1.1.0',
    publisher='Zenodo', doi='10.5281/zenodo.24242613', status='verified',
    note='DOI issued when the repository is archived on Zenodo')
# ------------------------------------------------------------- supplement only
ref('friedman37', type='article', authors=A('Friedman, M.'), year=1937,
    title='The use of ranks to avoid the assumption of normality implicit in the analysis of variance',
    journal='Journal of the American Statistical Association', volume='32', issue='200', pages='675\u2013701',
    doi='10.1080/01621459.1937.10503522', status='known')
ref('nemenyi', type='thesis', authors=A('Nemenyi, P. B.'), year=1963, title='Distribution-free multiple comparisons',
    school='Princeton University', status='known')
ref('dietterich', type='article', authors=A('Dietterich, T. G.'), year=1998,
    title='Approximate statistical tests for comparing supervised classification learning algorithms',
    journal='Neural Computation', volume='10', issue='7', pages='1895\u20131923',
    doi='10.1162/089976698300017197', status='known')
ref('platt', type='chapter', authors=A('Platt, J.'), year=1999,
    title='Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods',
    editors='A. J. Smola, P. Bartlett, B. Sch\u00f6lkopf, & D. Schuurmans', booktitle='Advances in large margin classifiers',
    pages='61\u201374', publisher='MIT Press', status='known')
ref('zadrozny', type='inproceedings', authors=A('Zadrozny, B.', 'Elkan, C.'), year=2002,
    title='Transforming classifier scores into accurate multiclass probability estimates',
    booktitle='Proceedings of the Eighth ACM SIGKDD International Conference on Knowledge Discovery and Data Mining',
    pages='694\u2013699', doi='10.1145/775047.775151', status='known')
ref('niculescu', type='inproceedings', authors=A('Niculescu-Mizil, A.', 'Caruana, R.'), year=2005,
    title='Predicting good probabilities with supervised learning',
    booktitle='Proceedings of the 22nd International Conference on Machine Learning', pages='625\u2013632',
    doi='10.1145/1102351.1102430', status='known')
ref('brier', type='article', authors=A('Brier, G. W.'), year=1950,
    title='Verification of forecasts expressed in terms of probability', journal='Monthly Weather Review',
    volume='78', issue='1', pages='1\u20133', status='known')
ref('saito', type='article', authors=A('Saito, T.', 'Rehmsmeier, M.'), year=2015,
    title='The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets',
    journal='PLoS ONE', volume='10', issue='3', article='e0118432', doi='10.1371/journal.pone.0118432', status='known')
ref('elkan', type='inproceedings', authors=A('Elkan, C.'), year=2001, title='The foundations of cost-sensitive learning',
    booktitle='Proceedings of the 17th International Joint Conference on Artificial Intelligence',
    pages='973\u2013978', status='known')
ref('verbraken', type='article', authors=A('Verbraken, T.', 'Bravo, C.', 'Weber, R.', 'Baesens, B.'), year=2014,
    title='Development and application of consumer credit scoring models using profit-based classification measures',
    journal='European Journal of Operational Research', volume='238', issue='2', pages='505\u2013513',
    doi='10.1016/j.ejor.2014.04.001', status='known')
ref('hooker', type='article', authors=A('Hooker, G.', 'Mentch, L.', 'Zhou, S.'), year=2021,
    title='Unrestricted permutation forces extrapolation: Variable importance requires at least one more model, or there is no free variable importance',
    journal='Statistics and Computing', volume='31', issue='6', article='82',
    doi='10.1007/s11222-021-10057-z', status='known')
ref('fisher', type='article', authors=A('Fisher, A.', 'Rudin, C.', 'Dominici, F.'), year=2019,
    title="All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously",
    journal='Journal of Machine Learning Research', volume='20', issue='177', pages='1\u201381', status='known')
ref('matthews', type='article', authors=A('Matthews, B. W.'), year=1975,
    title='Comparison of the predicted and observed secondary structure of T4 phage lysozyme',
    journal='Biochimica et Biophysica Acta (BBA) \u2013 Protein Structure', volume='405', issue='2',
    pages='442\u2013451', doi='10.1016/0005-2795(75)90109-9', status='known')


ref('geurts', type='article', authors=A('Geurts, P.', 'Ernst, D.', 'Wehenkel, L.'), year=2006,
    title='Extremely randomized trees', journal='Machine Learning', volume='63', issue='1', pages='3\u201342',
    doi='10.1007/s10994-006-6226-1', status='known')
ref('adaboost', type='article', authors=A('Freund, Y.', 'Schapire, R. E.'), year=1997,
    title='A decision-theoretic generalization of on-line learning and an application to boosting',
    journal='Journal of Computer and System Sciences', volume='55', issue='1', pages='119\u2013139',
    doi='10.1006/jcss.1997.1504', status='known')
ref('gbm', type='article', authors=A('Friedman, J. H.'), year=2001,
    title='Greedy function approximation: A gradient boosting machine', journal='The Annals of Statistics',
    volume='29', issue='5', pages='1189\u20131232', doi='10.1214/aos/1013203451', status='known')
ref('wolpert', type='article', authors=A('Wolpert, D. H.'), year=1992, title='Stacked generalization',
    journal='Neural Networks', volume='5', issue='2', pages='241\u2013259',
    doi='10.1016/S0893-6080(05)80023-1', status='known')
ref('nearmiss', type='inproceedings', authors=A('Zhang, J.', 'Mani, I.'), year=2003,
    title='kNN approach to unbalanced data distributions: A case study involving information extraction',
    booktitle='Proceedings of the ICML 2003 Workshop on Learning from Imbalanced Datasets', status='known')

# ================================================================== rendering
def _tex(s):
    rep = {'&': r'\&', '%': r'\%', '#': r'\#', '_': r'\_', '$': r'\$'}
    return ''.join(rep.get(c, c) for c in s)


def _apa_authors(r):
    au = r['authors']
    if r.get('org'):
        return au[0][0] + '.'          # APA: "Organization. (Year)."
    names = [f'{f}, {i}' for f, i in au]
    if r.get('etal'):
        return ', '.join(names) + ', et al.'
    if len(names) == 1:
        return names[0]
    if len(names) <= 20:
        return ', '.join(names[:-1]) + ', \\& ' + names[-1]
    return ', '.join(names[:19]) + ', \u2026 ' + names[-1]


def _cite_names(r):
    au = r['authors']
    if r.get('org'):
        return au[0][0]
    fam = [f for f, _ in au]
    if len(fam) == 1:
        return fam[0]
    if len(fam) == 2 and not r.get('etal'):
        return f'{fam[0]} and {fam[1]}'
    return f'{fam[0]} et~al.'


def sort_key(r):
    first = r.get('sortname') or r['authors'][0][0]
    return (first.lower().replace('\u00d3', 'O').replace('\u017d', 'Z'),
            [f.lower() for f, _ in r['authors'][1:]], r['year'], r['title'].lower())


def _doi(r):
    if r.get('doi'):
        return f' \\url{{https://doi.org/{r["doi"]}}}'
    if r.get('url'):
        acc = f' Accessed {r["accessed"]}.' if r.get('accessed') else ''
        return f' \\url{{{r["url"]}}}.{acc}'
    if r.get('doi_field'):
        return f' \\textbf{{[[{r["doi_field"]}]]}}'
    return ''


def render(r, year_label):
    au, y, t = _apa_authors(r), year_label, _tex(r['title'])
    k = r['type']
    if k == 'article':
        loc = f'\\textit{{{_tex(r["journal"])}}}'
        if r.get('volume'):
            loc += f', \\textit{{{r["volume"]}}}'
        if r.get('issue'):
            loc += f'({r["issue"]})'
        if r.get('article'):
            loc += f', Article {r["article"]}'
        elif r.get('pages'):
            loc += f', {r["pages"]}'
        s = f'{au} ({y}). {t}. {loc}.'
    elif k == 'inproceedings':
        pp = f' (pp.~{r["pages"]})' if r.get('pages') else (f' (Article~{r["article"]})' if r.get('article') else '')
        vol = f' (Vol.~{r["volume"]})' if r.get('volume') else ''
        pub = f' {_tex(r["publisher"])}.' if r.get('publisher') else ''
        s = f'{au} ({y}). {t}. In \\textit{{{_tex(r["booktitle"])}}}{vol}{pp}.{pub}'
    elif k == 'chapter':
        s = (f'{au} ({y}). {t}. In {_tex(r["editors"])} (Eds.), \\textit{{{_tex(r["booktitle"])}}} '
             f'(pp.~{r["pages"]}). {_tex(r["publisher"])}.')
    elif k == 'preprint':
        s = f'{au} ({y}). \\textit{{{t}}} [Preprint]. {r["server"]}.'
    elif k == 'dataset':
        s = f'[dataset] {au} ({y}). \\textit{{{t}}} [Data set]. {_tex(r["publisher"])}.'
    elif k == 'software':
        s = (f'{au} ({y}). \\textit{{{t}}} (Version {r["version"]}) [Computer software]. '
             f'{_tex(r["publisher"])}.')
    elif k == 'thesis':
        s = f'{au} ({y}). \\textit{{{t}}} [Doctoral dissertation]. {_tex(r["school"])}.'
    else:
        raise ValueError(k)
    return s + _doi(r)


def bibliography(keys):
    """thebibliography for natbib author-year: APA order, a/b suffixes for
    same-author same-year entries."""
    rs = sorted((R[k] for k in keys), key=sort_key)
    groups = {}
    for r in rs:
        groups.setdefault((_cite_names(r), r['year']), []).append(r)
    labels = {}
    for (nm, y), g in groups.items():
        for i, r in enumerate(g):
            labels[r['key']] = f'{y}{"abcdefghij"[i]}' if len(g) > 1 else str(y)
    out = ['\\begin{thebibliography}{%d}' % len(rs), '\\expandafter\\ifx\\csname url\\endcsname\\relax',
           '  \\def\\url#1{\\texttt{#1}}\\fi']
    for r in rs:
        yl = labels[r['key']]
        out.append(f'\\bibitem[{{{_cite_names(r)}({yl})}}]{{{r["key"]}}}')
        out.append(render(r, yl))
        out.append('')
    out.append('\\end{thebibliography}')
    return '\n'.join(out)


def verification_rows(keys):
    rows = []
    for r in sorted((R[k] for k in keys), key=sort_key):
        rows.append(dict(key=r['key'], status=r['status'], citation=render(r, str(r['year'])),
                         note=r.get('note', '')))
    return rows

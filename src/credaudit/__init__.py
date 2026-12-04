"""credaudit: an audit battery for machine-learning evaluation pipelines."""
from .core import (audit, Finding, label_determinism, partition_overlap, interpolation_overlap, scored_rate_check, continuous_columns,
                   fold_interpolation, fold_integrity, pipeline_order, pipeline_order_source,
                   trivial_baselines, kappa_consistency, kappa_deviation, power_attainable,
                   schema_overlap)

__version__ = '1.2.0'
__all__ = ['audit', 'Finding', 'label_determinism', 'partition_overlap', 'interpolation_overlap', 'scored_rate_check', 'continuous_columns',
           'fold_interpolation', 'fold_integrity', 'pipeline_order', 'pipeline_order_source',
           'trivial_baselines', 'kappa_consistency', 'kappa_deviation', 'power_attainable',
           'schema_overlap']

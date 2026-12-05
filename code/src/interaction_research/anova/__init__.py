"""Functional effects with explicit product, conditional and finite-basis meanings."""

from .analytical import (
    GaussianForestMarginalProjector,
    GaussianPolynomialOracle,
    GaussianProjectionSampler,
)
from .conditional import (
    EmpiricalConditionalSampler,
    conditional_mobius_anova,
    empirical_hierarchical_anova,
)
from .marginal import AnovaResult, duplicate_feature_groups, product_marginal_anova

__all__ = [
    "AnovaResult",
    "EmpiricalConditionalSampler",
    "GaussianForestMarginalProjector",
    "GaussianPolynomialOracle",
    "GaussianProjectionSampler",
    "conditional_mobius_anova",
    "duplicate_feature_groups",
    "empirical_hierarchical_anova",
    "product_marginal_anova",
]

"""MADClean: model-aware selection of candidate repairs under quality, exposure and cost budgets."""
from .detector import HybridErrorDetector, RuleSpec
from .candidates import BuiltInRepairs
from .importance import LinearInfluence, ModelAdapter, SUPPORTED_MODELS
from .solvers import (MADCleanConfig, MADCleanPipeline, mckp_greedy, reference_budgets, solve_dual,
                      solve_core_dp, solve_appr, solve_rl, low_defect_tuples)

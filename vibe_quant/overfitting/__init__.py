"""Overfitting prevention pipeline.

Provides toggleable filters for detecting overfit strategies:
- Deflated Sharpe Ratio (DSR): multiple testing correction
- Walk-Forward Analysis (WFA): sliding train/test windows
- Purged K-Fold CV: cross-validation with embargo
- Pipeline Orchestrator: toggleable filter chain
"""

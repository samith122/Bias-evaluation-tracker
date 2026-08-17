import pandas as pd
import numpy as np

class BiasDetector:
    """
    Class to detect and measure bias in datasets.
    """

    def __init__(self, data, sensitive_attr, outcome_attr):
        """
        Initialize with data and attributes.

        Args:
            data (pd.DataFrame): The dataset.
            sensitive_attr (str): Sensitive attribute column (e.g., 'gender').
            outcome_attr (str): Outcome attribute column (e.g., 'outcome').
        """
        self.data = data
        self.sensitive = sensitive_attr
        self.outcome = outcome_attr
        self.groups = {}

    def group_by_sensitive(self):
        """
        Group data by sensitive attribute.
        """
        self.groups = self.data.groupby(self.sensitive)

    def disparate_impact(self):
        """
        Calculate Disparate Impact.

        Returns:
            dict: Disparate impact for each group.
        """
        di = {}
        overall_rate = self.data[self.outcome].mean()
        for name, group in self.groups:
            group_rate = group[self.outcome].mean()
            di[name] = group_rate / overall_rate if overall_rate > 0 else 0
        return di

    def statistical_parity_difference(self):
        """
        Calculate Statistical Parity Difference.

        Returns:
            dict: SPD for each group compared to the privileged group (assuming first group is privileged).
        """
        spd = {}
        privileged_rate = list(self.groups)[0][1][self.outcome].mean()
        for name, group in self.groups:
            group_rate = group[self.outcome].mean()
            spd[name] = group_rate - privileged_rate
        return spd

    def equal_opportunity_difference(self, true_outcome_attr):
        """
        Calculate Equal Opportunity Difference (for binary classification).

        Args:
            true_outcome_attr (str): True outcome column.

        Returns:
            dict: EOD for each group.
        """
        eod = {}
        privileged_tpr = self._true_positive_rate(list(self.groups)[0][1], true_outcome_attr)
        for name, group in self.groups:
            group_tpr = self._true_positive_rate(group, true_outcome_attr)
            eod[name] = group_tpr - privileged_tpr
        return eod

    def _true_positive_rate(self, group, true_attr):
        """
        Calculate True Positive Rate for a group.

        Args:
            group (pd.DataFrame): Group data.
            true_attr (str): True outcome column.

        Returns:
            float: TPR.
        """
        tp = ((group[self.outcome] == 1) & (group[true_attr] == 1)).sum()
        fn = ((group[self.outcome] == 0) & (group[true_attr] == 1)).sum()
        return tp / (tp + fn) if (tp + fn) > 0 else 0

    def class_imbalance(self):
        """
        Check for class imbalance in sensitive attribute.

        Returns:
            dict: Counts for each group.
        """
        return self.data[self.sensitive].value_counts().to_dict()

    def bias_score(self, metrics):
        """
        Compute an overall bias score based on metrics.

        Args:
            metrics (dict): Dictionary of metrics.

        Returns:
            str: 'low', 'medium', 'high'.
        """
        # Simple heuristic: if any DI < 0.8 or > 1.25, high bias
        di_values = [v for v in metrics.get('disparate_impact', {}).values()]
        if any(v < 0.8 or v > 1.25 for v in di_values):
            return 'high'
        elif any(v < 0.9 or v > 1.1 for v in di_values):
            return 'medium'
        else:
            return 'low'
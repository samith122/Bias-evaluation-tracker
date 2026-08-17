import matplotlib.pyplot as plt
import seaborn as sns

class Visualizer:
    """
    Class to create visualizations for bias analysis.
    """

    def __init__(self, data, sensitive_attr, outcome_attr):
        self.data = data
        self.sensitive = sensitive_attr
        self.outcome = outcome_attr

    def plot_outcome_distribution(self):
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=self.sensitive, y=self.outcome, data=self.data, ax=ax)
        ax.set_title('Outcome Distribution by Sensitive Attribute')
        ax.set_ylabel('Outcome Rate')
        ax.set_xlabel(self.sensitive)
        plt.tight_layout()
        return fig

    def plot_group_counts(self):
        fig, ax = plt.subplots(figsize=(8, 5))
        self.data[self.sensitive].value_counts().plot(kind='bar', ax=ax, color='#4c72b0')
        ax.set_title('Group Counts')
        ax.set_ylabel('Count')
        ax.set_xlabel(self.sensitive)
        plt.tight_layout()
        return fig

    def plot_disparate_impact(self, di_dict):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(di_dict.keys(), di_dict.values(), color='#dd8452')
        ax.axhline(y=1, color='red', linestyle='--')
        ax.set_title('Disparate Impact')
        ax.set_ylabel('DI')
        ax.set_xlabel(self.sensitive)
        plt.tight_layout()
        return fig

    def fairness_dashboard(self, metrics):
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        rates = self.data.groupby(self.sensitive)[self.outcome].mean()
        rates.plot(kind='bar', ax=axes[0,0], color='#4c72b0')
        axes[0,0].set_title('Outcome Rates by Group')
        axes[0,0].set_ylabel('Rate')

        counts = self.data[self.sensitive].value_counts()
        counts.plot(kind='bar', ax=axes[0,1], color='#55a868')
        axes[0,1].set_title('Group Counts')
        axes[0,1].set_ylabel('Count')

        if 'disparate_impact' in metrics:
            di = metrics['disparate_impact']
            axes[1,0].bar(di.keys(), di.values(), color='#c44e52')
            axes[1,0].axhline(y=1, color='red', linestyle='--')
            axes[1,0].set_title('Disparate Impact')
            axes[1,0].set_ylabel('DI')

        axes[1,1].text(0.5, 0.5, f"Bias Score:\n{metrics.get('bias_score', 'N/A')}",
                       fontsize=20, ha='center', va='center')
        axes[1,1].axis('off')
        axes[1,1].set_title('Overall Bias Score')

        plt.tight_layout()
        return fig
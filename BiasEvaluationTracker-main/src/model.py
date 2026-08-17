import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
import numpy as np

class ModelTrainer:
    """
    Class to train a simple ML model and evaluate bias in predictions.
    """

    def __init__(self, data, features, target):
        """
        Initialize with data and columns.

        Args:
            data (pd.DataFrame): Dataset.
            features (list): Feature columns.
            target (str): Target column.
        """
        self.data = data
        self.features = features
        self.target = target
        self.model = None
        self.predictions = None

    def train_logistic_regression(self):
        """
        Train a Logistic Regression model.
        """
        X = self.data[self.features]
        y = self.data[self.target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        self.model = LogisticRegression()
        self.model.fit(X_train, y_train)
        self.predictions = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, self.predictions)
        print(f"Model Accuracy: {accuracy}")
        return self.model

    def train_decision_tree(self):
        """
        Train a Decision Tree model.
        """
        X = self.data[self.features]
        y = self.data[self.target]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        self.model = DecisionTreeClassifier()
        self.model.fit(X_train, y_train)
        self.predictions = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, self.predictions)
        print(f"Model Accuracy: {accuracy}")
        return self.model

    def evaluate_bias_in_predictions(self, sensitive_attr):
        """
        Evaluate bias in model predictions.

        Args:
            sensitive_attr (str): Sensitive attribute.

        Returns:
            dict: Bias metrics for predictions.
        """
        # Add predictions to test data
        X = self.data[self.features]
        y = self.data[self.target]
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
        test_data = X_test.copy()
        test_data[self.target] = y_test
        test_data['prediction'] = self.predictions
        test_data[sensitive_attr] = self.data.loc[test_data.index, sensitive_attr]

        # Use BiasDetector on predictions
        from .bias_detector import BiasDetector
        detector = BiasDetector(test_data, sensitive_attr, 'prediction')
        detector.group_by_sensitive()
        di = detector.disparate_impact()
        spd = detector.statistical_parity_difference()
        return {'disparate_impact': di, 'statistical_parity_difference': spd}
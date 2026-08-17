import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

class DataLoader:
    """
    Class to load and preprocess datasets for bias evaluation.
    """

    def __init__(self):
        self.data = None
        self.encoders = {}

    def load_csv(self, file_path):
        """
        Load data from a CSV file.

        Args:
            file_path (str): Path to the CSV file.

        Returns:
            pd.DataFrame: Loaded dataframe.
        """
        self.data = pd.read_csv(file_path)
        return self.data

    def clean_data(self):
        """
        Clean the data: handle missing values, etc.
        For simplicity, drop rows with missing values.
        """
        if self.data is not None:
            self.data = self.data.dropna()
        return self.data

    def encode_categorical(self, columns):
        """
        Encode categorical variables using LabelEncoder.

        Args:
            columns (list): List of column names to encode.
        """
        for col in columns:
            if col in self.data.columns:
                le = LabelEncoder()
                self.data[col] = le.fit_transform(self.data[col])
                self.encoders[col] = le

    def get_data(self):
        """
        Get the processed data.

        Returns:
            pd.DataFrame: Processed dataframe.
        """
        return self.data
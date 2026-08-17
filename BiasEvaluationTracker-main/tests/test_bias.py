import unittest
from src.data_loader import DataLoader
from src.bias_detector import BiasDetector

class TestBiasEvaluation(unittest.TestCase):

    def setUp(self):
        self.loader = DataLoader()
        self.data = self.loader.load_csv('data/sample_hiring_data.csv')
        self.loader.clean_data()
        self.loader.encode_categorical(['gender', 'location'])

    def test_data_loading(self):
        self.assertIsNotNone(self.data)

    def test_bias_detection(self):
        detector = BiasDetector(self.data, 'gender', 'outcome')
        detector.group_by_sensitive()
        di = detector.disparate_impact()
        self.assertIsInstance(di, dict)

if __name__ == '__main__':
    unittest.main()
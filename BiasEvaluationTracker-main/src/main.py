from src.data_loader import DataLoader
from src.bias_detector import BiasDetector
from src.visualizer import Visualizer
from src.model import ModelTrainer

def main():
    # Load sample data
    loader = DataLoader()
    data = loader.load_csv('data/sample_hiring_data.csv')
    print("Data loaded:")
    print(data.head())

    # Clean and encode
    data = loader.clean_data()
    loader.encode_categorical(['gender', 'location'])
    data = loader.get_data()
    print("Data after processing:")
    print(data.head())

    # Bias detection
    detector = BiasDetector(data, 'gender', 'outcome')
    detector.group_by_sensitive()

    di = detector.disparate_impact()
    print("Disparate Impact:", di)

    spd = detector.statistical_parity_difference()
    print("Statistical Parity Difference:", spd)

    imbalance = detector.class_imbalance()
    print("Class Imbalance:", imbalance)

    bias_score = detector.bias_score({'disparate_impact': di})
    print(f"Bias Score: {bias_score}")

    # Visualizations (commented out for non-interactive)
    # viz = Visualizer(data, 'gender', 'outcome')
    # viz.plot_outcome_distribution()

    # Model training
    features = ['age', 'location', 'experience_years']
    trainer = ModelTrainer(data, features, 'outcome')
    trainer.train_logistic_regression()
    pred_bias = trainer.evaluate_bias_in_predictions('gender')
    print("Prediction Bias:", pred_bias)

if __name__ == "__main__":
    main()
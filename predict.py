from src.prediction_service import PredictionService, example_patient


def main():
    service = PredictionService()
    predicted_class, probability = service.predict(example_patient())
    print(f"Predicted class: {predicted_class}")
    if probability is not None:
        print(f"Predicted probability: {probability:.4f}")


if __name__ == "__main__":
    main()


# Iris Flower Classification Project

This project classifies iris flowers into three species (Setosa, Versicolor, Virginica) based on measurements of their petals and sepals.

## Project Structure

```
├── data/
│   └── IRIS.csv              # Original dataset
├── models/
│   └── simple_classifier.py   # Simplified classification model
├── notebooks/
│   └── iris_classification.py # Complete analysis script
├── reports/
│   └── classification_report.md # Detailed findings
├── visuals/
│   ├── iris_visualization.png   # Data exploration plots
│   ├── iris_boxplots.png        # Feature distribution by species
│   ├── model_comparison.png      # Model performance comparison
│   ├── confusion_matrix_decision_tree.png
│   ├── confusion_matrix_k-nearest_neighbors.png
│   └── confusion_matrix_logistic_regression.png
├── requirements.txt             # Python package dependencies
├── run_project.py              # Interactive project runner
└── README.md                   # This file
```

## Getting Started

1. Navigate to the project directory
2. Install required packages:
   ```
   pip install -r requirements.txt
   ```
   Or install packages individually:
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```
3. Run the complete analysis:
   ```
   python notebooks/iris_classification.py
   ```
4. Or run the simplified classifier:
   ```
   python models/simple_classifier.py
   ```
5. Or use the interactive runner:
   ```
   python run_project.py
   ```

## Dataset

The Iris dataset contains 150 samples of iris flowers with 4 features:
- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

Flowers are classified into 3 species:
- Iris Setosa
- Iris Versicolor
- Iris Virginica

## Results

The K-Nearest Neighbors classifier achieved 100% accuracy on the test set, making it the best performing model among those tested.

## Requirements

- Python 3.x
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
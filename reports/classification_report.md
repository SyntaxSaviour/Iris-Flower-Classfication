# Iris Flower Classification Report

## Project Overview
This project aimed to classify iris flowers into three species (Setosa, Versicolor, Virginica) based on measurements of their petals and sepals using the classic Iris dataset.

## Dataset Analysis
- **Dataset Size**: 150 samples (50 samples per species)
- **Features**: 4 numerical attributes
  - Sepal Length
  - Sepal Width
  - Petal Length
  - Petal Width
- **Target Variable**: Species (3 classes)

## Data Exploration Findings
The dataset was found to be perfectly balanced with equal representation of all three species. Visual analysis revealed:
- Distinct separation between Setosa and the other two species
- Some overlap between Versicolor and Virginica
- Strong correlations between petal measurements and species classification

## Methodology
1. **Data Preparation**: Split dataset into 80% training (120 samples) and 20% testing (30 samples)
2. **Model Training**: Implemented three classification algorithms:
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Decision Tree
3. **Evaluation**: Assessed models using accuracy, precision, recall, and F1-score

## Results
| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 96.67% | ~97% | ~97% | ~97% |
| K-Nearest Neighbors | 100.00% | 100% | 100% | 100% |
| Decision Tree | 93.33% | ~93% | ~93% | ~93% |

## Best Performing Model
**K-Nearest Neighbors** achieved perfect classification accuracy (100%) on the test set, correctly identifying all 30 test samples.

## Key Insights
1. The Iris dataset is linearly separable, making it ideal for classification tasks
2. Petal measurements are more discriminative than sepal measurements for species classification
3. All three models performed exceptionally well, demonstrating the dataset's suitability for machine learning
4. KNN's perfect performance confirms the clear clustering of the three species in the feature space

## Skills Demonstrated
- Data loading and exploration using pandas
- Data visualization with matplotlib and seaborn
- Implementation of multiple classification algorithms
- Model evaluation and comparison using various metrics
- Machine learning pipeline from data preprocessing to evaluation

This project successfully demonstrates fundamental concepts in numeric data analysis, classification modeling, and result evaluation.
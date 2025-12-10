import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_and_explore_data():
    """Load the iris dataset and perform initial exploration"""
    # Load the dataset
    df = pd.read_csv('data/IRIS.csv')
    
    print("Dataset Info:")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print("\nFirst 5 rows:")
    print(df.head())
    
    print("\nDataset Summary:")
    print(df.describe())
    
    print("\nSpecies distribution:")
    print(df['species'].value_counts())
    
    return df

def visualize_data(df):
    """Create visualizations to explore the data"""
    # Create a figure with multiple subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Iris Dataset Visualization', fontsize=16)
    
    # Plot 1: Species distribution
    df['species'].value_counts().plot(kind='bar', ax=axes[0,0])
    axes[0,0].set_title('Distribution of Species')
    axes[0,0].set_xlabel('Species')
    axes[0,0].set_ylabel('Count')
    
    # Plot 2: Sepal dimensions scatter plot
    scatter = axes[0,1].scatter(df['sepal_length'], df['sepal_width'], 
                               c=pd.Categorical(df['species']).codes, cmap='viridis')
    axes[0,1].set_xlabel('Sepal Length')
    axes[0,1].set_ylabel('Sepal Width')
    axes[0,1].set_title('Sepal Dimensions by Species')
    plt.colorbar(scatter, ax=axes[0,1], ticks=[0,1,2], 
                 label='Species (0:Setosa, 1:Versicolor, 2:Virginica)')
    
    # Plot 3: Petal dimensions scatter plot
    scatter = axes[1,0].scatter(df['petal_length'], df['petal_width'], 
                               c=pd.Categorical(df['species']).codes, cmap='viridis')
    axes[1,0].set_xlabel('Petal Length')
    axes[1,0].set_ylabel('Petal Width')
    axes[1,0].set_title('Petal Dimensions by Species')
    plt.colorbar(scatter, ax=axes[1,0], ticks=[0,1,2], 
                 label='Species (0:Setosa, 1:Versicolor, 2:Virginica)')
    
    # Plot 4: Pairplot overview
    # We'll create a correlation heatmap instead for better visualization
    corr_matrix = df.select_dtypes(include=[np.number]).corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1,1])
    axes[1,1].set_title('Feature Correlation Matrix')
    
    plt.tight_layout()
    plt.savefig('visuals/iris_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create additional individual plots for better understanding
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    features = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
    
    for i, feature in enumerate(features):
        df.boxplot(column=feature, by='species', ax=axes[i])
        axes[i].set_title(f'{feature.replace("_", " ").title()} by Species')
        axes[i].set_xlabel('Species')
        
    plt.tight_layout()
    plt.savefig('visuals/iris_boxplots.png', dpi=300, bbox_inches='tight')
    plt.show()

def prepare_data(df):
    """Prepare data for machine learning"""
    # Separate features and target
    X = df.drop('species', axis=1)
    y = df['species']
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    return X_train, X_test, y_train, y_test

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train multiple models and evaluate their performance"""
    # Initialize models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=200),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Decision Tree': DecisionTreeClassifier(random_state=42)
    }
    
    results = {}
    
    print("="*60)
    print("MODEL EVALUATION RESULTS")
    print("="*60)
    
    for name, model in models.items():
        # Train the model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        # Store results
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred
        }
        
        print(f"\n{name}:")
        print(f"Accuracy: {accuracy:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred))
        
        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=model.classes_, yticklabels=model.classes_)
        plt.title(f'Confusion Matrix - {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig(f'visuals/confusion_matrix_{name.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.show()
    
    return results

def compare_models(results):
    """Compare all models visually"""
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_names, accuracies, color=['skyblue', 'lightgreen', 'salmon'])
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.1)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('visuals/model_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Find the best model
    best_model_name = max(results, key=lambda x: results[x]['accuracy'])
    best_accuracy = results[best_model_name]['accuracy']
    
    print("="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    print(f"Best Model: {best_model_name} with accuracy: {best_accuracy:.4f}")
    
    for name in model_names:
        print(f"{name}: {results[name]['accuracy']:.4f}")

def main():
    """Main function to run the complete analysis"""
    print("IRIS FLOWER CLASSIFICATION PROJECT")
    print("="*50)
    
    # Step 1: Load and explore data
    df = load_and_explore_data()
    
    # Step 2: Visualize data
    print("\nGenerating visualizations...")
    visualize_data(df)
    
    # Step 3: Prepare data
    X_train, X_test, y_train, y_test = prepare_data(df)
    
    # Step 4: Train and evaluate models
    results = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    # Step 5: Compare models
    compare_models(results)
    
    print("\nAnalysis complete! Check the generated plots for visual insights.")

if __name__ == "__main__":
    main()
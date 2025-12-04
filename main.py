#!/usr/bin/env python3
"""
ML Projects Portfolio
Sample machine learning project demonstrating various algorithms
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')


class MLPipeline:
    """Machine Learning Pipeline for classification tasks"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models = {}
        
    def load_data(self, X, y, test_size=0.2):
        """Split data into train and test sets"""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state
        )
        print(f"Training set size: {self.X_train.shape}")
        print(f"Test set size: {self.X_test.shape}")
        
    def preprocess(self):
        """Standardize features"""
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        print("Data preprocessing completed")
        
    def train_models(self):
        """Train multiple classification models"""
        # Logistic Regression
        self.models['LogisticRegression'] = LogisticRegression(random_state=self.random_state)
        
        # Random Forest
        self.models['RandomForest'] = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        
        # Gradient Boosting
        self.models['GradientBoosting'] = GradientBoostingClassifier(random_state=self.random_state)
        
        for name, model in self.models.items():
            model.fit(self.X_train_scaled, self.y_train)
            print(f"{name} model trained")
            
    def evaluate_models(self):
        """Evaluate model performance"""
        results = {}
        for name, model in self.models.items():
            y_pred = model.predict(self.X_test_scaled)
            results[name] = {
                'accuracy': accuracy_score(self.y_test, y_pred),
                'precision': precision_score(self.y_test, y_pred, average='weighted'),
                'recall': recall_score(self.y_test, y_pred, average='weighted'),
                'f1': f1_score(self.y_test, y_pred, average='weighted')
            }
        return results


if __name__ == "__main__":
    print("ML Projects Portfolio - Training Models")
    print("=" * 50)
    
    # Generate sample data
    from sklearn.datasets import load_iris
    X, y = load_iris(return_X_y=True)
    
    # Initialize pipeline
    pipeline = MLPipeline()
    
    # Execute pipeline
    pipeline.load_data(X, y)
    pipeline.preprocess()
    pipeline.train_models()
    results = pipeline.evaluate_models()
    
    # Print results
    print("\nModel Performance:")
    print("=" * 50)
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        for metric_name, value in metrics.items():
            print(f"  {metric_name}: {value:.4f}")
    
    print("\n" + "=" * 50)
    print("Training completed successfully!")

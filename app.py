import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import json
from flask import Flask, render_template, request, jsonify
import warnings
warnings.filterwarnings('ignore')

# Initialize Flask app
app = Flask(__name__)

# Global variables for model and scaler
model = None
scaler = None
label_encoder = None
feature_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
target_names = ['setosa', 'versicolor', 'virginica']

def load_and_preprocess_data():
    """Load and preprocess the Iris dataset"""
    # Load dataset
    iris = load_iris()
    X = iris.data
    y = iris.target
    
    # Create dataframe for analysis
    df = pd.DataFrame(X, columns=feature_names)
    df['species'] = y
    df['species_name'] = [target_names[i] for i in y]
    
    return df, X, y

def train_model():
    """Train and save the machine learning model"""
    global model, scaler, label_encoder
    
    # Load data
    df, X, y = load_and_preprocess_data()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)
    y_test_encoded = label_encoder.transform(y_test)
    
    # Train model (Random Forest classifier)
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )
    
    model.fit(X_train_scaled, y_train_encoded)
    
    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test_encoded, y_pred)
    
    # Get feature importance
    feature_importance = dict(zip(feature_names, model.feature_importances_))
    
    # Save model and scaler
    with open('iris_model.pkl', 'wb') as f:
        pickle.dump({
            'model': model,
            'scaler': scaler,
            'label_encoder': label_encoder,
            'accuracy': accuracy,
            'feature_importance': feature_importance
        }, f)
    
    return {
        'accuracy': round(accuracy * 100, 2),
        'feature_importance': feature_importance,
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'classification_report': classification_report(y_test_encoded, y_pred, output_dict=True)
    }

def load_trained_model():
    """Load the trained model from file"""
    global model, scaler, label_encoder
    
    try:
        with open('iris_model.pkl', 'rb') as f:
            saved_data = pickle.load(f)
            model = saved_data['model']
            scaler = saved_data['scaler']
            label_encoder = saved_data['label_encoder']
        return True
    except:
        return False

def predict_iris(features):
    """Make prediction for new iris features"""
    if model is None or scaler is None:
        return None, None
    
    # Convert to numpy array and scale
    features_array = np.array(features).reshape(1, -1)
    features_scaled = scaler.transform(features_array)
    
    # Make prediction
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    # Get species name
    species = target_names[prediction]
    
    # Format probabilities as percentages
    prob_percentages = {target_names[i]: round(prob * 100, 2) 
                       for i, prob in enumerate(probabilities)}
    
    return species, prob_percentages

def get_dataset_stats():
    """Get statistics about the Iris dataset"""
    df, X, y = load_and_preprocess_data()
    
    stats = {}
    for feature in feature_names:
        stats[feature] = {
            'min': float(df[feature].min()),
            'max': float(df[feature].max()),
            'mean': float(df[feature].mean()),
            'std': float(df[feature].std())
        }
    
    species_counts = df['species_name'].value_counts().to_dict()
    
    return {
        'feature_stats': stats,
        'species_counts': species_counts,
        'total_samples': len(df)
    }

# Flask Routes
@app.route('/')
def home():
    """Render the main page"""
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train():
    """Train the model and return results"""
    try:
        results = train_model()
        return jsonify({
            'success': True,
            'message': 'Model trained successfully!',
            'results': results
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error training model: {str(e)}'
        })

@app.route('/predict', methods=['POST'])
def predict():
    """Make a prediction based on user input"""
    try:
        # Get data from request
        data = request.get_json()
        
        # Validate input
        required_fields = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width']
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'success': False,
                    'message': f'Missing field: {field}'
                })
        
        # Convert to float
        features = [
            float(data['sepal_length']),
            float(data['sepal_width']),
            float(data['petal_length']),
            float(data['petal_width'])
        ]
        
        # Make prediction
        species, probabilities = predict_iris(features)
        
        if species is None:
            return jsonify({
                'success': False,
                'message': 'Model not trained. Please train the model first.'
            })
        
        # Get dataset statistics for context
        stats = get_dataset_stats()
        
        return jsonify({
            'success': True,
            'prediction': species,
            'probabilities': probabilities,
            'features': dict(zip(feature_names, features)),
            'stats': stats
        })
        
    except ValueError as e:
        return jsonify({
            'success': False,
            'message': f'Invalid input: {str(e)}'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Prediction error: {str(e)}'
        })

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get dataset statistics"""
    try:
        stats = get_dataset_stats()
        return jsonify({
            'success': True,
            'stats': stats
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error getting stats: {str(e)}'
        })

@app.route('/model_info', methods=['GET'])
def model_info():
    """Get information about the trained model"""
    try:
        if load_trained_model():
            with open('iris_model.pkl', 'rb') as f:
                saved_data = pickle.load(f)
            
            return jsonify({
                'success': True,
                'trained': True,
                'accuracy': saved_data['accuracy'],
                'feature_importance': saved_data['feature_importance'],
                'model_type': 'Random Forest Classifier'
            })
        else:
            return jsonify({
                'success': True,
                'trained': False,
                'message': 'Model not trained yet'
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error getting model info: {str(e)}'
        })

if __name__ == '__main__':
    # Train model on startup
    print("Training model...")
    try:
        results = train_model()
        print(f"Model trained with accuracy: {results['accuracy']}%")
    except Exception as e:
        print(f"Error training model: {e}")
        print("Model will be trained when first accessed.")
    
    # Load the trained model
    load_trained_model()
    
    # Run Flask app
    app.run(debug=True, port=5000)
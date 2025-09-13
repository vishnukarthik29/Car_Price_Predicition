import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load and explore the data
def load_and_explore_data(file_path):
    """Load the CSV file and perform basic exploration"""
    df = pd.read_csv(file_path)
    
    print("Dataset Info:")
    print(f"Shape: {df.shape}")
    print("\nFirst few rows:")
    print(df.head())
    
    print("\nDataset Info:")
    print(df.info())
    
    print("\nBasic Statistics:")
    print(df.describe())
    
    print("\nMissing Values:")
    print(df.isnull().sum())
    
    return df

# Data preprocessing
def preprocess_data(df):
    """Clean and preprocess the data"""
    # Drop non-numeric columns that aren't useful for prediction
    columns_to_drop = ['customer name', 'customer e-mail', 'country']
    
    # Only drop columns that actually exist
    existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
    df_processed = df.drop(columns=existing_columns_to_drop)
    
    # Convert any categorical columns to numeric if needed
    for col in df_processed.columns:
        if df_processed[col].dtype == 'object':
            try:
                # Try to convert to numeric
                df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
            except:
                # If conversion fails, use label encoding
                from sklearn.preprocessing import LabelEncoder
                le = LabelEncoder()
                df_processed[col] = le.fit_transform(df_processed[col].astype(str))
    
    # Check for any remaining missing values
    if df_processed.isnull().sum().any():
        print("Filling missing values with median...")
        df_processed = df_processed.fillna(df_processed.median())
    
    return df_processed

# Build ANN model with improved architecture
def create_ann_model(input_dim):
    """Create and compile the ANN model"""
    model = keras.Sequential([
        # Input layer with more neurons
        layers.Dense(128, activation='relu', input_shape=(input_dim,)),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        # Hidden layers with decreasing size
        layers.Dense(64, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.2),
        
        layers.Dense(32, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.1),
        
        layers.Dense(16, activation='relu'),
        layers.Dropout(0.1),
        
        # Output layer for regression
        layers.Dense(1, activation='linear')
    ])
    
    # Use a lower learning rate for better convergence
    optimizer = keras.optimizers.Adam(learning_rate=0.001)
    
    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    return model

# Train the model
def train_model():
    """Main training function"""
    # Load data
    df = load_and_explore_data('car_purchasing.csv')
    
    # Preprocess data
    df_processed = preprocess_data(df)
    
    print("\nProcessed columns:", list(df_processed.columns))
    
    # Define features and target
    # Try to find the target column (car purchase amount)
    target_col = None
    possible_target_names = ['car_purchase_amount', 'car purchase amount', 'purchase_amount', 'amount', 'price']
    
    for col in df_processed.columns:
        col_lower = col.lower().replace(' ', '_').replace('-', '_')
        if any(target_name.replace(' ', '_') in col_lower for target_name in possible_target_names):
            target_col = col
            break
    
    if target_col is None:
        print("Available columns:", list(df_processed.columns))
        # If no obvious target found, use the last column as target
        target_col = df_processed.columns[-1]
        print(f"No obvious target column found. Using last column '{target_col}' as target.")
    
    print(f"Using '{target_col}' as target column")
    
    X = df_processed.drop(target_col, axis=1)
    y = df_processed[target_col]
    
    print(f"\nFeatures: {list(X.columns)}")
    print(f"Target: {target_col}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")
    
    # Check target distribution
    print(f"\nTarget statistics:")
    print(f"Mean: {y.mean():.2f}")
    print(f"Std: {y.std():.2f}")
    print(f"Min: {y.min():.2f}")
    print(f"Max: {y.max():.2f}")
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=None
    )
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Also scale the target for better training (optional but often helpful)
    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).flatten()
    
    print(f"\nScaled target statistics:")
    print(f"Mean: {y_train_scaled.mean():.4f}")
    print(f"Std: {y_train_scaled.std():.4f}")
    
    # Create and train the model
    model = create_ann_model(X_train_scaled.shape[1])
    
    print("\nModel Architecture:")
    model.summary()
    
    # Define callbacks
    early_stopping = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=20,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=0.00001,
        verbose=1
    )
    
    # Train the model with scaled targets
    print("\nTraining the model...")
    history = model.fit(
        X_train_scaled, y_train_scaled,
        epochs=200,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stopping, reduce_lr],
        verbose=1
    )
    
    # Make predictions and inverse transform
    print("\nEvaluating the model...")
    y_pred_scaled = model.predict(X_test_scaled, verbose=0)
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    # Calculate percentage error
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
    
    print(f"\nModel Performance:")
    print(f"MSE: {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R² Score: {r2:.4f}")
    print(f"MAPE: {mape:.2f}%")
    
    # Additional performance metrics
    print(f"\nDetailed Performance:")
    print(f"Mean Absolute Error: {np.mean(np.abs(y_test - y_pred)):.2f}")
    print(f"Target Mean: {y_test.mean():.2f}")
    print(f"Target Std: {y_test.std():.2f}")
    print(f"Prediction Mean: {y_pred.mean():.2f}")
    print(f"Prediction Std: {y_pred.std():.2f}")
    
    # Plot training history
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.yscale('log')  # Log scale for better visualization
    
    plt.subplot(1, 3, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('Model MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    
    plt.subplot(1, 3, 3)
    plt.scatter(y_test, y_pred, alpha=0.7, s=20)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Car Purchase Amount')
    plt.ylabel('Predicted Car Purchase Amount')
    plt.title(f'Predictions vs Actual (R² = {r2:.4f})')
    
    plt.tight_layout()
    plt.show()
    
    # Plot residuals
    plt.figure(figsize=(12, 5))
    
    residuals = y_test - y_pred
    
    plt.subplot(1, 2, 1)
    plt.scatter(y_pred, residuals, alpha=0.7)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    
    plt.subplot(1, 2, 2)
    plt.hist(residuals, bins=30, alpha=0.7)
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.title('Distribution of Residuals')
    
    plt.tight_layout()
    plt.show()
    
    # Save the model and scalers using the correct Keras 3 format
    try:
        # Save in .keras format (recommended for Keras 3)
        model.save('car_purchase_model.keras')
        print("Model saved as 'car_purchase_model.keras'")
        
        # Save scalers
        joblib.dump(scaler, 'feature_scaler.pkl')
        joblib.dump(y_scaler, 'target_scaler.pkl')
        
        print("\nFiles saved successfully:")
        print("- car_purchase_model.keras (Keras model)")
        print("- feature_scaler.pkl (Feature scaler)")
        print("- target_scaler.pkl (Target scaler)")
        
    except Exception as e:
        print(f"Error saving model: {e}")
        print("Trying alternative save format...")
        try:
            model.save('car_purchase_model.h5')
            print("Model saved as 'car_purchase_model.h5'")
        except Exception as e2:
            print(f"Alternative save also failed: {e2}")
    
    return model, scaler, y_scaler, X.columns.tolist()

def make_prediction(model_path='car_purchase_model.keras', 
                   feature_scaler_path='feature_scaler.pkl',
                   target_scaler_path='target_scaler.pkl'):
    """Function to load model and make predictions"""
    try:
        # Load model and scalers
        model = keras.models.load_model(model_path)
        feature_scaler = joblib.load(feature_scaler_path)
        target_scaler = joblib.load(target_scaler_path)
        
        print("Model and scalers loaded successfully!")
        return model, feature_scaler, target_scaler
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None

if __name__ == "__main__":
    try:
        model, feature_scaler, target_scaler, feature_names = train_model()
        print(f"\nFeature names: {feature_names}")
    except Exception as e:
        print(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
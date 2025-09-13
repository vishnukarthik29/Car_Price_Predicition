# Car Purchase Prediction - ANN Model Deployment Guide

## 📁 Project Structure
```
car_purchase_prediction/
├── car_purchasing.csv          # Your dataset
├── train_model.py             # Training script
├── streamlit_app.py           # Streamlit app
├── requirements.txt           # Dependencies
├── car_purchase_model.h5      # Trained model (generated)
└── scaler.pkl                 # Feature scaler (generated)
```

## 🚀 Quick Start

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Train the Model
```bash
python train_model.py
```
This will:
- Load and preprocess your `car_purchasing.csv` file
- Train an ANN model
- Save the trained model as `car_purchase_model.h5`
- Save the feature scaler as `scaler.pkl`
- Display training metrics and visualizations

### Step 3: Run the Streamlit App
```bash
streamlit run streamlit_app.py
```

## 📊 Model Features

### Input Features:
- **Gender**: 0 (Female) or 1 (Male)
- **Age**: Customer age in years
- **Annual Salary**: Yearly income in USD
- **Credit Card Debt**: Outstanding credit card debt in USD
- **Net Worth**: Total net worth in USD

### Output:
- **Car Purchase Amount**: Predicted amount customer will spend on a car

## 🎯 Model Architecture

The ANN model uses the following architecture:
- **Input Layer**: 5 features
- **Hidden Layer 1**: 64 neurons + ReLU + BatchNorm + Dropout(0.3)
- **Hidden Layer 2**: 32 neurons + ReLU + BatchNorm + Dropout(0.3)
- **Hidden Layer 3**: 16 neurons + ReLU + Dropout(0.2)
- **Output Layer**: 1 neuron (Linear activation for regression)

## 📱 Streamlit App Features

### Single Prediction:
- Interactive sidebar for input parameters
- Real-time prediction with gauge visualization
- Financial analysis metrics
- Feature impact visualization

### Batch Prediction:
- Upload CSV files for multiple predictions
- Download results as CSV
- Preview uploaded data

### Visualizations:
- Gauge chart for prediction amount
- Feature importance bar chart
- Training history plots (in training script)
- Actual vs Predicted scatter plot (in training script)

## 🔧 Customization Options

### Model Parameters:
You can modify the model architecture in `train_model.py`:
```python
# In create_ann_model function
layers.Dense(64, activation='relu'),  # Change number of neurons
layers.Dropout(0.3),                  # Adjust dropout rate
```

### Training Parameters:
```python
# In train_model function
epochs=100,          # Number of training epochs
batch_size=32,       # Batch size
validation_split=0.2 # Validation split ratio
```

### Streamlit App Customization:
- Modify input ranges in sidebar components
- Change color schemes and themes
- Add more visualization charts
- Customize the UI layout

## 📈 Performance Metrics

The model performance is evaluated using:
- **MSE (Mean Squared Error)**: Lower is better
- **RMSE (Root Mean Squared Error)**: In same units as target
- **R² Score**: Higher is better (closer to 1.0)

## 🚨 Troubleshooting

### Common Issues:

1. **Model files not found**:
   - Make sure to run `train_model.py` first
   - Check that `car_purchase_model.h5` and `scaler.pkl` exist

2. **CSV format errors**:
   - Ensure your CSV has the exact column names as shown in the sample
   - Check for missing values and handle appropriately

3. **Memory issues**:
   - Reduce batch size in training
   - Use fewer neurons in hidden layers

4. **Dependencies issues**:
   - Use the provided `requirements.txt`
   - Consider using a virtual environment

## 🌐 Deployment Options

### Local Development:
```bash
streamlit run streamlit_app.py
```

### Streamlit Cloud:
1. Push code to GitHub repository
2. Connect to Streamlit Cloud
3. Deploy directly from repository

### Docker Deployment:
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY . .
RUN pip install -r requirements.txt

EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py"]
```

### Heroku Deployment:
1. Add `setup.sh` and `Procfile`
2. Deploy using Heroku CLI

## 📝 Data Format

Your `car_purchasing.csv` should have these columns:
```csv
customer name,customer e-mail,country,gender,age,annual Salary,credit card debt,net worth,car purchase amount
```

**Note**: The model only uses numeric features (gender, age, annual Salary, credit card debt, net worth) for prediction.

## 🎨 UI Features

- **Responsive Design**: Works on desktop and mobile
- **Interactive Components**: Sliders, number inputs, selectboxes
- **Real-time Updates**: Predictions update as you change inputs
- **Professional Styling**: Clean, modern interface
- **Data Visualization**: Multiple chart types with Plotly

## 📊 Next Steps

1. **Model Improvement**:
   - Collect more data
   - Feature engineering
   - Hyperparameter tuning
   - Try different architectures

2. **App Enhancement**:
   - Add user authentication
   - Store prediction history
   - Add more visualizations
   - Implement A/B testing

3. **Production Deployment**:
   - Add logging and monitoring
   - Implement error handling
   - Add data validation
   - Set up CI/CD pipeline
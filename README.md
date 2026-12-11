Task-02
🌸 Iris Flower Classification Using Machine Learning

📌 Project Overview

This project focuses on building a Machine Learning model to classify Iris flowers into three different species based on their physical measurements.

The model uses the K-Nearest Neighbors (KNN) algorithm to predict the species of an Iris flower using four input features.

This project demonstrates the practical implementation of a supervised Machine Learning classification problem using Python and Scikit-learn.

🎯 Objectives

- Understand the fundamentals of Machine Learning.
- Load and explore the Iris dataset.
- Train a classification model using KNN.
- Evaluate model performance using different metrics.
- Predict the species of a new Iris flower.
- Save the trained model for future use.

🌼 Dataset Information

The project uses the built-in Iris dataset from Scikit-learn.

- Total Samples: 150
- Total Features: 4
- Target Classes: 3

Flower Species

1. Iris Setosa
2. Iris Versicolor
3. Iris Virginica

Input Features

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

🛠️ Technologies & Tools Used

Technology| Purpose
Python| Programming language
NumPy| Numerical operations
Pandas| Data handling
Scikit-learn| Machine Learning
Matplotlib| Data visualization
Seaborn| Confusion matrix visualization
Joblib| Model saving
VS Code| Development environment
Git & GitHub| Version control

🤖 Machine Learning Algorithm

K-Nearest Neighbors (KNN)

- Algorithm: K-Nearest Neighbors
- Number of Neighbors (K): 5
- Problem Type: Supervised Learning
- Task: Multi-class Classification
- Train-Test Split: 80% Training / 20% Testing
- Feature Scaling: StandardScaler
- Model Pipeline: Scikit-learn Pipeline

⚙️ Project Workflow

1. Import the required Python libraries.
2. Load the Iris dataset.
3. Explore the dataset and its features.
4. Separate input features and target labels.
5. Split the dataset into training and testing sets.
6. Apply feature scaling using StandardScaler.
7. Train the KNN classification model.
8. Predict flower species using test data.
9. Evaluate model performance.
10. Generate and save the confusion matrix.
11. Save the trained model using Joblib.
12. Test the model with a new flower sample.

📊 Model Evaluation

The model is evaluated using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix

Test Accuracy: 93.33% (replace with the actual accuracy displayed by your program if different).

Note: Model performance is based on the selected train-test split and may vary with different configurations.

📁 Project Structure

AI_Project_2_Iris_Classification/
│
├── main.py
├── requirements.txt
├── README.md
│
└── outputs/
    ├── confusion_matrix.png
    └── iris_model.pkl

🚀 Installation & Execution

Step 1: Clone the Repository

git clone https://github.com/YOUR_USERNAME/iris-flower-classification-ai.git

Step 2: Open the Project Folder

cd iris-flower-classification-ai

Step 3: Install Required Libraries

pip install -r requirements.txt

Step 4: Run the Project

python main.py

🔍 Sample Prediction

Example input:

[5.1, 3.5, 1.4, 0.2]

Expected predicted species:

Iris Setosa

📈 Output

After successful execution, the project generates:

- Model accuracy and classification report.
- Confusion matrix visualization.
- Saved trained Machine Learning model.
- Sample flower species prediction.

💡 Future Improvements

- Develop an interactive web application using Streamlit.
- Add user-friendly input fields for flower measurements.
- Display prediction results with visualizations.
- Improve model performance through hyperparameter tuning.
- Deploy the application online.

👨‍💻 Developer

Aman Raj

Machine Learning & Python Developer

🏷️ Tags

"Python" "MachineLearning" "ArtificialIntelligence" "KNN" "ScikitLearn" "IrisDataset" "DataScience" "Classification" "GitHub"

---

⭐ If you find this project useful, consider giving the repository a star!

Project developed as part of an Artificial Intelligence project assignment.

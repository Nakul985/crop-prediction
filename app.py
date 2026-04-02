import streamlit as st
import cv2
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Categories (same as training)
categories = ['jute', 'maize', 'rice', 'sugarcane', 'wheat']

IMG_SIZE = 64

def retrain_model():
    DATASET_PATH = r"C:\Users\nakul\Downloads\ML _project\ML\kag2"
    
    X = []
    y = []
    
    # Load original data
    for label, category in enumerate(categories):
        folder_path = os.path.join(DATASET_PATH, category)
        if os.path.exists(folder_path):
            for img_name in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img_flat = img.flatten()
                    X.append(img_flat)
                    y.append(label)
    
    # Load user data
    user_path = "user_uploads"
    if os.path.exists(user_path):
        for filename in os.listdir(user_path):
            if '_' in filename:
                parts = filename.split('_', 1)
                if len(parts) > 1:
                    label_str = parts[0]
                    if label_str in categories:
                        label = categories.index(label_str)
                        img_path = os.path.join(user_path, filename)
                        img = cv2.imread(img_path)
                        if img is not None:
                            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                            img_flat = img.flatten()
                            X.append(img_flat)
                            y.append(label)
    
    if not X:
        st.error("No data available for retraining!")
        return
    
    X = np.array(X)
    y = np.array(y)
    X = X / 255.0
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    new_model = SVC(kernel='linear', probability=True)
    new_model.fit(X_train, y_train)
    
    # Evaluate quickly
    y_pred = new_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.info(f"New model accuracy: {acc:.2f}")
    
    # Save accuracy
    with open("model_accuracy.txt", "w") as f:
        f.write(str(acc))
    
    # Save
    pickle.dump(new_model, open("svm_model.pkl", "wb"))

# Load model
model = pickle.load(open("svm_model.pkl", "rb"))

# Load or calculate accuracy
if os.path.exists("model_accuracy.txt"):
    try:
        with open("model_accuracy.txt", "r") as f:
            model_accuracy = float(f.read().strip())
    except:
        model_accuracy = None
else:
    # Calculate accuracy for existing model
    DATASET_PATH = r"C:\Users\nakul\Downloads\ML _project\ML\kag2"
    X = []
    y = []
    for label, category in enumerate(categories):
        folder_path = os.path.join(DATASET_PATH, category)
        if os.path.exists(folder_path):
            for img_name in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                    img_flat = img.flatten()
                    X.append(img_flat)
                    y.append(label)
    if X:
        X = np.array(X)
        y = np.array(y)
        X = X / 255.0
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        model_accuracy = acc
        with open("model_accuracy.txt", "w") as f:
            f.write(str(acc))
    else:
        model_accuracy = None

# Sidebar navigation
st.sidebar.title("🌾 Crop Classification System")
page = st.sidebar.radio("Navigate to", ["Home", "About", "Prediction"])

if page == "Home":
    st.title("🌾 Welcome to Crop Classification System")
    st.markdown("""
    ## Project Overview
    This is a Machine Learning based Crop Classification System that uses SVM algorithm with HOG feature extraction to classify crop images.
    
    **Supported Crops:** Wheat, Rice, and Maize
    
    The application is built using Streamlit and provides an intuitive interface for crop identification, which can be useful in smart agriculture and automation.
    
    Use the sidebar to navigate to different sections.
    """)
    st.markdown("### 🌱 Smart Agriculture in Action")
    st.info("Upload crop images on the Prediction page to get instant classifications!")

elif page == "About":
    st.title("📖 About the Project")
    st.markdown("""
    ## Machine Learning Workflow
    
    ### 1. Data Collection
    - Collected images of different crops (Wheat, Rice, Maize, etc.)
    - Dataset organized in folders by crop type
    
    ### 2. Feature Extraction
    - Images resized to 64x64 pixels
    - Flattened into feature vectors (raw pixel values)
    - Normalized to [0,1] range

    Vanduuuuuuuuuuuu
    
    ### 3. Model Training
    - Support Vector Machine (SVM) with linear kernel
    - Trained on flattened pixel features
    - Achieved good accuracy on test data
    
    ### 4. Model Evaluation
    - Confusion matrix analysis
    - Classification report with precision, recall, F1-score
    
    ### 5. Deployment
    - Built web application using Streamlit
    - Integrated model for real-time predictions
    
    ## Applications
    - Smart agriculture for automated crop monitoring
    - Precision farming
    - Agricultural automation systems
    
    ## Group Members
    - **Thakor Nakul Shravanbhai** (3087 FA-1)
    - **Vala Vandana Natubhai** (3182 FA-2)
    """)

elif page == "Prediction":
    st.title("🔍 Crop Prediction")
    
    # Upload image
    uploaded_file = st.file_uploader("Upload a crop image (JPG, PNG, JPEG)", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        # Enforce max size 5MB
        uploaded_file.seek(0, os.SEEK_END)
        file_size = uploaded_file.tell()
        uploaded_file.seek(0)
        if file_size > 5 * 1024 * 1024:
            st.error("File too large. Max allowed size is 5 MB.")
            st.stop()

        # Read image bytes
        file_bytes = uploaded_file.read()
        
        # Decode image
        img = cv2.imdecode(np.asarray(bytearray(file_bytes), dtype=np.uint8), 1)
        
        # Show image
        st.image(img, caption="Uploaded Image", width=300)
        
        # Preprocess
        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_flat = img_resized.flatten() / 255.0
        img_features = np.array([img_flat])
        
        # Prediction
        pred = model.predict(img_features)[0]
        predicted_label = categories[pred]

        # Confidence from probabilities (requires probability=True in model)
        confidence = None
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(img_features)[0]
            confidence = np.max(proba)

        # Display result and save if known crop to dataset folder
        target_root = r"C:\Users\nakul\Downloads\ML _project\ML\kag2"
        if predicted_label.lower() in ["wheat", "rice", "maize"]:
            # If low confidence, route to unknown for safety
            if confidence is not None and confidence < 0.70:
                target_folder = os.path.join(target_root, "unknown")
                os.makedirs(target_folder, exist_ok=True)
                filename = f"uncertain_{predicted_label}_{uploaded_file.name}"
                target_path = os.path.join(target_folder, filename)
                with open(target_path, "wb") as f:
                    f.write(file_bytes)
                st.warning(f"Low confidence ({confidence:.2f}) for {predicted_label.upper()}; saved to unknown for review.")
            else:
                target_folder = os.path.join(target_root, predicted_label)
                os.makedirs(target_folder, exist_ok=True)
                filename = f"{predicted_label}_{uploaded_file.name}"
                target_path = os.path.join(target_folder, filename)
                with open(target_path, "wb") as f:
                    f.write(file_bytes)
                st.success(f" **Predicted Crop: {predicted_label.upper()}** - saved to {target_path}")
        else:
            unknown_folder = os.path.join(target_root, "unknown")
            os.makedirs(unknown_folder, exist_ok=True)
            filename = f"unknown_{uploaded_file.name}"
            target_path = os.path.join(unknown_folder, filename)
            with open(target_path, "wb") as f:
                f.write(file_bytes)
            st.error("❌ **Unknown Crop** - saved to unknown folder for review.")

        if confidence is not None:
            st.info(f"Model confidence: {confidence:.2f}")

        if model_accuracy is not None:
            st.info(f"Model accuracy: {model_accuracy:.2f}")
    else:
        st.info("Please upload an image to get a prediction.")
    
    # Retrain Model Section
    st.markdown("---")
    st.subheader("🔄 Retrain Model")
    if st.button("Retrain Model with New Data"):
        with st.spinner("Retraining model... This may take a few minutes."):
            retrain_model()
        st.success("Model retrained successfully! Reload the page to use the updated model.")
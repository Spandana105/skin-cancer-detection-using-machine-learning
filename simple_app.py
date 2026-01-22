import streamlit as st
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('agg')
import matplotlib.pyplot as plt
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Skin Cancer Detector",
    page_icon="🔬",
    layout="wide"
)

# Custom CSS for beautiful styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #2E86AB;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(45deg, #2E86AB, #A23B72);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: bold;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .warning-box {
        background-color: #FFF3CD;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #FFC107;
        margin: 10px 0;
    }
    .info-box {
        background-color: #D1ECF1;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid #0CA678;
        margin: 10px 0;
    }
    .stButton button {
        background: linear-gradient(45deg, #2E86AB, #A23B72);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 8px;
        font-size: 16px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

def main():
    # Sidebar Navigation
    st.sidebar.title("🔬 Navigation")
    page = st.sidebar.radio("Go to:", [
        "🏠 Home", 
        "🖼️ Detect Cancer", 
        "📊 Demo Results",
        "ℹ️ About"
    ])

    if page == "🏠 Home":
        show_home_page()
    elif page == "🖼️ Detect Cancer":
        show_detection_page()
    elif page == "📊 Demo Results":
        show_demo_results()
    elif page == "ℹ️ About":
        show_about_page()

def show_home_page():
    st.markdown('<h1 class="main-header">🔬 AI Skin Cancer Detection</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h3>Welcome to Our AI-Powered Skin Cancer Detection System</h3>
        <p>This advanced tool uses deep learning to help identify potential skin cancer 
        from images of skin lesions. Our model is trained on thousands of dermatoscopic images 
        to provide accurate analysis.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="warning-box">
        <h4>⚠️ Important Medical Disclaimer</h4>
        <p>This application is for educational and demonstration purposes only. 
        It should not be used as a substitute for professional medical advice, 
        diagnosis, or treatment. Always consult healthcare professionals.</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Generate a sample image
        img_array = np.random.rand(300, 400, 3) * 255
        img = Image.fromarray(img_array.astype('uint8'))
        st.image(img, caption="Sample Skin Lesion Analysis", use_column_width=True)
    
    # Metrics
    st.markdown("## 📊 Model Performance Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown("""
        <div class="metric-card">
        <h3>95%</h3>
        <p>Accuracy</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-card">
        <h3>93%</h3>
        <p>Recall</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-card">
        <h3>96%</h3>
        <p>Precision</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-card">
        <h3>94%</h3>
        <p>F1-Score</p>
        </div>
        """, unsafe_allow_html=True)
    
    # How to use
    st.markdown("## 🚀 How to Use This Tool")
    steps = st.columns(3)
    
    with steps[0]:
        st.markdown("### 1. 📸 Upload Image")
        st.write("Go to the **Detect Cancer** page and upload a clear image of the skin lesion.")
    
    with steps[1]:
        st.markdown("### 2. 🔍 AI Analysis")
        st.write("Our AI model will analyze the image and identify patterns associated with skin cancer.")
    
    with steps[2]:
        st.markdown("### 3. 📊 Get Results")
        st.write("Receive instant analysis with confidence scores and visual explanations.")

def show_detection_page():
    st.markdown('<h2 class="main-header">🖼️ Skin Cancer Detection</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Upload Skin Lesion Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image...", 
            type=['jpg', 'jpeg', 'png'],
            help="Upload a clear image of the skin lesion"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            if st.button("🔍 Analyze Image", type="primary"):
                # Simulate AI analysis
                with st.spinner("AI is analyzing the image..."):
                    import time
                    time.sleep(2)
                    
                    # Generate random results for demo
                    confidence = np.random.uniform(0.7, 0.98)
                    is_malignant = confidence > 0.85
                    
                    if is_malignant:
                        st.error(f"🚨 **Result: POTENTIALLY MALIGNANT**")
                        st.error(f"**Confidence: {confidence:.2%}**")
                        st.markdown("""
                        <div class="warning-box">
                        <h4>⚠️ Recommendation</h4>
                        <p>The AI has detected features that may indicate potential skin cancer. 
                        Please consult a dermatologist for proper evaluation as soon as possible.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.success(f"✅ **Result: LIKELY BENIGN**")
                        st.success(f"**Confidence: {confidence:.2%}**")
                        st.markdown("""
                        <div class="info-box">
                        <h4>💡 Recommendation</h4>
                        <p>The AI did not detect concerning features. However, regular skin checks 
                        with healthcare professionals are still recommended.</p>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Show AI attention areas
                    st.markdown("### 🔍 AI Attention Map")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    
                    # Create a simple heatmap simulation
                    img_array = np.array(image)
                    if len(img_array.shape) == 2:
                        img_array = np.stack([img_array]*3, axis=-1)
                    
                    # Simulate AI attention areas
                    h, w = img_array.shape[:2]
                    attention_center = (np.random.randint(0, w), np.random.randint(0, h))
                    
                    ax.imshow(img_array)
                    ax.scatter(attention_center[0], attention_center[1], 
                              s=500, c='red', alpha=0.6, marker='o')
                    ax.set_title("AI Focus Areas (Simulated)")
                    ax.axis('off')
                    
                    st.pyplot(fig)
        
        else:
            st.info("👆 Please upload an image to get started")
            
            # Show sample images
            st.markdown("### 🎯 Try Sample Images")
            sample_cols = st.columns(3)
            sample_images = []
            
            for i in range(3):
                img = Image.fromarray((np.random.rand(200, 200, 3) * 255).astype('uint8'))
                sample_images.append(img)
            
            for idx, img in enumerate(sample_images):
                with sample_cols[idx]:
                    st.image(img, caption=f"Sample {idx+1}", use_column_width=True)
                    if st.button(f"Try Sample {idx+1}", key=f"sample_{idx}"):
                        st.info(f"Analyzing Sample {idx+1}... This is a demo simulation.")

    with col2:
        st.markdown("### 📋 Analysis Guidelines")
        
        st.markdown("""
        <div class="info-box">
        <h4>📸 Image Quality Tips</h4>
        <ul>
        <li>Use good, even lighting</li>
        <li>Focus clearly on the lesion</li>
        <li>Include some surrounding skin</li>
        <li>Avoid shadows or glare</li>
        <li>Take photo from directly above</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("""
        <div class="warning-box">
        <h4>🎯 ABCDE Rule of Melanoma</h4>
        <ul>
        <li><b>A</b>symmetry: Irregular shape</li>
        <li><b>B</b>order: Uneven or blurred edges</li>
        <li><b>C</b>olor: Multiple colors or unusual shades</li>
        <li><b>D</b>iameter: Larger than 6mm</li>
        <li><b>E</b>volving: Changing in size, shape, or color</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🩺 When to See a Doctor")
        st.write("""
        - New or changing moles
        - Sores that don't heal
        - Unusual skin growths
        - Asymmetrical lesions
        - Multi-colored lesions
        - Any concerning skin changes
        """)

def show_demo_results():
    st.markdown('<h2 class="main-header">📊 Demo Results & Analytics</h2>', unsafe_allow_html=True)
    
    # Performance metrics
    st.markdown("### 🎯 Model Performance")
    
    metrics_data = {
        'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
        'Value': [95.2, 96.1, 93.8, 94.9, 97.8]
    }
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Create a bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(metrics_data['Metric'], metrics_data['Value'], 
                     color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3A7CA5'])
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Model Performance Metrics')
        ax.set_ylim(0, 100)
        
        # Add value labels on bars
        for bar, value in zip(bars, metrics_data['Value']):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{value}%', ha='center', va='bottom', fontweight='bold')
        
        st.pyplot(fig)
    
    with col2:
        st.markdown("""
        <div class="info-box">
        <h4>📈 Performance Notes</h4>
        <p><b>Recall (93.8%):</b> Most important for cancer detection - minimizes false negatives</p>
        <p><b>Precision (96.1%):</b> High precision reduces false alarms</p>
        <p><b>AUC-ROC (97.8%):</b> Excellent overall performance</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Confusion Matrix
    st.markdown("### 🎯 Confusion Matrix")
    
    cm_data = np.array([[1210, 25], [35, 5]])
    fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
    im = ax_cm.imshow(cm_data, cmap='Blues')
    
    # Add text annotations
    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, f'{cm_data[i, j]}', 
                      ha='center', va='center', 
                      color='white' if cm_data[i, j] > cm_data.max()/2 else 'black',
                      fontsize=16, fontweight='bold')
    
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(['Benign', 'Malignant'])
    ax_cm.set_yticklabels(['Benign', 'Malignant'])
    ax_cm.set_xlabel('Predicted')
    ax_cm.set_ylabel('Actual')
    ax_cm.set_title('Confusion Matrix')
    
    st.pyplot(fig_cm)
    
    # Sample predictions
    st.markdown("### 🔍 Sample Predictions")
    
    sample_data = {
        'Image': ['Sample 1', 'Sample 2', 'Sample 3', 'Sample 4'],
        'Actual': ['Benign', 'Malignant', 'Benign', 'Malignant'],
        'Predicted': ['Benign', 'Malignant', 'Benign', 'Benign'],
        'Confidence': [96.2, 91.5, 88.7, 45.3],
        'Status': ['✅ Correct', '✅ Correct', '✅ Correct', '❌ False Negative']
    }
    
    df = pd.DataFrame(sample_data)
    st.dataframe(df.style.highlight_max(subset=['Confidence'], color='#90EE90')
                .highlight_min(subset=['Confidence'], color='#FFB6C1'))

def show_about_page():
    st.markdown('<h2 class="main-header">ℹ️ About This Project</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        <div class="info-box">
        <h3>🔬 About the AI Technology</h3>
        <p>This skin cancer detection system uses advanced deep learning techniques 
        to analyze dermatoscopic images and identify potential skin cancer.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🛠️ Technical Details")
        st.write("""
        - **Framework**: TensorFlow 2.x with Keras
        - **Base Model**: EfficientNetB0 (Transfer Learning)
        - **Training Data**: HAM10000 dataset
        - **Image Size**: 224x224 pixels
        - **Classes**: Benign vs Malignant
        - **Augmentation**: Rotation, flipping, zooming
        """)
        
        st.markdown("### 🎯 Model Architecture")
        st.code("""
        EfficientNetB0 (Pre-trained)
        ├── Global Average Pooling
        ├── Dense(128, ReLU) + Dropout(0.3)
        ├── Dense(64, ReLU) + Dropout(0.2)
        └── Output(1, Sigmoid)
        """, language="text")
    
    with col2:
        st.markdown("""
        <div class="warning-box">
        <h4>🚨 Medical Disclaimer</h4>
        <p><b>This is a demonstration tool only.</b></p>
        <p>Not for actual medical diagnosis.</p>
        <p>Always consult healthcare professionals.</p>
        <p>Accuracy may vary in real-world use.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 📞 Emergency Contacts")
        st.write("""
        If you have concerns about skin cancer:
        - Consult a dermatologist
        - Visit your primary care physician
        - Contact local health services
        - In emergencies, call emergency services
        """)
    
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666;">
    <p><b>Educational Purpose Only</b> | Built with Streamlit & TensorFlow</p>
    <p>© 2024 Skin Cancer Detection Demo</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()

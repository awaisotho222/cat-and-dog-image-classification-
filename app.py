import streamlit as st
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
import numpy as np
from PIL import Image
import io

st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
    <style>
    .main {
        background: #0f0f23;
    }
    .stApp {
        background: #0f0f23;
    }
    .upload-container {
        background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin: 2rem 0;
    }
    .result-container {
        background: linear-gradient(145deg, #1a1a2e 0%, #16213e 100%);
        padding: 2rem;
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.1);
        margin: 2rem 0;
        text-align: center;
    }
    .prediction-cat {
        background: linear-gradient(135deg, #ff6b6b 0%, #ff8787 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .prediction-dog {
        background: linear-gradient(135deg, #4ecdc4 0%, #44a3a0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 3rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .confidence-score {
        font-size: 1.5rem;
        color: #a0a0c0;
        margin: 1rem 0;
    }
    h1 {
        background: linear-gradient(135deg, #00d4ff 0%, #7b2ff7 50%, #f107a3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        text-align: center;
        font-size: 3.5rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        filter: drop-shadow(0 0 30px rgba(123, 47, 247, 0.5));
    }
    .subtitle {
        color: #b0b0d0;
        text-align: center;
        font-size: 1.3rem;
        margin-bottom: 2rem;
    }
    .stButton>button {
        background: linear-gradient(135deg, #00d4ff 0%, #7b2ff7 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        font-size: 1.1rem;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
        width: 100%;
        box-shadow: 0 4px 15px rgba(123, 47, 247, 0.4);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(123, 47, 247, 0.6);
    }
    .stProgress > div > div > div {
        background: linear-gradient(135deg, #00d4ff 0%, #7b2ff7 100%);
    }
    </style>
""", unsafe_allow_html=True)

CAT_CLASSES = {
    'tabby', 'tiger_cat', 'Persian_cat', 'Siamese_cat', 'Egyptian_cat',
    'cougar', 'lynx', 'leopard', 'snow_leopard', 'jaguar', 'lion', 'tiger', 'cheetah'
}

DOG_CLASSES = {
    'Afghan_hound', 'African_hunting_dog', 'Airedale', 'American_Staffordshire_terrier',
    'Appenzeller', 'Australian_terrier', 'Bedlington_terrier', 'Bernese_mountain_dog',
    'Black-and-tan_coonhound', 'Blenheim_spaniel', 'Border_collie', 'Border_terrier',
    'Boston_bull', 'Bouvier_des_Flandres', 'Brabancon_griffon', 'Brittany_spaniel',
    'Cardigan', 'Chesapeake_Bay_retriever', 'Chihuahua', 'Dandie_Dinmont',
    'Doberman', 'English_foxhound', 'English_setter', 'English_springer',
    'EntleBucher', 'Eskimo_dog', 'French_bulldog', 'German_shepherd',
    'German_short-haired_pointer', 'Gordon_setter', 'Great_Dane', 'Great_Pyrenees',
    'Greater_Swiss_Mountain_dog', 'Ibizan_hound', 'Irish_setter', 'Irish_terrier',
    'Irish_water_spaniel', 'Irish_wolfhound', 'Italian_greyhound', 'Japanese_spaniel',
    'Kerry_blue_terrier', 'Labrador_retriever', 'Lakeland_terrier', 'Leonberg',
    'Lhasa', 'Maltese_dog', 'Mexican_hairless', 'Newfoundland',
    'Norfolk_terrier', 'Norwegian_elkhound', 'Norwich_terrier', 'Old_English_sheepdog',
    'Pekinese', 'Pembroke', 'Pomeranian', 'Rhodesian_ridgeback',
    'Rottweiler', 'Saint_Bernard', 'Saluki', 'Samoyed',
    'Scotch_terrier', 'Scottish_deerhound', 'Sealyham_terrier', 'Shetland_sheepdog',
    'Shih-Tzu', 'Siberian_husky', 'Staffordshire_bullterrier', 'Sussex_spaniel',
    'Tibetan_mastiff', 'Tibetan_terrier', 'Walker_hound', 'Weimaraner',
    'Welsh_springer_spaniel', 'West_Highland_white_terrier', 'Yorkshire_terrier',
    'affenpinscher', 'basenji', 'basset', 'beagle', 'bloodhound', 'bluetick',
    'borzoi', 'boxer', 'briard', 'bull_mastiff', 'cairn', 'chow',
    'clumber', 'cocker_spaniel', 'collie', 'curly-coated_retriever', 'dhole',
    'dingo', 'flat-coated_retriever', 'giant_schnauzer', 'golden_retriever',
    'groenendael', 'keeshond', 'kelpie', 'komondor', 'kuvasz', 'malamute',
    'malinois', 'miniature_pinscher', 'miniature_poodle', 'miniature_schnauzer',
    'otterhound', 'papillon', 'pug', 'redbone', 'rhodesian_ridgeback',
    'schipperke', 'silky_terrier', 'soft-coated_wheaten_terrier', 'standard_poodle',
    'standard_schnauzer', 'toy_poodle', 'toy_terrier', 'vizsla', 'whippet',
    'wire-haired_fox_terrier'
}

@st.cache_resource
def load_model():
    model = MobileNetV2(weights='imagenet', include_top=True)
    return model

def process_image(image):
    image = image.convert('RGB')
    image = image.resize((224, 224))
    img_array = np.array(image)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

def predict_image(model, image):
    processed_image = process_image(image)
    predictions = model.predict(processed_image, verbose=0)
    
    cat_indices = list(range(281, 294))
    dog_indices = list(range(151, 269))
    
    cat_score = sum(predictions[0][i] for i in cat_indices)
    dog_score = sum(predictions[0][i] for i in dog_indices)
    
    total_score = cat_score + dog_score
    
    if total_score == 0:
        top_idx = np.argmax(predictions[0])
        return "Dog", 50.0
    
    if cat_score > dog_score:
        confidence_pct = (cat_score / total_score) * 100
        return "Cat", min(confidence_pct, 99.9)
    else:
        confidence_pct = (dog_score / total_score) * 100
        return "Dog", min(confidence_pct, 99.9)

st.markdown("<h1>AI Vision Pet Detector</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Powered by Deep Learning • Instant Classification • Cat or Dog Recognition</p>", unsafe_allow_html=True)

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.markdown("<div class='upload-container'>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose an image...",
        type=['jpg', 'jpeg', 'png'],
        help="Upload a clear image of a cat or dog for best results"
    )
    
    st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col_img1, col_img2, col_img3 = st.columns([1, 2, 1])
    
    with col_img2:
        st.image(image, caption="Uploaded Image", use_container_width=True)
    
    with st.spinner('🔍 Analyzing image...'):
        try:
            model = load_model()
            label, confidence = predict_image(model, image)
            
            col_res1, col_res2, col_res3 = st.columns([1, 2, 1])
            
            with col_res2:
                st.markdown("<div class='result-container'>", unsafe_allow_html=True)
                
                if label == "Cat":
                    st.markdown(f"<div class='prediction-cat'>🐱 {label}!</div>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<div class='prediction-dog'>🐶 {label}!</div>", unsafe_allow_html=True)
                
                st.markdown(f"<div class='confidence-score'>Confidence: {confidence:.1f}%</div>", unsafe_allow_html=True)
                
                st.progress(float(confidence / 100))
                
                st.markdown("</div>", unsafe_allow_html=True)
                
        except Exception as e:
            st.error(f"An error occurred during prediction: {str(e)}")

else:
    col_info1, col_info2, col_info3 = st.columns([1, 2, 1])
    with col_info2:
        st.markdown("<div class='result-container'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color: #00d4ff; margin-bottom: 1.5rem;'>📸 How to Use</h3>", unsafe_allow_html=True)
        st.markdown("""
        <div style='color: #b0b0d0; line-height: 1.8;'>
        <p>1. Click the <strong style='color: #00d4ff;'>Browse files</strong> button above</p>
        <p>2. Select a clear image of a cat or dog</p>
        <p>3. Wait for the AI to analyze your image</p>
        <p>4. See the prediction with confidence score!</p>
        <br>
        <p style='color: #7b2ff7;'><strong>Supported formats:</strong> JPG, JPEG, PNG</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)
col_footer1, col_footer2, col_footer3 = st.columns([1, 2, 1])
with col_footer2:
    st.markdown("""
    <div style='text-align: center; color: #7b7b9b; padding: 1rem;'>
        <p style='font-size: 0.9rem;'>⚡ Powered by TensorFlow & MobileNetV2</p>
        <p style='font-size: 0.8rem; color: #5a5a7a;'>Deep Learning • Image Classification • Real-time Inference</p>
    </div>
    """, unsafe_allow_html=True)

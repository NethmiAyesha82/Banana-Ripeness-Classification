import numpy as np 
import streamlit as st 
import tensorflow as tf 
 
st.set_page_config( 
    page_title="Banana Ripeness Classifier", 
    page_icon="🍌", 
    layout="wide", 
    initial_sidebar_state="collapsed" 
) 
 
st.markdown(""" 
<style> 
    .stApp { 
        background: linear-gradient(135deg, #fffdf5 0%, #f5f7ef 100%); 
    } 
 
    header, footer { 
        visibility: hidden; 
    } 
 
    .block-container { 
        max-width: 950px; 
        padding: 0.3rem 1rem 0.2rem 1.0rem; 
    } 
 
    .title { 
        text-align: center; 
        font-size: 1.8rem; 
        font-weight: 800; 
        color: #303a20; 
        margin: 0; 
        line-height: 1.1; 
    } 
 
    .subtitle { 
        text-align: center; 
        color: #747b68; 
        font-size: 0.8rem; 
        margin: 0 0 0.4rem 0; 
    } 
 
    .upload-title { 
        color: #3f482f; 
        font-size: 0.85rem; 
        font-weight: 700; 
        margin-bottom: 0.15rem; 
    } 
 
    .prediction-title { 
        color: #8a907f; 
        font-size: 0.62rem; 
        font-weight: 700; 
        letter-spacing: 1.2px; 
        text-transform: uppercase; 
        margin-bottom: 0.1rem; 
    } 
 
    .prediction-value { 
        color: #303a20; 
        font-size: 1.4rem; 
        font-weight: 800; 
        margin-bottom: 0.2rem; 
        line-height: 1.1; 
    } 
 
    .confidence-badge { 
        display: inline-block; 
        background: #edf3da; 
        color: #5b6d2f; 
        padding: 0.25rem 0.6rem; 
        border-radius: 20px; 
        font-size: 0.72rem; 
        font-weight: 700; 
    } 
 
    .section-title { 
        color: #354025; 
        font-size: 0.95rem; 
        font-weight: 800; 
        margin: 0.25rem 0 0 0; 
    } 
 
    .section-subtitle { 
        color: #8a907f; 
        font-size: 0.68rem; 
        margin: 0 0 0.15rem 0; 
    } 
 
    .probability-title { 
        color: #354025; 
        font-size: 0.75rem; 
        font-weight: 700; 
        margin: 0; 
        padding-top: 0rem; 
    } 
 
    .probability-value { 
        color: #596b2d; 
        font-size: 0.75rem; 
        font-weight: 800; 
        text-align: right; 
        margin: 0; 
    } 
 
    .top-badge { 
        background: #edf3da; 
        color: #5b6d2f; 
        padding: 0.08rem 0.3rem; 
        border-radius: 6px; 
        font-size: 0.5rem; 
        font-weight: 800; 
        margin-left: 0.2rem; 
    } 
 
    [data-testid="stFileUploader"] { 
        background: white; 
        border-radius: 10px; 
        padding: 0.1rem; 
        margin-bottom: 0.1rem; 
    } 
 
    [data-testid="stImage"] { 
        border-radius: 12px; 
        overflow: hidden; 
    } 
 
    [data-testid="stImage"] img { 
        max-height: 150px; 
        object-fit: contain; 
    } 
 
    div[data-testid="stProgress"] { 
        margin-top: -0.45rem; 
        margin-bottom: -0.05rem; 
    } 
 
    div[data-testid="stHorizontalBlock"] { 
        gap: 0.6rem; 
    } 
 
    .footer { 
        text-align: center; 
        color: #9a9f91; 
        font-size: 0.62rem; 
        margin-top: 0.2rem; 
        padding-bottom: 0; 
    } 
</style> 
""", unsafe_allow_html=True) 
 
 
# HEADER 
 
st.markdown( 
    '<div class="title">🍌 Banana Ripeness</div>', 
    unsafe_allow_html=True 
) 
 
st.markdown( 
    '<div class="subtitle">Banana Ripeness Classification</div>', 
    unsafe_allow_html=True 
) 
 
 
# MODEL 
 
model_path = "banana_ripeness_model.keras" 
 
class_names = [ 
    "not_banana", 
    "overripe", 
    "ripe", 
    "rotten", 
    "unripe" 
] 
 
@st.cache_resource 
def load_model(): 
    return tf.keras.models.load_model(model_path) 
 
model = load_model() 
 
 
# UPLOAD 
 
st.markdown( 
    '<div class="upload-title">📤 Upload a banana image</div>', 
    unsafe_allow_html=True 
) 
 
uploaded_file = st.file_uploader( 
    "Choose an image", 
    type=["jpg", "jpeg", "png"], 
    label_visibility="collapsed" 
) 
 
 
# PREDICTION 
 
if uploaded_file is not None: 
 
    image = tf.keras.utils.load_img( 
        uploaded_file, 
        target_size=(224, 224) 
    ) 
 
    image_array = tf.keras.utils.img_to_array(image) 
 
    image_array = np.expand_dims( 
        image_array, 
        axis=0 
    ) 
 
    image_array = tf.keras.applications.mobilenet_v2.preprocess_input( 
        image_array 
    ) 
 
    predictions = model.predict( 
        image_array, 
        verbose=0 
    ) 
 
    predicted_index = np.argmax(predictions[0]) 
 
    predicted_class = class_names[predicted_index] 
 
    confidence = float( 
        predictions[0][predicted_index] * 100 
    ) 
 
 
    # IMAGE + PREDICTION 
 
    col1, col2 = st.columns( 
        [1, 1], 
        gap="medium" 
    ) 
 
    with col1: 
        st.image( 
            uploaded_file, 
            caption="Uploaded Image", 
            width=200 
        ) 
 
    with col2: 
 
        if predicted_class == "not_banana": 
 
            st.markdown( 
                '<div class="prediction-title">Prediction</div>', 
                unsafe_allow_html=True 
            ) 
 
            st.markdown( 
                '<div class="prediction-value">❌ Not a Banana</div>', 
                unsafe_allow_html=True 
            ) 
 
        else: 
 
            st.markdown( 
                '<div class="prediction-title">Ripeness Level</div>', 
                unsafe_allow_html=True 
            ) 
 
            st.markdown( 
                f'<div class="prediction-value">🍌 {predicted_class.capitalize()}</div>', 
                unsafe_allow_html=True 
            ) 
 
        st.markdown( 
            f'<span class="confidence-badge">Confidence: {confidence:.2f}%</span>', 
            unsafe_allow_html=True 
        ) 
 
 
    # PROBABILITIES 
 
    if predicted_class != "not_banana": 
 
        st.markdown( 
            '<div class="section-title">📊 Prediction Probabilities</div>', 
            unsafe_allow_html=True 
        ) 
 
        st.markdown( 
            '<div class="section-subtitle">Probability distribution across ripeness categories</div>', 
            unsafe_allow_html=True 
        ) 
 
        probability_data = [] 
 
        for i, class_name in enumerate(class_names): 
 
            if class_name != "not_banana": 
 
                probability = float( 
                    predictions[0][i] * 100 
                ) 
 
                probability_data.append( 
                    (class_name, probability) 
                ) 
 
        probability_data.sort( 
            key=lambda x: x[1], 
            reverse=True 
        ) 
 
 
        # COMPACT PROBABILITY DISPLAY 
 
        for index, (class_name, probability) in enumerate( 
            probability_data 
        ): 
 
            col_name, col_value = st.columns([3, 1]) 
 
            with col_name: 
 
                if index == 0: 
                    st.markdown( 
                        f""" 
                        <div class="probability-title"> 
                            {class_name.capitalize()} 
                            <span class="top-badge">TOP RESULT</span> 
                        </div> 
                        """, 
                        unsafe_allow_html=True 
                    ) 
 
                else: 
                    st.markdown( 
                        f""" 
                        <div class="probability-title"> 
                            {class_name.capitalize()} 
                        </div> 
                        """, 
                        unsafe_allow_html=True 
                    ) 
 
            with col_value: 
                st.markdown( 
                    f""" 
                    <div class="probability-value"> 
                        {probability:.2f}% 
                    </div> 
                    """, 
                    unsafe_allow_html=True 
                ) 
 
            st.progress( 
                min(max(probability / 100, 0.0), 1.0) 
            ) 
 
    else: 
        st.error( 
            "❌ This image does not appear to be a banana." 
        ) 
 
 
# FOOTER 
 
st.markdown( 
    '<div class="footer">Banana Ripeness Classification System</div>', 
    unsafe_allow_html=True 
)
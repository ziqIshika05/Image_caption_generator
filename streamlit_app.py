import streamlit as st
import torch
import numpy as np
import pickle
import os
from torchvision import transforms
from PIL import Image
import io
from build_vocab import Vocabulary
from model import EncoderCNN, DecoderRNN

# Page configuration
st.set_page_config(
    page_title="Image Caption Generator",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful UI
st.markdown("""
<style>
    .main-header {  
        font-size: 3rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 3rem;
    }
    
    .upload-section {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    .result-section {
        background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-top: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
    }
    
    .caption-text {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        text-align: center;
        padding: 1rem;
        background: white;
        border-radius: 10px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        margin: 1rem 0;
    }
    
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 25px;
        font-size: 1.1rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(102, 126, 234, 0.6);
    }
    
    .image-container {
        text-align: center;
        margin: 2rem 0;
    }
    
    .uploaded-image {
        max-width: 100%;
        max-height: 400px;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .sidebar-content {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
    }
    
    .info-box {
        background: rgba(255,255,255,0.1);
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    """Load the trained model and vocabulary"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Model parameters (same as in sample.py)
    embed_size = 256
    hidden_size = 512
    num_layers = 1
    
    # Load vocabulary
    with open('data/vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)
    
    # Build models
    encoder = EncoderCNN(embed_size).eval()
    decoder = DecoderRNN(embed_size, hidden_size, len(vocab), num_layers)
    encoder = encoder.to(device)
    decoder = decoder.to(device)
    
    # Load trained model parameters
    encoder.load_state_dict(torch.load('models/encoder-5-3000.pkl', map_location=device))
    decoder.load_state_dict(torch.load('models/decoder-5-3000.pkl', map_location=device))
    
    return encoder, decoder, vocab, device

def load_image(image, transform=None):
    """Load and preprocess image"""
    # Ensure image is PIL Image and convert to RGB
    if not isinstance(image, Image.Image):
        image = Image.open(io.BytesIO(image)).convert('RGB')
    else:
        image = image.convert('RGB')
    
    image = image.resize([224, 224], Image.LANCZOS)
    
    if transform is not None:
        image = transform(image).unsqueeze(0)
    
    return image

def generate_caption(uploaded_file, encoder, decoder, vocab, device):
    """Generate caption for the given image"""
    # Image preprocessing
    transform = transforms.Compose([
        transforms.ToTensor(), 
        transforms.Normalize((0.485, 0.456, 0.406), 
                             (0.229, 0.224, 0.225))
    ])
    
    # Reset file pointer to beginning and read the uploaded file as bytes
    uploaded_file.seek(0)
    image_bytes = uploaded_file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    # Prepare image
    image_tensor = load_image(image, transform)
    image_tensor = image_tensor.to(device)
    
    # Generate caption
    with torch.no_grad():
        feature = encoder(image_tensor)
        sampled_ids = decoder.sample(feature)
        sampled_ids = sampled_ids[0].cpu().numpy()
    
    # Convert word_ids to words
    sampled_caption = []
    for word_id in sampled_ids:
        word = vocab.idx2word[word_id]
        sampled_caption.append(word)
        if word == '<end>':
            break
    
    # Remove special tokens and join words
    caption = ' '.join(sampled_caption)
    caption = caption.replace('<start>', '').replace('<end>', '').strip()
    
    return caption

def main():
    # Header
    st.markdown('<h1 class="main-header">🖼️Image Caption Generator</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload an image and let us describe what it sees</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        # st.markdown('<div class="sidebar-content">', unsafe_allow_html=True)
        st.markdown("### 🚀 How to Use")
        st.markdown("""
        1. **Upload Image**: Click 'Browse files' to select an image
        2. **Generate Caption**: Click the 'Generate Caption' button
        3. **View Result**: See the generated description below
        """)
        
        st.markdown("### 📊 Model Info")
        st.markdown("""
        - **Architecture**: ResNet-152 + LSTM
        - **Training**: COCO Dataset
        - **Features**: 
          - Image understanding
          - Neural Networks
          - CNN & LSTM 
          - Real-time processing
        """)
        
        st.markdown("### 💡 Tips")
        st.markdown("""
        - Use clear, well-lit images
        - Images with single objects work best
        - Supported formats: JPG, PNG, JPEG
        - Max file size: 200MB
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown('<div class="upload-section">', unsafe_allow_html=True)
        st.markdown("### 📤 Upload Your Image")
        
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg'],
            help="Upload an image to generate a caption"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            uploaded_file.seek(0)  # Reset file pointer
            image = Image.open(uploaded_file)
            st.markdown('<div class="image-container">', unsafe_allow_html=True)
            st.image(image, caption="Uploaded Image", use_container_width=True, output_format="PNG")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown('<div class="result-section">', unsafe_allow_html=True)
        st.markdown("### 🎯 Generated Caption")
        
        if uploaded_file is not None:
            if st.button("🚀 Generate Caption", type="primary", use_container_width=True):
                with st.spinner("🤖 AI is analyzing your image..."):
                    try:
                        # Load model
                        encoder, decoder, vocab, device = load_model()
                        
                        # Generate caption
                        caption = generate_caption(uploaded_file, encoder, decoder, vocab, device)
                        
                        # Display result
                        st.markdown(f'<div class="caption-text">"{caption}"</div>', unsafe_allow_html=True)
                        
                        # Success message
                        st.success("✅ Caption generated successfully!")
                        
                    except Exception as e:
                        st.error(f"❌ Error generating caption: {str(e)}")
                        st.info("Please make sure all model files are present and try again.")
        else:
            st.info("👆 Please upload an image first to generate a caption")
            st.markdown("### Sample Captions")
            st.markdown("""
            - *"A person riding a bicycle down a street"*
            - *"A group of people sitting around a table"*
            - *"A dog playing in a park with a ball"*
            - *"A beautiful sunset over the ocean"*
            """)
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    # st.markdown(
    #     """
    #     <div style='text-align: center; color: #666; padding: 2rem;'>
    #         <p>🤖 Powered by | Built with ❤️ for AI enthusiasts</p>
    #     </div>
    #     """, 
    #     unsafe_allow_html=True
    # )

if __name__ == "__main__":
    main()

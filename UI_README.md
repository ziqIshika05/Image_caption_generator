# 🖼️ AI Image Captioning - Streamlit UI

A beautiful, modern web interface for your image captioning model built with Streamlit.

## ✨ Features

- **Beautiful UI**: Modern, responsive design with gradient backgrounds and smooth animations
- **Easy Upload**: Drag-and-drop image upload with preview
- **Real-time Processing**: Generate captions instantly with loading indicators
- **Mobile Friendly**: Responsive design that works on all devices
- **Error Handling**: Graceful error handling with helpful messages
- **Model Caching**: Efficient model loading with Streamlit caching

## 🚀 Quick Start

### Option 1: Using the Launcher Script (Recommended)
```bash
# Windows
run_ui.bat

# Linux/Mac
python run_ui.py
```

### Option 2: Direct Streamlit Command
```bash
streamlit run streamlit_app.py
```

## 📋 Prerequisites

Make sure you have all the required files in your directory:
- `models/encoder-5-3000.pkl` - Trained encoder model
- `models/decoder-5-3000.pkl` - Trained decoder model  
- `data/vocab.pkl` - Vocabulary file
- `model.py` - Model architecture
- `build_vocab.py` - Vocabulary builder

## 🔧 Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Model Files**:
   Ensure all model files are present in the correct directories.

3. **Run the App**:
   ```bash
   python run_ui.py
   ```

## 🎯 How to Use

1. **Upload Image**: Click "Browse files" or drag and drop an image
2. **Generate Caption**: Click the "Generate Caption" button
3. **View Result**: See the AI-generated description below

## 🎨 UI Components

### Main Interface
- **Header**: Eye-catching title with gradient text
- **Upload Section**: Image upload with preview
- **Result Section**: Caption display with beautiful styling
- **Sidebar**: Instructions, model info, and tips

### Styling Features
- Gradient backgrounds and buttons
- Smooth hover animations
- Responsive grid layout
- Custom CSS for modern look
- Loading spinners and progress indicators

## 🔧 Customization

### Changing Colors
Edit the CSS in `streamlit_app.py` to customize:
- Header gradient: `background: linear-gradient(90deg, #667eea 0%, #764ba2 100%)`
- Button colors: Modify `.stButton > button` styles
- Background gradients: Update `.upload-section` and `.result-section`

### Adding Features
- **Batch Processing**: Upload multiple images at once
- **Caption History**: Save previous captions
- **Export Options**: Download captions as text/JSON
- **Model Comparison**: Test different model versions

## 🐛 Troubleshooting

### Common Issues

1. **Model Loading Error**:
   - Check if all model files exist
   - Verify file paths are correct
   - Ensure PyTorch is installed

2. **Memory Issues**:
   - Close other applications
   - Use CPU instead of GPU if needed
   - Reduce image size before upload

3. **Streamlit Not Starting**:
   - Check if port 8501 is available
   - Try: `streamlit run streamlit_app.py --server.port 8502`

### Performance Tips

- **First Load**: May take 10-30 seconds to load the model
- **Subsequent Uses**: Much faster due to caching
- **Image Size**: Larger images take longer to process
- **GPU**: Use GPU if available for faster processing

## 📱 Mobile Usage

The UI is fully responsive and works great on mobile devices:
- Touch-friendly upload interface
- Optimized layout for small screens
- Swipe gestures supported

## 🔒 Security Notes

- Images are processed locally (not uploaded to external servers)
- No data is stored permanently
- Model files should be kept secure

## 🎉 Enjoy!

Your image captioning model now has a beautiful, professional web interface! 

For questions or issues, check the troubleshooting section above or refer to the original model documentation.

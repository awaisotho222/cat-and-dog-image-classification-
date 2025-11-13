# AI Vision Pet Detector

## Overview

This is a web-based image classification application that distinguishes between cats and dogs using deep learning. The application leverages a pre-trained MobileNetV2 model and provides an interactive user interface built with Streamlit. Users can upload images and receive real-time predictions with confidence scores.

**Recent Updates (November 13, 2025)**:
- Redesigned with modern dark theme UI
- Updated main heading to "AI Vision Pet Detector"
- Fixed file upload 403 errors by configuring CORS and XSRF settings
- Added robust error handling for ImageNet class index downloads
- Implemented fallback prediction mechanism using raw ImageNet indices

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web framework for rapid UI development
- **Design Pattern**: Single-page application with real-time interactivity
- **Styling**: Custom CSS with gradient backgrounds and card-based layouts
- **User Flow**: Simple upload → process → display results workflow

**Design Decision**: Streamlit was chosen for its simplicity and ability to create interactive data applications with minimal code. The framework handles state management and re-rendering automatically, making it ideal for prototyping and deploying ML applications quickly.

### Machine Learning Architecture
- **Model**: MobileNetV2 pre-trained on ImageNet
- **Framework**: TensorFlow/Keras
- **Preprocessing**: MobileNetV2-specific preprocessing pipeline
- **Inference**: On-demand prediction triggered by image upload

**Design Decision**: MobileNetV2 provides a good balance between accuracy and computational efficiency. It's a lightweight model suitable for web deployment without requiring specialized hardware. The pre-trained ImageNet weights enable transfer learning capabilities for cat/dog classification.

**Trade-offs**:
- Pros: Fast inference, low memory footprint, no custom training required
- Cons: May not be as accurate as larger models like ResNet or EfficientNet for specific cat/dog classification tasks

### Image Processing Pipeline
- **Input Handling**: PIL (Python Imaging Library) for image manipulation
- **Format Support**: Standard image formats (JPEG, PNG, etc.)
- **Preprocessing**: Resize and normalize images to match model input requirements

**Design Decision**: PIL provides robust image handling capabilities and integrates seamlessly with NumPy arrays, which are required for TensorFlow input tensors.

### Application Structure
- **Entry Point**: `app.py` - Main Streamlit application
- **Utility**: `main.py` - Placeholder for additional functionality (currently minimal)

**Architecture Pattern**: Monolithic application structure where all functionality is contained within a single file. This approach is suitable for small-scale applications but may require refactoring for scalability.

## External Dependencies

### Core Frameworks
- **Streamlit**: Web application framework for creating interactive ML interfaces
- **TensorFlow/Keras**: Deep learning framework for model loading and inference
- **Purpose**: Streamlit handles the UI layer while TensorFlow manages the ML pipeline

### Machine Learning Components
- **MobileNetV2**: Pre-trained convolutional neural network from Keras Applications
- **ImageNet Weights**: Pre-trained weights for transfer learning
- **Decode Predictions**: Utility function to interpret model outputs

### Image Processing
- **PIL (Pillow)**: Image manipulation and format conversion
- **NumPy**: Array operations for image preprocessing and tensor manipulation

### UI/UX Libraries
- **Custom CSS**: Embedded styling for dark theme with gradient text effects
- **Color Scheme**: Dark navy background (#0f0f23) with dark gradient containers (#1a1a2e to #16213e)
- **Accent Colors**: Cyan-to-purple-to-pink gradient for headings, red gradient for cat predictions, teal gradient for dog predictions
- **Visual Effects**: Glow effects, smooth transitions, and drop shadows for modern aesthetic

**Integration Notes**: All dependencies are Python-based and can be installed via pip. No external APIs or cloud services are currently integrated, making the application fully self-contained and runnable locally.
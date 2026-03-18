#!/bin/bash

# Exit immediately if a pipeline, a list, or a compound command exits with a non-zero status
set -e

echo "🎾 Starting Padel Analytics Setup..."

# 1. Setup Virtual Environment and install dependencies
echo "🐍 Setting up Python 3.12 Virtual Environment..."
rm -rf venv  # Delete the old python 3.9 venv
python3.12 -m venv venv
source venv/bin/activate

echo "📦 Installing Python dependencies..."
pip install -U pip
pip install -r requirements.txt
pip install gdown # Needed to automate Google Drive downloads

# 2. Create necessary directories
echo "📁 Creating directory structure..."
mkdir -p weights/players_detection
mkdir -p weights/players_keypoints_detection
mkdir -p weights/ball_detection
mkdir -p weights/court_keypoints_detection
mkdir -p examples/videos
mkdir -p cache
mkdir -p history

# 3. Download a Sample Video
if [ ! -f "examples/videos/rally.mp4" ]; then
    echo "🎥 Downloading Sample Padel Video..."
    # We download a sample video so the system has something to analyze out of the box
    curl -L -o examples/videos/rally.mp4 "https://static.videezy.com/system/resources/previews/000/043/164/original/Padel_Tennis.mp4" 
else
    echo "🎥 Sample Padel Video already exists. Skipping download!"
fi

# 4. Download Model Weights
if [ ! -f "weights/players_detection/yolov8m.pt" ]; then
    echo "🤖 Attempting to download Model Weights from Google Drive..."
    echo "Warning: Google Drive folder downloads via command line can sometimes fail due to rate limits or permission UI blocks."
    
    # Download the Google Drive Folder using gdown
    # The folder ID is extracted from the url: 1joO7w1Am7B418SIqGBq90YipQl81FMzh
    gdown --folder 1joO7w1Am7B418SIqGBq90YipQl81FMzh -O weights_downloaded || true
    
    # Check if the download succeeded and attempt to move the weights
    if [ -d "weights_downloaded" ]; then
        echo "✅ Download successful. Organizing weights..."
        
        # We copy everything over. You may still need to verify they map exactly to config.py paths 
        # if the Google Drive folder structure differs from the local expectations.
        cp -r weights_downloaded/* weights/ 2>/dev/null || true
        
        echo "🧹 Cleaning up temp download folder..."
        rm -rf weights_downloaded
    else
        echo "❌ Automated weights download failed (likely due to Google Drive blocking CLI downloads)."
        echo "👉 PLEASE MANUALLY DOWNLOAD WEIGHTS HERE: https://drive.google.com/drive/folders/1joO7w1Am7B418SIqGBq90YipQl81FMzh"
        echo "👉 Place them inside the newly created 'weights/' directory."
    fi
else
    echo "🤖 Model Weights already detected in the weights/ folder. Skipping GDrive download!"
fi

echo ""
echo "🎉 Setup Complete!"
echo "To test the platform, run:"
echo "    streamlit run app.py"

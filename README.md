# api

A script for image segmentation using the Segment Anything Model v2 (SAM2), leveraging deep learning for detecting and visualizing significant structures within images.

## Overview

This project uses a pretrained SAM2 image segmentation model developed by Facebook to generate segmentation masks for images. It performs image loading, segmentation mask prediction, filtering by mask area, and annotation with colored overlays. The annotated results, including individual masks and images with overlays, are visualized using matplotlib.

## Features

- Load and preprocess RGB images for segmentation.
- Utilize SAM2 pretrained models for high-quality image segmentation.
- Filter segmentation masks based on size thresholds to detect large structures.
- Annotate images with segmentation masks and bounding boxes.
- Custom color overlay application for selected segments on images.
- Visualization of original images, individual segmentation masks, and annotated images with overlays.

## Tech Stack

- Python 3
- PyTorch (CUDA for acceleration)
- NumPy
- PIL (Python Imaging Library)
- Matplotlib (for visualization)
- Supervision (sv) - for detections and mask annotation handling
- `sam2` - Facebook's SAM2 segment anything predictor library

## Folder Structure

- `app.py` — Main script that loads an input image, applies the SAM2 segmentation model, filters and annotates segmentation masks, and visualizes results.
- `requirements.txt` — Python dependencies required to run the project.
- `myenv/Lib/site-packages/` — Virtual environment installed packages (not part of the core project source).

## Setup

1. Clone the repository.
2. Install Python 3.10 or higher (ensure CUDA-enabled GPU available for acceleration).
3. Create and activate a Python virtual environment:
   ```bash
   python -m venv myenv
   source myenv/bin/activate  # On Windows: myenv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Prepare your input image and update the path in `app.py` accordingly (`uploaded_image_path` variable).

## Usage

Run the main application script to perform image segmentation and visualization:

```bash
python app.py
```

The script will:

- Load the configured input image.
- Use the pretrained SAM2 model ('facebook/sam2-hiera-tiny') to predict segmentation masks.
- Filter and extract large mask structures.
- Annotate and overlay selected masks with custom colors.
- Display original image, individual mask visualizations, and the annotated image with overlays using matplotlib plots.

## Status

This project is under active development.
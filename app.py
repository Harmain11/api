import torch
import numpy as np
from PIL import Image
from sam2.sam2_image_predictor import SAM2ImagePredictor
import supervision as sv
import matplotlib.pyplot as plt

# Step 1: Load and Preprocess the Image
uploaded_image_path = "image_870x_64c115824a516.jpg"  # Replace with your image file path

# Open the image and convert to numpy array
opened_image = np.array(Image.open(uploaded_image_path).convert("RGB"))

# Step 2: Generate Segmentation Mask using SAM2
# Initialize the SAM2 predictor (using a pre-trained model)
predictor = SAM2ImagePredictor.from_pretrained('facebook/sam2-hiera-tiny')

# Set the image for segmentation prediction
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    predictor.set_image(opened_image)  # Set the input image
    masks, _, _ = predictor.predict()  # Generate masks

# Convert masks to a detections object for easier manipulation
detections = sv.Detections.from_sam(sam_result=masks)

# Step 3: Filter Indices Based on Mask Area (Optional: For specific structures)
# Here we use an arbitrary size threshold to filter for larger structures (adjust based on your needs)
large_structure_indices = [
    i for i, mask in enumerate(detections.mask)
    if np.sum(mask) > 500  # Adjust the threshold for the mask size (e.g., large structures like power lines)
]

# Extract bounding boxes and masks for the filtered structures
large_structure_xyxy = detections.xyxy[large_structure_indices]
large_structure_masks = np.stack([detections.mask[i] for i in large_structure_indices], axis=0)

# Create a new `Detections` object for the large structures
large_structure_detections = sv.Detections(
    xyxy=large_structure_xyxy,
    mask=large_structure_masks
)

# Step 4: Annotate the Image with Segmentation Masks
mask_annotator = sv.MaskAnnotator(color_lookup=sv.ColorLookup.INDEX)
annotated_image = opened_image.copy()
annotated_image = mask_annotator.annotate(annotated_image, detections=large_structure_detections)

# Step 5: Visualize the Segmentation Masks
for i, mask in enumerate(detections.mask):
    plt.figure(figsize=(6, 6))
    plt.imshow(mask, cmap="gray")  # Display the segmentation mask as grayscale
    plt.title(f"Segmentation {i + 1}")  # Label the segment
    plt.axis("off")  # Hide the axis for a cleaner view
    plt.show()

# Step 6: Apply Custom Color Overlays for Specific Segments (Optional)
selected_indices = [0, 2, 3]  # Indices for specific segments of interest (e.g., power lines, substations)

# Define custom colors for each segment (in RGB format)
custom_colors = {
    0: [255, 0, 0],  # Red for Segment 1 (e.g., Power lines)
    2: [0, 255, 0],  # Green for Segment 9 (e.g., Substations)
    3: [0, 0, 255],  # Blue for Segment 10 (e.g., Other structures)
}

# Function to apply semi-transparent overlay to the original image
def apply_overlay(original_image, mask, color, alpha=0.5):
    image_rgba = original_image.copy()  # Create a copy of the image for overlay

    # Loop through the RGB channels and apply transparency based on mask
    for c in range(3):  # RGB channels
        image_rgba[:, :, c] = np.where(mask, (1 - alpha) * image_rgba[:, :, c] + alpha * color[c], image_rgba[:, :, c])

    return image_rgba

# Create a copy of the original image for annotation
annotated_image = opened_image.copy()

# Loop through selected indices and apply the custom color overlay
for idx in selected_indices:
    mask = detections.mask[idx]  # Get the mask for the current segment
    color = custom_colors.get(idx, [255, 255, 255])  # Get the custom color for the segment (default to white)

    # Apply the color overlay with transparency
    annotated_image = apply_overlay(annotated_image, mask, color)

# Step 7: Plot the Original and Annotated Image
plt.figure(figsize=(12, 6))

# Original image
plt.subplot(1, 2, 1)
plt.imshow(opened_image)
plt.title("Original Image")
plt.axis("off")

# Annotated image with custom overlays
plt.subplot(1, 2, 2)
plt.imshow(annotated_image)
plt.title("Image with Custom Overlays")
plt.axis("off")

plt.show()

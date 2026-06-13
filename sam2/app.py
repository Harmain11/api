from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
import os
from PIL import Image
import numpy as np
import torch
from omegaconf import DictConfig
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
import matplotlib.pyplot as plt
import hydra
from hydra import compose, initialize
import os
os.environ["HYDRA_FULL_ERROR"] = "1"

app = Flask(__name__)

# Configure file upload settings
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # Max 16MB file


@hydra.main(config_path="sam2/sam2/configs/sam2.1", config_name="sam2.1_hiera_t")
def initialize_model(cfg: DictConfig):
    # Debugging: print the loaded config to see its contents
    print(cfg)

    checkpoint = "/content/sam2/checkpoints/sam2.1_hiera_tiny.pt"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build the model using the configuration and checkpoint
    sam2 = build_sam2(cfg, checkpoint, device=device)
    mask_generator = SAM2AutomaticMaskGenerator(sam2)

    return sam2, mask_generator

sam2, mask_generator = initialize_model()

# Helper function to check if a file is allowed
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_image():
    file = request.files.get('file')
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # Process the uploaded image
        try:
            image = Image.open(file_path).convert("RGB")
            image_np = np.array(image)

            # Generate segmentation masks
            result = mask_generator.generate(image_np)
            masks = [mask['segmentation'] for mask in result]

            # Prepare masks to display
            mask_preview = []
            for i, mask in enumerate(masks):
                plt.figure(figsize=(4, 4))
                plt.imshow(mask, cmap="gray")
                plt.title(f"Segment {i+1}")
                plt.axis("off")
                mask_path = os.path.join(app.config['UPLOAD_FOLDER'], f"segment_{i+1}.png")
                plt.savefig(mask_path, bbox_inches="tight")
                mask_preview.append(mask_path)
                plt.close()

            return jsonify({"segments": len(masks), "preview_paths": mask_preview, "filename": filename})

        except Exception as e:
            return jsonify({"error": str(e)}), 500
    else:
        return jsonify({"error": "Invalid file format"}), 400

@app.route('/colorize', methods=['POST'])
def colorize_segment():
    segment_index = int(request.form.get('segment_index'))
    color = request.form.get('color')
    file = request.files.get('file')

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        try:
            # Read the uploaded file and segment it
            image = Image.open(file_path).convert("RGB")
            image_np = np.array(image)

            result = mask_generator.generate(image_np)
            masks = [mask['segmentation'] for mask in result]

            if segment_index >= len(masks):
                return jsonify({"error": "Invalid segment index"}), 400

            # Extract RGB values from the provided color (e.g. "255,0,0" for red)
            rgb_color = tuple(map(int, color.split(',')))

            # Apply color to the selected segment
            mask = masks[segment_index]
            alpha = 0.5
            for c in range(3):  # Loop through RGB channels
                image_np[:, :, c] = np.where(
                    mask, (1 - alpha) * image_np[:, :, c] + alpha * rgb_color[c], image_np[:, :, c]
                )

            # Save the colorized image
            result_path = os.path.join(app.config['UPLOAD_FOLDER'], "colored_segment.png")
            Image.fromarray(image_np).save(result_path)

            return jsonify({"message": "Color applied successfully", "result_path": result_path})

        except Exception as e:
            return jsonify({"error": str(e)}), 500
    else:
        return jsonify({"error": "Invalid file format"}), 400

if __name__ == '__main__':
    app.run(debug=True)  # Flask will run locally on http://localhost:5000

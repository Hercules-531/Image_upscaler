# Real-ESRGAN Image Upscaler

A standalone Pure PyTorch implementation of the Real-ESRGAN (x4plus) model with a Gradio web interface. It enhances and upscales images up to 4x, featuring automatic RGB/BGR handling and tile-based processing for large images.

## Features
- **Pure PyTorch:** No dependency on external BasicSR or Real-ESRGAN package libraries.
- **Tile-based Upscaling:** Prevents Out-Of-Memory (OOM) errors on GPUs by splitting large images into smaller tiles with overlap formatting.
- **Gradio Interface:** Easy-to-use web UI.
- **Automatic Device Detection:** Runs on CUDA if a GPU is available, else gracefully falls back to CPU.

## Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Hercules-531/Image_upscaler.git
   cd Image_upscaler
   ```

2. **Create a virtual environment (Optional but recommended):**
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # On Windows
   # source venv/bin/activate    # On Mac/Linux
   ```

3. **Install Dependencies:**
   ```bash
   pip install torch torchvision numpy gradio
   ```

4. **Download the pre-trained model:**
   Download the standard `RealESRGAN_x4plus.pth` model and place it in the same directory as `app.py`.
   - Download link: [RealESRGAN_x4plus.pth (GitHub Releases)](https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth)

## Usage

Run the web application locally:

```bash
python app.py
```

Then open your browser to the local URL provided in the terminal (usually `http://127.0.0.1:7860`).

## Acknowledgements
This project is based on the [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) model architecture created by Xintao Wang et al.
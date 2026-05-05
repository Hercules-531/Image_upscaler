import os
import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
import gradio as gr

# Standalone Real-ESRGAN Architecture 

class ResidualDenseBlock(nn.Module):
    def __init__(self, num_feat=64, num_grow_ch=32):
        super(ResidualDenseBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat, num_grow_ch=32):
        super(RRDB, self).__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb1(x)
        out = self.rdb2(out)
        out = self.rdb3(out)
        return out * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32):
        super(RRDBNet, self).__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat=num_feat, num_grow_ch=num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        body_feat = self.conv_body(self.body(feat))
        feat = feat + body_feat
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode='nearest')))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode='nearest')))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out

# Inference Setup

MODEL_PATH = "RealESRGAN_x4plus.pth"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Initialize model
model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)

if os.path.exists(MODEL_PATH):
    print(f"Loading weights from {MODEL_PATH}...")
    # NEW
    loadnet = torch.load(MODEL_PATH, map_location=device)
    print("Checkpoint keys:", loadnet.keys())  # check this output first
    if 'params_ema' in loadnet:
        model.load_state_dict(loadnet['params_ema'], strict=True)
    elif 'params' in loadnet:
        model.load_state_dict(loadnet['params'], strict=True)
    else:
        model.load_state_dict(loadnet, strict=True)
        
    model.eval()
    model = model.to(device)
   
else:
    print(f"ERROR: '{MODEL_PATH}' not found in the current directory.")
    

def upscale_image(img):
    if img is None:
        return None
    
    if not os.path.exists(MODEL_PATH):
        raise gr.Error("Model weights not found! Please ensure RealESRGAN_x4plus.pth is in the folder.")
    
    try:
        
        # Convert RGB to BGR and create a contiguous copy
        img = img[:, :, ::-1].copy()
        
        img_t = torch.from_numpy(np.transpose(img, (2, 0, 1))).float() / 255.0
        img_t = img_t.unsqueeze(0).to(device)
        
            
        _, _, h, w = img_t.size()
        mod_pad_h = (4 - h % 4) % 4
        mod_pad_w = (4 - w % 4) % 4
        if mod_pad_h != 0 or mod_pad_w != 0:
            img_t = F.pad(img_t, (0, mod_pad_w, 0, mod_pad_h), mode='reflect')
            
        b, c, pad_h, pad_w = img_t.size()
        
        tile_size = 128
        tile_pad = 32
        output_t = torch.zeros((b, c, pad_h * 4, pad_w * 4), device=device, dtype=img_t.dtype)
        
        # Pad the entire image first to maintain true context at the borders
        img_t_padded = F.pad(img_t, (tile_pad, tile_pad, tile_pad, tile_pad), mode='reflect')
        
        with torch.no_grad():
            for i in range(0, pad_h, tile_size):
                for j in range(0, pad_w, tile_size):
                    # Define bounds for the unpadded tile
                    i_start = i
                    i_end = min(i + tile_size, pad_h)
                    j_start = j
                    j_end = min(j + tile_size, pad_w)
                    
                    # Extract the padded tile directly from the padded image
                    # Starting at i_start automatically includes the left/top padding
                    in_i_start = i_start
                    in_i_end = i_end + 2 * tile_pad
                    in_j_start = j_start
                    in_j_end = j_end + 2 * tile_pad
                    
                    in_tile_padded = img_t_padded[:, :, in_i_start:in_i_end, in_j_start:in_j_end]
                    
                    out_tile_padded = model(in_tile_padded)
                    
                    # Crop the padded areas from the output (multiplied by 4 for the scale)
                    out_pad = tile_pad * 4
                    out_tile = out_tile_padded[:, :, out_pad:-out_pad, out_pad:-out_pad]
                    
                    output_t[:, :, i_start*4:i_end*4, j_start*4:j_end*4] = out_tile
                    
        output_t = output_t.float()
        output_t = output_t.squeeze(0).cpu().numpy()
        output_t = np.clip(output_t, 0, 1)
        output_img = np.transpose(output_t, (1, 2, 0))
        output_img = (output_img * 255.0).round().astype(np.uint8)
        
        if mod_pad_h != 0:
            output_img = output_img[:-mod_pad_h * 4, :, :]
        if mod_pad_w != 0:
            output_img = output_img[:, :-mod_pad_w * 4, :]
            
        # Convert BGR back to RGB and create a copy
        output_img = output_img[:, :, ::-1].copy()
        
        return output_img
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            raise gr.Error("GPU Out of Memory! The image is too large. Try a smaller image.")
        else:
            raise gr.Error(f"An error occurred: {e}")
    except Exception as e:
        print(f"Error during upscaling: {e}")
        raise gr.Error(f"An error occurred during upscaling: {e}")

# Gradio Interface

with gr.Blocks(theme=gr.themes.Soft(), title="Real-ESRGAN Upscaler") as app:
    gr.Markdown(
        """
        # 🔍 Real-ESRGAN Image Upscaler (Standalone Pure PyTorch)
        Upload an image to enhance and upscale it up to 4x using the **RealESRGAN_x4plus** model.
        The model automatically detects and runs on CUDA/GPU if available.
        """
    )
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(label="Original Image", type="numpy", interactive=True)
            upscale_btn = gr.Button("🚀 Upscale Image", variant="primary")
            
        with gr.Column():
            output_img = gr.Image(label="Upscaled Image (4x)", type="numpy", interactive=False)
            
    upscale_btn.click(fn=upscale_image, inputs=input_img, outputs=output_img)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, inbrowser=True)
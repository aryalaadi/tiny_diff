# app.py
import io
import torch
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from PIL import Image
from models import TinyConditionalUNet  # your model class

# ------------------------
# Device & Diffusion Setup
# ------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
T = 200
beta_start, beta_end = 0.0001, 0.02
betas = torch.linspace(beta_start, beta_end, T, device=device)
alphas = 1 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

# ------------------------
# Load Model Weights
# ------------------------
model = TinyConditionalUNet(num_classes=3).to(device)
model.load_state_dict(torch.load("model_weights.pth", map_location=device))
model.eval()

# Swap cobble and water
tile_names = ["cobble", "grass", "water"]
label_to_idx = {name: i for i, name in enumerate(tile_names)}

# ------------------------
# Tile Sampling Function
# ------------------------
def sample_tile(model, label_idx, steps=T, device=device):
    x = torch.randn(1, 4, 32, 32, device=device)
    lbl = torch.tensor([label_idx], device=device)
    for t in reversed(range(steps)):
        t_tensor = torch.tensor([t], device=device, dtype=torch.float32)
        alpha_t = alphas[t]
        alpha_bar_t = alpha_bars[t]
        with torch.no_grad():
            epsilon_pred = model(x, t_tensor, lbl)
        x = (1 / alpha_t.sqrt()) * (x - ((1 - alpha_t) / (1 - alpha_bar_t).sqrt()) * epsilon_pred)
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    return x.clamp(0, 1)

# ------------------------
# FastAPI App
# ------------------------
app = FastAPI()

def render_index(img_data: bytes = None):
    # Convert image to base64 if exists
    img_html = ""
    if img_data:
        import base64
        b64_img = base64.b64encode(img_data).decode()
        img_html = f'<img src="data:image/png;base64,{b64_img}" alt="Generated Tile"/>'

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Tile Generator</title>
        <style>
            body {{ font-family: Arial, sans-serif; text-align: center; background-color: #f0f0f0; }}
            h1 {{ color: #333; }}
            select, button {{ font-size: 1em; padding: 0.5em; margin: 0.5em; }}
            img {{ border: 1px solid #555; margin: 10px; width: 128px; height: 128px; }}
        </style>
    </head>
    <body>
        <h1>Diffusion Tile Generator</h1>
        <form action="/" method="post">
            <label for="tile">Choose tile:</label>
            <select name="tile" id="tile">
                {"".join([f'<option value="{t}">{t}</option>' for t in tile_names])}
            </select>
            <button type="submit">Generate</button>
        </form>
        <div id="result">{img_html}</div>
    </body>
    </html>
    """
    return HTMLResponse(html_content)

@app.get("/", response_class=HTMLResponse)
def index():
    return render_index()

@app.post("/", response_class=HTMLResponse)
def generate(tile: str = Form(...)):
    label_idx = label_to_idx[tile]
    img_tensor = sample_tile(model, label_idx)
    img = img_tensor[0].permute(1, 2, 0).cpu().numpy()
    img = (img[:, :, :3] * 255).astype("uint8")  # RGBA -> RGB
    pil_img = Image.fromarray(img).resize((128, 128), Image.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return render_index(buf.getvalue())

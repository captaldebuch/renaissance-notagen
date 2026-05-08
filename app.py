import os
import sys
import torch
import gradio as gr
import subprocess
from transformers import GPT2Config
import tempfile
import shutil

# Add paths
sys.path.append(os.path.abspath("NotaGen/finetune"))
from utils import Patchilizer, NotaGenLMHeadModel

# Models Mapping
MODELS = {
    "Small (SFT)": {
        "path": "models/renaissance/notagen_renaissance_epoch_10.pth",
        "patch_layers": 12, "char_layers": 3, "hidden": 768
    },
    "Medium (SFT)": {
        "path": "models/renaissance_medium/notagen_renaissance_medium_epoch_10.pth",
        "patch_layers": 16, "char_layers": 3, "hidden": 1024
    },
    "Medium (RL/DPO)": {
        "path": "models/renaissance_medium_RL/notagen_renaissance_medium_RL.pth",
        "patch_layers": 16, "char_layers": 3, "hidden": 1024
    }
}

PATCH_SIZE = 16
PATCH_LENGTH = 2048

# Device setup
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Cache for loaded models
loaded_models = {}

def get_model(model_name):
    if model_name not in loaded_models:
        config = MODELS[model_name]
        patch_config = GPT2Config(
            num_hidden_layers=config["patch_layers"],
            n_positions=PATCH_LENGTH,
            n_embd=config["hidden"],
            n_inner=config["hidden"] * 4,
            n_head=config["hidden"] // 64,
            vocab_size=1,
        )
        char_config = GPT2Config(
            num_hidden_layers=config["char_layers"],
            n_positions=PATCH_SIZE + 1,
            n_embd=config["hidden"],
            n_inner=config["hidden"] * 4,
            n_head=config["hidden"] // 64,
            vocab_size=128,
        )
        model = NotaGenLMHeadModel(patch_config, char_config)
        checkpoint = torch.load(config["path"], map_location='cpu')
        model.load_state_dict(checkpoint)
        model.to(device)
        model.eval()
        loaded_models[model_name] = model
    return loaded_models[model_name]

def generate_music(model_name, composer, key, num_bars):
    model = get_model(model_name)
    patchilizer = Patchilizer(stream=True)
    
    # Construct prompt
    prompt = f"X:1\nT:{composer} Style Duo\nC:NotaGen\nM:2/1\nL:1/4\nK:{key}\nV:1\nV:2\n[V:1]"
    
    id_patches = patchilizer.encode_generate(prompt, patch_length=PATCH_LENGTH)
    if len(id_patches[-1]) < PATCH_SIZE:
        id_patches[-1] = id_patches[-1] + [patchilizer.special_token_id] * (PATCH_SIZE - len(id_patches[-1]))
    
    input_patches = torch.tensor(id_patches, dtype=torch.long).to(device).unsqueeze(0)
    generated_ids = list(id_patches)
    
    max_patches = int(num_bars * 3)
    
    for _ in range(max_patches):
        next_patch = model.generate(input_patches, top_k=10, top_p=0.9, temperature=1.2)
        generated_ids.append(next_patch)
        input_patches = torch.tensor(generated_ids, dtype=torch.long).to(device).unsqueeze(0)
        if input_patches.shape[1] > PATCH_LENGTH:
            input_patches = input_patches[:, -PATCH_LENGTH:, :]

    full_abc = ""
    for patch in generated_ids:
        full_abc += patchilizer.patch2chars(patch)
    
    # Clean up
    full_abc = full_abc.replace('\x00', '').replace('\x01', '').replace('\x02', '')
    
    # Create persistent filenames for Gradio
    abc_path = os.path.join(tempfile.gettempdir(), "generated_score.abc")
    with open(abc_path, "w", encoding="utf-8") as f:
        f.write(full_abc)
        
    xml_path = os.path.join(tempfile.gettempdir(), "generated_score.xml")
    try:
        subprocess.run(["python", os.path.abspath("NotaGen/data/abc2xml.py"), "-o", tempfile.gettempdir(), abc_path], check=True)
    except:
        xml_path = None

    html_score = f"""
    <div id="paper" style="background: white; padding: 10px;"></div>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/abcjs/6.2.2/abcjs-basic-min.js"></script>
    <script>
        if (typeof ABCJS !== 'undefined') {{
            ABCJS.renderAbc("paper", `{full_abc}`, {{ responsive: "resize" }});
        }}
    </script>
    """
    
    return full_abc, html_score, abc_path, xml_path

# Gradio Interface
with gr.Blocks(title="Renaissance NotaGen Pro") as demo:
    gr.Markdown("# 🎵 Renaissance NotaGen Pro")
    
    with gr.Row():
        with gr.Column(scale=1):
            model_name = gr.Dropdown(choices=list(MODELS.keys()), label="Modèle", value="Small (SFT)")
            composer = gr.Dropdown(choices=["Josquin des Prez", "Pierre de la Rue", "Mixte"], label="Style", value="Josquin des Prez")
            key = gr.Dropdown(choices=["C", "F", "G", "D", "Bb", "A"], label="Tonalité", value="C")
            num_bars = gr.Slider(minimum=4, maximum=48, step=4, label="Mesures", value=16)
            generate_btn = gr.Button("Générer", variant="primary")
            
            gr.Markdown("### Exports")
            abc_dl = gr.DownloadButton("Télécharger ABC", visible=False)
            xml_dl = gr.DownloadButton("Télécharger MusicXML", visible=False)
        
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.TabItem("Partition"):
                    output_html = gr.HTML()
                with gr.TabItem("Code ABC"):
                    output_abc = gr.Textbox(label="ABC", lines=20)
            
    def on_generate(model_name, composer, key, num_bars):
        abc, html, abc_path, xml_path = generate_music(model_name, composer, key, num_bars)
        return {
            output_abc: abc,
            output_html: html,
            abc_dl: gr.update(value=abc_path, visible=True),
            xml_dl: gr.update(value=xml_path, visible=True if xml_path else False)
        }

    generate_btn.click(
        fn=on_generate,
        inputs=[model_name, composer, key, num_bars],
        outputs=[output_abc, output_html, abc_dl, xml_dl],
        api_name=False
    )

if __name__ == "__main__":
    demo.launch(share=True)

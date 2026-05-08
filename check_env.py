
try:
    import torch
    print(f"Torch version: {torch.__version__}")
except ImportError:
    print("Torch not found")

try:
    import transformers
    print(f"Transformers version: {transformers.__version__}")
except ImportError:
    print("Transformers not found")

try:
    import gradio as gr
    print(f"Gradio version: {gr.__version__}")
except ImportError:
    print("Gradio not found")

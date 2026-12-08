"""Hugging Face Space entry point of the CSE437 Project 5 shelf-audit demo (public online mode).

`scripts/deploy/build_hf_space.py` puts this file next to a copy of the `shelfaudit` package, `configs/default.yaml`,
`configs/tuned.yaml`, the trained detector and the main gallery index (embeddings only - no dataset images, C14).
Locally the same folder runs with ``python app.py`` (port from GRADIO_SERVER_PORT, default 7860).
"""
import os
import tempfile

from shelfaudit.app import launch
from shelfaudit.config import load_config

# per-browser-tab audit histories live in the temporary folder and are deleted when the tab is closed
HISTORY_DIR = os.path.join(tempfile.gettempdir(), "shelfaudit_history").replace(os.sep, "/")

if __name__ == "__main__":
    cfg = load_config(overrides=[
        "demo.public_mode=true",
        f"demo.server_port={int(os.environ.get('GRADIO_SERVER_PORT', 7860))}",
        "paths.detector_weights=assets/sku110k_yolo11s.pt",
        "paths.index_dir=assets/index",
        f"paths.history_dir={HISTORY_DIR}",
    ])
    launch(cfg)

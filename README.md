![Image Captioning · VGG16 · Keras · Streamlit](docs/assets/readme/hero.svg)

<p align="center">
  <a href="#quickstart"><strong>Quickstart</strong></a> &nbsp; · &nbsp;
  <a href="#files-used-during-inference"><strong>Model files</strong></a> &nbsp; · &nbsp;
  <a href="app.py"><strong>Source</strong></a>
</p>

# Image captioning

[The Streamlit app](app.py) combines VGG16 image features with a caption decoder that chooses one word at a time.

## One decoding step

| Component | What changes during a caption |
| --- | --- |
| Image encoder | VGG16 computes the penultimate layer’s features once per image. |
| Tokenizer | Each step encodes the caption so far and pads it to 35 positions. |
| Decoder | The largest output score selects a word index. The next step sees that word as part of the prefix. |

[The app](app.py) calculates a length from the saved captions, but the call to `predict_caption` passes **35** explicitly. When checking compatibility with another snapshot, inspect the decoder’s input shape and vocabulary together.

### How one word feeds the next

```mermaid
flowchart LR
    A[Image features] --> B[Decoder]
    C[Token prefix] --> B
    B --> D{Next word}
    D -->|Known word| C
    D -->|End or unknown| E[Finish caption]
    classDef stage fill:#113b47,stroke:#268472,color:#ffffff
    classDef result fill:#e0f6ec,stroke:#268472,color:#143c35
    class A,B,C,D stage
    class E result
```

## Quickstart

Run these commands from the repository root on macOS or Linux. In PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Start the app

```bash
python -m streamlit run app.py
```

Use a trusted copy of the serialized model and tokenizer.

Use a full checkout for the demo. VGG16 may download pretrained weights on its first run. Upload an RGB JPG, JPEG or PNG to match the three-channel reshape in the app.

## Files used during inference

| Path | Use |
| --- | --- |
| `vars/captions.txt` and `vars/Mapping.joblib` | Caption data and mapping expected by the app |
| `vars/Tokenizer.joblib` | Vocabulary for encoding and decoding the sequence |
| `model/best_model_120_epochs.keras` | Caption decoder selected by the app |

The repository includes several model snapshots. Keep the vocabulary paired with the selected checkpoint and load only trusted files.

## Follow the decoder

![VGG16 features → Token sequence → Caption](docs/assets/readme/workflow.svg)

VGG16 processes the resized 224 × 224 image. The decoder starts with `startseq`, pads the current sequence and predicts another word. It stops at `endseq`, an unmapped token or the length limit. Compare the result with visible objects in the photo to spot omissions and invented details.

See [MainCode.ipynb](MainCode.ipynb) and [Image_caption_Project.ipynb](Image_caption_Project.ipynb) for the experiments behind the app.

Created by [Tanuj Jain](https://github.com/TANUJ0751).

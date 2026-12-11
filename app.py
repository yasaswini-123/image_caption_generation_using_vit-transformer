
import json
import math
import hashlib
from pathlib import Path

import streamlit as st
import torch
import torch.nn as nn

from PIL import Image
from torchvision.models import vit_b_16, ViT_B_16_Weights


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="VisionCaption AI",
    page_icon="📸",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. PROJECT PATHS AND DEVICE
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "model"

CHECKPOINT_PATH = MODEL_DIR / "best_vit_transformer.pth"
VOCAB_PATH = MODEL_DIR / "vocabulary.json"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MAX_LENGTH = 38


# =====================================================
# 3. CUSTOM CSS STYLING
# =====================================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: linear-gradient(
        135deg,
        #0f172a,
        #172554,
        #1e1b4b
    );
    color: white;
}

/* Main content width */

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */

[data-testid="stSidebar"] {
    background-color: #111827;
}

/* Main title */

h1 {
    color: white;
    font-weight: 800;
}

h2, h3 {
    color: #c4b5fd;
}

/* General text */

p, label {
    color: #e2e8f0;
}

/* Buttons */

.stButton > button {
    width: 100%;
    height: 52px;
    border-radius: 12px;
    border: none;
    background: linear-gradient(
        90deg,
        #6366f1,
        #8b5cf6
    );
    color: white;
    font-size: 17px;
    font-weight: bold;
}

.stButton > button:hover {
    background: linear-gradient(
        90deg,
        #4f46e5,
        #7c3aed
    );
    color: white;
    border: none;
}

/* File uploader */

[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.06);
    border: 1px dashed #818cf8;
    padding: 15px;
    border-radius: 15px;
}

/* Containers */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255,255,255,0.04);
    border-radius: 15px;
}

/* Caption result */

.caption-result {
    background: rgba(99,102,241,0.15);
    border: 1px solid #818cf8;
    border-radius: 15px;
    padding: 20px;
}

/* Divider */

hr {
    border-color: #475569;
}

/* Footer */

.footer-text {
    color: #94a3b8;
    text-align: center;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 4. TRANSFORMER DECODER ARCHITECTURE
# =====================================================

class TransformerCaptionDecoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        visual_dim=768,
        embed_dim=256,
        num_heads=8,
        num_layers=3,
        feedforward_dim=1024,
        max_length=38,
        dropout=0.1
    ):

        super().__init__()

        self.embed_dim = embed_dim
        self.max_length = max_length

        # Word embedding

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0
        )

        # Visual feature projection

        self.visual_projection = nn.Linear(
            visual_dim,
            embed_dim
        )

        # Positional embedding

        self.position_embedding = nn.Embedding(
            max_length,
            embed_dim
        )

        # Transformer decoder layer

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True
        )

        # Three Transformer decoder layers

        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

        # Output layer

        self.output_layer = nn.Linear(
            embed_dim,
            vocab_size
        )

    def forward(self, visual_features, caption_ids):

        batch_size, caption_length = caption_ids.shape

        # Project image features

        memory = self.visual_projection(
            visual_features
        )

        # Positional indices

        positions = torch.arange(
            caption_length,
            device=caption_ids.device
        ).unsqueeze(0).expand(batch_size, -1)

        # Word embeddings and positional embeddings

        target = (
            self.embedding(caption_ids)
            * math.sqrt(self.embed_dim)
            + self.position_embedding(positions)
        )

        # Causal attention mask

        causal_mask = torch.triu(
            torch.ones(
                caption_length,
                caption_length,
                device=caption_ids.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        # Padding mask

        padding_mask = caption_ids.eq(0)

        # Transformer decoder

        decoded = self.transformer_decoder(
            tgt=target,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=padding_mask
        )

        # Vocabulary prediction

        logits = self.output_layer(decoded)

        return logits


# =====================================================
# 5. LOAD VOCABULARY
# =====================================================

@st.cache_resource
def load_vocabulary():

    with open(
        VOCAB_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        vocab = json.load(file)

    vocab = {
        word: int(index)
        for word, index in vocab.items()
    }

    id_to_word = {
        index: word
        for word, index in vocab.items()
    }

    return vocab, id_to_word


# =====================================================
# 6. LOAD PRETRAINED VIT AND TRAINED DECODER
# =====================================================

@st.cache_resource
def load_models():

    vocab, id_to_word = load_vocabulary()

    # Load pretrained ViT-B/16

    weights = ViT_B_16_Weights.DEFAULT

    vit_model = vit_b_16(
        weights=weights
    )

    # Remove classification head

    vit_model.heads = nn.Identity()

    vit_model = vit_model.to(DEVICE)

    vit_model.eval()

    # Freeze ViT parameters

    for parameter in vit_model.parameters():

        parameter.requires_grad = False

    # Initialize Transformer Decoder

    decoder = TransformerCaptionDecoder(
        vocab_size=len(vocab)
    ).to(DEVICE)

    # Load trained decoder checkpoint

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    decoder.load_state_dict(
        checkpoint["model_state_dict"]
    )

    decoder.eval()

    # Image preprocessing transform

    image_transform = weights.transforms()

    return (
        vit_model,
        decoder,
        image_transform,
        vocab,
        id_to_word
    )


# =====================================================
# 7. EXTRACT IMAGE FEATURES USING VIT
# =====================================================

def extract_vit_patch_tokens(
    vit_model,
    image_tensor
):

    vit_model.eval()

    with torch.inference_mode():

        # Convert image into patches

        x = vit_model._process_input(
            image_tensor
        )

        batch_size = x.shape[0]

        # Add class token

        cls_token = vit_model.class_token.expand(
            batch_size,
            -1,
            -1
        )

        x = torch.cat(
            [cls_token, x],
            dim=1
        )

        # Pass through ViT encoder

        x = vit_model.encoder(x)

        # Remove class token

        patch_tokens = x[:, 1:, :]

    return patch_tokens


# =====================================================
# 8. GENERATE CAPTION USING GREEDY DECODING
# =====================================================

def generate_caption(
    visual_features,
    decoder,
    vocab,
    id_to_word
):

    START_ID = vocab["<START>"]
    END_ID = vocab["<END>"]
    PAD_ID = vocab["<PAD>"]

    # Start with START token

    caption_ids = [START_ID]

    decoder.eval()

    with torch.inference_mode():

        for _ in range(MAX_LENGTH - 1):

            input_ids = torch.tensor(
                [caption_ids],
                dtype=torch.long,
                device=DEVICE
            )

            # Predict next word

            logits = decoder(
                visual_features,
                input_ids
            )

            next_id = logits[0, -1].argmax(
                dim=-1
            ).item()

            # Stop at END or PAD

            if next_id in (END_ID, PAD_ID):

                break

            caption_ids.append(next_id)

    # Convert token IDs into words

    words = [
        id_to_word[token_id]
        for token_id in caption_ids[1:]
        if token_id in id_to_word
    ]

    return " ".join(words)


# =====================================================
# 9. HEADER
# =====================================================

st.title("📸 VisionCaption AI")

st.markdown(
    "### Transform images into meaningful descriptions"
)

st.write(
    "An AI-powered image caption generation application "
    "using Vision Transformer (ViT-B/16) and Transformer Decoder."
)

st.divider()


# =====================================================
# 10. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("🤖 VisionCaption AI")

    st.write(
        "AI-powered image caption generation system."
    )

    st.divider()

    st.subheader("⚙️ Model Information")

    st.markdown("**Image Encoder**")
    st.info("Vision Transformer (ViT-B/16)")

    st.markdown("**Text Decoder**")
    st.info("Transformer Decoder")

    st.markdown("**Dataset**")
    st.info("Flickr8k")

    st.markdown("**Framework**")
    st.info("PyTorch")

    st.divider()

    st.subheader("🔍 How It Works")

    st.write("1. Upload an image.")

    st.write("2. ViT extracts image features.")

    st.write("3. Transformer Decoder processes visual features.")

    st.write("4. The model generates a caption.")

    st.divider()

    st.subheader("💻 Computing Device")

    if DEVICE.type == "cuda":
        st.success("GPU")
    else:
        st.info("CPU")

    st.caption("Image Caption Generation Project")


# =====================================================
# 11. MAIN APPLICATION LAYOUT
# =====================================================

left_col, right_col = st.columns(
    [1, 1],
    gap="large"
)


# =====================================================
# 12. IMAGE UPLOAD SECTION
# =====================================================

with left_col:

    st.subheader("🖼️ Upload Your Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG, JPEG or PNG image."
    )

    image = None

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.md5(
            image_bytes
        ).hexdigest()

        # Clear previous caption when image changes

        if st.session_state.get("previous_image") != image_hash:

            st.session_state["generated_caption"] = ""

            st.session_state["previous_image"] = image_hash

        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Image",
            width="stretch"
        )

        st.success("Image uploaded successfully!")

    else:

        with st.container(border=True):

            st.subheader("✨ Start with an Image")

            st.write(
                "Upload an image of a person, animal, "
                "place, vehicle or everyday activity."
            )

            st.write(
                "The AI model will analyze the image "
                "and generate a descriptive caption."
            )


# =====================================================
# 13. CAPTION GENERATION SECTION
# =====================================================

with right_col:

    st.subheader("✨ Generate Caption")

    with st.container(border=True):

        st.markdown("### AI Image Understanding")

        st.write(
            "The Vision Transformer extracts visual "
            "information from the uploaded image."
        )

        st.write(
            "The Transformer Decoder uses these features "
            "to generate a natural-language description."
        )

    generate_button = st.button(
        "🚀 Generate Caption",
        disabled=uploaded_file is None
    )

    if generate_button:

        try:

            with st.spinner(
                "Analyzing image and generating caption..."
            ):

                # Load models

                (
                    vit_model,
                    decoder,
                    image_transform,
                    vocab,
                    id_to_word
                ) = load_models()

                # Preprocess image

                image_tensor = image_transform(
                    image
                ).unsqueeze(0).to(DEVICE)

                # Extract visual features

                visual_features = extract_vit_patch_tokens(
                    vit_model,
                    image_tensor
                )

                # Generate caption

                caption = generate_caption(
                    visual_features,
                    decoder,
                    vocab,
                    id_to_word
                )

            st.session_state["generated_caption"] = caption

            st.success("Caption generated successfully!")

        except Exception as error:

            st.error(
                f"An error occurred: {error}"
            )


# =====================================================
# 14. DISPLAY GENERATED CAPTION
# =====================================================

if st.session_state.get("generated_caption"):

    st.divider()

    st.subheader("📝 Generated Caption")

    with st.container(border=True):

        st.markdown(
            f"### {st.session_state['generated_caption']}"
        )

        st.caption(
            "Generated using ViT-B/16 and Transformer Decoder."
        )


# =====================================================
# 15. FOOTER
# =====================================================

st.divider()

st.markdown(
    """
    <div class="footer-text">
        <p><b>VisionCaption AI</b></p>
        <p>Built using PyTorch</p>
        <p>Vision Transformer (ViT-B/16) | Transformer Decoder</p>
        <p>Image Caption Generation Project</p>
    </div>
    """,
    unsafe_allow_html=True
)

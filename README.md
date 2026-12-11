# VisionCaption AI
## Image Caption Generation Using Vision Transformer (ViT-B/16) and Transformer Decoder

## 1. Project Overview

VisionCaption AI is a deep learning application that automatically generates natural-language descriptions for images.

The project combines a pretrained Vision Transformer (ViT-B/16) as an image encoder and a custom Transformer Decoder as a text generator.

The Vision Transformer extracts visual information from an image, while the Transformer Decoder uses those visual features to generate a meaningful caption word by word.

The model is developed using PyTorch, trained and evaluated on the Flickr8k dataset, and deployed through an interactive Streamlit web application.

Unlike image classification, which predicts a class label, image caption generation produces a descriptive sentence explaining the visual content of an image.

## 2. Project Objectives

- Extract meaningful visual features using Vision Transformer.
- Generate natural-language descriptions using a Transformer Decoder.
- Learn relationships between image regions and caption words through cross-attention.
- Train the decoder using teacher forcing.
- Generate captions using greedy decoding.
- Evaluate caption quality using BLEU-1, BLEU-2, BLEU-3 and BLEU-4.
- Build an interactive application for image uploading and caption generation.

## 3. Overall Model Architecture

The project follows an Encoder-Decoder architecture.

**Input Image → Image Preprocessing → ViT Encoder → Visual Features → Transformer Decoder → Generated Caption**

### How the complete system works

1. The user provides an image.
2. The image is resized and normalized.
3. ViT divides the image into patches and extracts visual representations.
4. The extracted visual features are passed to the Transformer Decoder.
5. The decoder processes the visual features and caption tokens.
6. It predicts the next word based on the image and previously generated words.
7. Word generation continues until the end token is predicted or the maximum caption length is reached.
8. The generated token IDs are converted back into words.
9. The final caption is displayed to the user.

### Architecture Components

| Component | Model | Responsibility |
|---|---|---|
| Image Encoder | Vision Transformer (ViT-B/16) | Image feature extraction |
| Text Decoder | Custom Transformer Decoder | Caption generation |
| Self-Attention | Masked Self-Attention | Understands relationships between previous words |
| Cross-Attention | Decoder Cross-Attention | Connects text representations with image features |
| Output Layer | Linear Layer | Predicts the next word |

## 4. Dataset – Flickr8k

The project uses the Flickr8k dataset for image caption generation.

### Dataset Information

| Description | Count |
|---|---:|
| Total Images | 8,091 |
| Captions per Image | 5 |
| Total Caption Records | 40,455 |
| Vocabulary Size | 12,222 |

Each image has five human-written captions describing its visual content.

These captions are used to train the Transformer Decoder and evaluate generated descriptions.

### Dataset Split

The dataset is divided into training, validation and testing sets using `train_test_split`.

The split is performed at the image level with `random_state=42`.

| Dataset | Images | Caption Records |
|---|---:|---:|
| Training | 6,000 | 30,000 |
| Validation | 1,000 | 5,000 |
| Testing | 1,091 | 5,455 |
| **Total** | **8,091** | **40,455** |

All five captions belonging to the same image are assigned to the same split to prevent data leakage.

**Note:** This is a custom reproducible split, not the official Flickr8k split.

## 5. Caption Preprocessing

Before training, the human-written captions are converted into numerical representations that the neural network can understand.

The preprocessing pipeline contains the following steps.

### Step 1: Load the Caption Dataset

The `captions.txt` file is loaded using Pandas.

Each record contains an image filename and its corresponding caption.

### Step 2: Clean Captions

A custom `clean_caption()` function is used.

Operations include:

- Converting text into lowercase.
- Removing unnecessary whitespace.
- Correcting spaces before punctuation.
- Removing leading and trailing spaces.

Example:

Original:

`A child in a pink dress is climbing up a set of stairs in an entry way .`

Cleaned:

`a child in a pink dress is climbing up a set of stairs in an entry way.`

### Step 3: Add Special Tokens

Two special tokens are added to every caption:

- `<START>` – Indicates the beginning of a caption.
- `<END>` – Indicates the end of a caption.

Example:

`<START> a child in a pink dress is climbing <END>`

### Step 4: Tokenization

Each caption is divided into individual words using Python's `split()` method.

### Step 5: Vocabulary Creation

A vocabulary is created from the unique words in the processed captions.

Four special tokens are included:

| Token | Purpose | Token ID |
|---|---|---:|
| `<PAD>` | Pads shorter sequences | 0 |
| `<START>` | Beginning of caption | 1 |
| `<END>` | End of caption | 2 |
| `<UNK>` | Unknown words | 3 |

The final vocabulary contains **12,222 tokens**.

Two mappings are created:

- `word_to_index`: Converts words into integer IDs.
- `index_to_word`: Converts integer IDs back into words.

### Step 6: Convert Words into Token IDs

Every caption is converted into a sequence of integer IDs using the vocabulary.

Example:

`<START> a child <END>`

Becomes a sequence of numerical token IDs.

The actual caption lengths are:

| Description | Value |
|---|---:|
| Minimum Caption Length | 3 |
| Maximum Caption Length | 38 |
| Average Caption Length | 12.80 |

### Step 7: Save Preprocessed Data

The following files are saved:

- `vocabulary.json`
- `processed_captions.pkl`

These files contain vocabulary mappings and processed caption information.

## 6. Image Feature Extraction Using Vision Transformer

### What is Vision Transformer?

Vision Transformer (ViT) is a deep learning architecture that applies the Transformer encoder mechanism to image data.

Instead of processing the complete image as one unit, ViT divides the image into smaller patches and learns relationships between those patches using self-attention.

### ViT-B/16 Configuration

| Parameter | Value |
|---|---|
| Model | ViT-B/16 |
| Pretrained Weights | ImageNet |
| Input Image Size | 224 × 224 |
| Patch Size | 16 × 16 |
| Number of Patches | 196 |
| Hidden Dimension | 768 |
| Transformer Encoder Blocks | 12 |

### How Image Feature Extraction Works

**Step 1: Image Preprocessing**

The image is transformed using the preprocessing associated with the pretrained ViT weights.

The transformation includes resizing, cropping and normalization.

The notebook uses:

- Resize size: 256
- Crop size: 224 × 224
- ImageNet mean and standard deviation
- Bilinear interpolation

**Step 2: Divide the Image into Patches**

The 224 × 224 image is divided into 16 × 16 patches.

Number of patches:

`(224 / 16) × (224 / 16) = 196`

**Step 3: Patch Embeddings**

Each image patch is converted into a 768-dimensional embedding.

**Step 4: Class Token**

A class token is added before passing the patch embeddings through the ViT encoder.

**Step 5: Transformer Encoder**

The patch representations pass through the pretrained ViT encoder, which uses self-attention to learn relationships between different image regions.

**Step 6: Extract Patch Features**

The class token is removed, and the remaining 196 patch representations are extracted.

Final feature shape for one image:

`(196, 768)`

### Freezing the ViT Encoder

The pretrained ViT parameters are frozen using:

`parameter.requires_grad = False`

This means the pretrained ViT weights are not updated during decoder training.

ViT is used as a fixed image feature extractor.

### Feature Caching

Extracting visual features repeatedly during every training epoch requires additional computation.

To avoid this, the project extracts and saves image features separately for:

- 6,000 training images.
- 1,000 validation images.
- 1,091 testing images.

Feature extraction is performed using a batch size of 4.

The extracted features are saved as PyTorch `.pt` files and reused during decoder training and evaluation.

## 7. Transformer Decoder Architecture

The Transformer Decoder generates captions using the visual features extracted by ViT.

ViT produces 768-dimensional features, whereas the decoder uses a 256-dimensional embedding space.

A linear projection converts the visual features from 768 dimensions to 256 dimensions.

### Decoder Configuration

| Parameter | Value |
|---|---:|
| Visual Dimension | 768 |
| Embedding Dimension | 256 |
| Attention Heads | 8 |
| Decoder Layers | 3 |
| Feedforward Dimension | 1,024 |
| Maximum Caption Length | 38 |
| Dropout | 0.1 |
| Total Decoder Parameters | 9,636,798 |

### Decoder Components

**1. Word Embedding**

Converts caption token IDs into 256-dimensional word representations.

**2. Positional Embedding**

Adds information about the position of each word in the caption.

**3. Visual Feature Projection**

Converts the 768-dimensional ViT features into the decoder's 256-dimensional feature space.

**4. Masked Self-Attention**

Allows each word to attend to previous words without accessing future words.

A causal mask is applied to prevent the decoder from looking at words that have not yet been generated.

**5. Cross-Attention**

Connects the text representations with the visual features extracted by ViT.

The decoder uses text representations as queries and image features as keys and values.

This allows the decoder to focus on relevant image regions while generating each word.

**6. Feedforward Network**

Processes the attention outputs and learns more complex representations.

**7. Output Layer**

A linear layer maps the decoder output to the vocabulary size.

It produces scores for all possible next words.

### Does the Project Use Both Encoder and Decoder?

Yes.

- ViT contains Transformer encoder blocks for image understanding.
- The custom Transformer Decoder contains three decoder layers for text generation.

There is no separate Transformer text encoder in this implementation.

## 8. Dataset Preparation for Training

The cached visual features are paired with their corresponding processed captions.

A custom PyTorch Dataset class called `CaptionFeatureDataset` is created.

Each sample contains:

- Image visual features.
- Caption input tokens.
- Caption target tokens.

### Teacher Forcing

Teacher forcing is used during decoder training.

Instead of feeding the model's own previous predictions back into the next training step, the correct previous words from the reference caption are supplied as input.

The input and target captions are shifted by one token.

Example reference caption:

`<START> a dog is running <END>`

Decoder input:

`<START> a dog is running`

Expected target:

`a dog is running <END>`

The decoder learns to predict the next token at every position.

The causal mask ensures that a position cannot access future words.

The decoder predicts all positions in parallel during the training forward pass.

### Dynamic Padding

Captions have different lengths.

The custom `collate_caption_batch()` function pads sequences within each batch using `<PAD>`.

This allows captions of different lengths to be processed together.

Padding tokens are ignored during loss calculation.

### DataLoader Configuration

| Parameter | Value |
|---|---|
| Batch Size | 8 |
| Training Samples | 30,000 |
| Validation Samples | 5,000 |
| Training Batches | 3,750 |
| Validation Batches | 625 |
| Training Shuffle | True |
| Validation Shuffle | False |

## 9. Model Training

Only the Transformer Decoder is trained. The pretrained ViT encoder remains frozen.

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | AdamW |
| Learning Rate | 0.0001 |
| Weight Decay | 0.0001 |
| Batch Size | 8 |
| Epochs | 4 |
| Loss Function | CrossEntropyLoss |
| Gradient Clipping | 1.0 |

### Training Process

1. Load a batch of image features and caption sequences.
2. Pass visual features and caption inputs to the decoder.
3. Generate vocabulary prediction scores.
4. Compare predictions with the expected target tokens.
5. Calculate CrossEntropyLoss.
6. Perform backpropagation.
7. Apply gradient clipping.
8. Update decoder parameters using AdamW.

The validation dataset is used to monitor model performance after each epoch.

### Actual Training Results

The following values are taken from the executed notebook.

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 4.2431 | 3.6354 |
| 2 | 3.3852 | 3.3416 |
| 3 | 3.0561 | 3.1961 |
| 4 | 2.8270 | 3.1412 |

The training and validation losses decreased over the four epochs.

### Best Model Checkpoint

The best checkpoint is selected based on validation loss.

| Description | Result |
|---|---|
| Best Epoch | 4 |
| Best Validation Loss | 3.1412 |
| Checkpoint | `best_vit_transformer.pth` |

The checkpoint stores the decoder model state, optimizer state, epoch, validation loss and model configuration.

The final decoder state dictionary is also saved as `vit_transformer_model.pth`.

Training history is saved in `training_history.json`.

## 10. Caption Generation Using Greedy Decoding

After training, the best Transformer Decoder checkpoint is loaded in evaluation mode.

For a new image, the model generates a caption one word at a time.

### Caption Generation Process

**Step 1: Extract Image Features**

The input image is preprocessed and passed through the pretrained ViT encoder.

The encoder produces 196 patch features, each containing 768 dimensions.

**Step 2: Initialize the Caption**

Caption generation starts with the `<START>` token.

**Step 3: Predict the Next Word**

The decoder receives:

- Extracted image features.
- Previously generated caption tokens.

It calculates prediction scores for the next token.

**Step 4: Greedy Selection**

The token with the highest prediction score is selected using `argmax()`.

**Step 5: Append the Predicted Word**

The selected token is added to the caption sequence and used as input for the next generation step.

**Step 6: Stop Generation**

Generation stops when:

- `<END>` is predicted.
- `<PAD>` is predicted.
- Maximum generation length of 38 is reached.

**Step 7: Convert Token IDs into Words**

The generated token IDs are mapped back into words using `id_to_word`.

Special tokens are removed to produce the final caption.

This implementation uses greedy decoding, not beam search.

### Example from the Notebook

Test image:

`1000268201_693b08cb0e.jpg`

Generated caption:

`two girls are standing on a wooden bench.`

The notebook also displays the five human-written reference captions for this image to allow qualitative comparison.

## 11. BLEU Evaluation

BLEU stands for **Bilingual Evaluation Understudy**.

It is an evaluation metric used to measure the similarity between generated text and human-written reference text.

In this project, BLEU evaluates the captions generated for the Flickr8k test images.

### Why BLEU Is Used

An image can have multiple valid descriptions.

For example, an image containing a dog might have reference captions such as:

- A dog is running through the grass.
- A brown dog runs in a green field.
- A dog is playing outside.

A generated caption does not need to match one reference sentence exactly.

BLEU measures the overlap of word sequences between the generated caption and the available reference captions.

### Step 1: Prepare Reference Captions

The test captions are grouped by image filename.

Each test image has five human-written reference captions.

The reference captions are converted into lowercase word lists.

The `reference_map` dictionary stores the five references associated with each test image.

Actual output:

- Test images: 1,091
- References per image: 5

### Step 2: Generate Test Predictions

The trained Transformer Decoder generates one caption for every test image.

The predictions are stored in the `all_predictions` dictionary.

Actual output:

`Total predictions: 1091`

### Step 3: Prepare BLEU Inputs

Two collections are created:

**References:** Five human-written captions for each test image.

**Hypotheses:** One generated caption for each test image.

The image order is kept consistent so that each generated caption is compared with the correct five references.

### Step 4: Calculate BLEU-1 to BLEU-4

The notebook uses NLTK's `corpus_bleu()` function with `SmoothingFunction().method1`.

| Metric | N-gram Overlap | Meaning |
|---|---|---|
| BLEU-1 | Unigrams | Individual word overlap |
| BLEU-2 | Up to bigrams | One-word and two-word sequence overlap |
| BLEU-3 | Up to trigrams | Word sequence overlap up to three words |
| BLEU-4 | Up to four-grams | Word sequence overlap up to four words |

### Understanding N-grams

An n-gram is a sequence of consecutive words.

Example generated caption:

`a dog is running`

Reference caption:

`a dog is playing`

Unigrams:

- a
- dog
- is
- running

Bigrams:

- a dog
- dog is
- is running

Trigrams:

- a dog is
- dog is running

Four-gram:

- a dog is running

BLEU checks how many of these sequences also occur in the reference captions.

### Smoothing

Higher-order n-grams may not appear in any reference caption.

The project uses `SmoothingFunction().method1` to avoid zero precision problems for such cases.

### Corpus-Level BLEU

The notebook uses `corpus_bleu`, which evaluates the complete collection of generated test captions and their corresponding references.

It does not simply average individual image-level BLEU scores.

### Actual BLEU Results

These are the actual results printed by the final evaluation cell in the executed notebook.

| Evaluation Metric | Score |
|---|---:|
| BLEU-1 | **0.5067** |
| BLEU-2 | **0.3510** |
| BLEU-3 | **0.2343** |
| BLEU-4 | **0.1557** |

The scores show the degree of word and n-gram overlap between the generated captions and the human-written references.

BLEU-1 measures individual word overlap, while BLEU-4 evaluates longer word sequences.

**Evaluation summary:** 1,091 test images, five reference captions per image, and one generated caption per image.

## 12. Streamlit Web Application

The trained model is deployed through an interactive Streamlit application.

Users can upload an image and receive an automatically generated caption.

### Application Workflow

1. The user opens the Streamlit application.
2. The user uploads an image in JPG, JPEG or PNG format.
3. The uploaded image is displayed on the interface.
4. The user clicks the Generate Caption button.
5. The image is converted to RGB format.
6. The image is preprocessed using the pretrained ViT transformation.
7. ViT extracts visual patch features.
8. The trained Transformer Decoder loads its checkpoint and generates a caption.
9. The generated caption is displayed on the application.

### Model Loading

The application uses Streamlit's `st.cache_resource` to cache the vocabulary and model resources.

The pretrained ViT-B/16 ImageNet weights are loaded through Torchvision.

If these weights are not already available locally, they may be downloaded automatically during the first application run.

The trained Transformer Decoder checkpoint is loaded separately from the `model` directory.

### Run the Application

```bash
streamlit run app.py
```

Open the application:

`http://localhost:8501`

## 13. Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Computer Vision | Torchvision |
| Image Encoder | Vision Transformer (ViT-B/16) |
| Text Generation | Transformer Decoder |
| Dataset | Flickr8k |
| Data Processing | Pandas, NumPy |
| Image Processing | Pillow |
| Evaluation | NLTK |
| Visualization | Matplotlib |
| Web Application | Streamlit |
| Development Environment | Google Colab, VS Code |

## 14. Project Directory Structure

```text
image_caption_generation_vit_transformer/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── Image_caption_generation_using_vision_transformer_and_transformer(4).ipynb
│
├── dataset/
│   └── archive(4).zip
│
├── model/
│   ├── best_vit_transformer.pth
│   ├── training_history.json
│   ├── vit_transformer_model.pth
│   └── vocabulary.json
│
├── preprocessing/
│   ├── processed_captions.pkl
│   └── vocabulary.json
│
└── results/
    ├── Screenshot 1
    └── Screenshot 2
```

### Important Files

| File/Folder | Purpose |
|---|---|
| `app.py` | Streamlit application and inference pipeline |
| `.ipynb` | Complete preprocessing, feature extraction, training and evaluation implementation |
| `dataset/` | Original Flickr8k dataset archive |
| `model/best_vit_transformer.pth` | Best decoder checkpoint selected using validation loss |
| `model/vit_transformer_model.pth` | Saved decoder state dictionary |
| `model/training_history.json` | Training and validation loss history |
| `model/vocabulary.json` | Vocabulary mapping used by the application |
| `preprocessing/processed_captions.pkl` | Processed caption data |
| `preprocessing/vocabulary.json` | Saved vocabulary mapping |
| `results/` | Application screenshots |

The original Flickr8k dataset ZIP is kept locally and is not intended to be uploaded to GitHub.

## 15. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/yasaswini-123/image_caption_generation_vit-transformer.git

cd image_caption_generation_vit-transformer
```

### Step 2: Create a Virtual Environment

```bash
python3 -m venv venv

source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Required Model Files

Make sure the following files are available:

```text
model/best_vit_transformer.pth
model/vocabulary.json
```

### Step 5: Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal:

`http://localhost:8501`

Upload an image and click Generate Caption.


## 16. Future Enhancements

- Experiment with beam search for caption generation.
- Fine-tune pretrained vision encoders.
- Explore larger image-caption datasets.
- Experiment with advanced vision-language models.
- Improve caption quality and contextual understanding.
- Deploy the application on a cloud platform.

##  Author

**Balla Yasaswini**

GitHub: https://github.com/yasaswini-123

Project: Image Caption Generation using Vision Transformer and Transformer Decoder
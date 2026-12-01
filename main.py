# %% [Cell 1]
import os, warnings, random
import torch, numpy as np
from pathlib import Path

warnings.filterwarnings("ignore")

# %% [Cell 2]
SEED = 42


def seed_all():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


seed_all()

# %% [Cell 3]

MODEL_DIR = Path("model")
DATA_DIR = Path("flickr8k")

MODEL_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)


# %% [Cell 3]

from transformers import (
    VisionEncoderDecoderModel,
    ViTModel,
    GPT2Config,
    GPT2LMHeadModel,
    AutoTokenizer,
    AutoImageProcessor,
)

os.environ["WANDB_DISABLED"] = "true"

IMG_ENCODER = "google/vit-base-patch16-224-in21k"
TEXT_DECODER = "openai-community/gpt2"


def load_model():

    cache = os.path.join(MODEL_DIR, "vit-gpt")

    # Load existing model
    if os.path.exists(os.path.join(cache, "config.json")):

        model = VisionEncoderDecoderModel.from_pretrained(cache)
        tokenizer = AutoTokenizer.from_pretrained(cache)
        img_processor = AutoImageProcessor.from_pretrained(cache)

        return {
            "model": model,
            "tokenizer": tokenizer,
            "img_processor": img_processor,
        }

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(TEXT_DECODER)

    # GPT-2 uses EOS as PAD
    tokenizer.pad_token = tokenizer.eos_token

    # Load ViT encoder
    encoder = ViTModel.from_pretrained(IMG_ENCODER)

    # Configure GPT-2 decoder
    decoder_config = GPT2Config.from_pretrained(TEXT_DECODER)

    decoder_config.is_decoder = True
    decoder_config.add_cross_attention = True

    decoder_config.bos_token_id = tokenizer.bos_token_id
    decoder_config.eos_token_id = tokenizer.eos_token_id
    decoder_config.pad_token_id = tokenizer.pad_token_id

    decoder = GPT2LMHeadModel.from_pretrained(
        TEXT_DECODER,
        config=decoder_config,
    )

    # Create encoder-decoder model
    model = VisionEncoderDecoderModel(
        encoder=encoder,
        decoder=decoder,
    )

    # Configure model
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.vocab_size = model.config.decoder.vocab_size  # type: ignore

    # Configure generation
    model.generation_config.decoder_start_token_id = tokenizer.bos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id

    # Load image processor
    img_processor = AutoImageProcessor.from_pretrained(IMG_ENCODER)

    # Save everything
    model.save_pretrained(cache)
    tokenizer.save_pretrained(cache)
    img_processor.save_pretrained(cache)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "img_processor": img_processor,
    }


model, tokenizer, img_processor = load_model().values()

# %% [Cell 4]

print("\n===== TOKENIZER =====")
print("Tokenizer class:", tokenizer.__class__.__name__)
print("Vocabulary size:", tokenizer.vocab_size)

print("PAD token:", tokenizer.pad_token)
print("EOS token:", tokenizer.eos_token)
print("BOS token:", tokenizer.bos_token)
print("UNK token:", tokenizer.unk_token)

print("PAD token ID:", tokenizer.pad_token_id)
print("EOS token ID:", tokenizer.eos_token_id)
print("BOS token ID:", tokenizer.bos_token_id)
print("UNK token ID:", tokenizer.unk_token_id)

# %% [Cell 5]

print("\n===== MODEL CONFIG =====")
print("Model class:", model.__class__.__name__)
print("Encoder-decoder:", model.config.is_encoder_decoder)
print("Model EOS token ID", model.config.eos_token_id)
print("Model decoder start token ID", model.config.decoder_start_token_id)
print("Model Pad token ID", model.config.pad_token_id)

# %% [Cell 6]

print("\n===== DECODER CONFIG =====")
print("Decoder class:", model.decoder.__class__.__name__)
print("Hidden size:", model.config.decoder.hidden_size)
print("Number of layers:", model.config.decoder.n_layer)
print("Number of attention heads:", model.config.decoder.n_head)
print("Is decoder:", model.config.decoder.is_decoder)
print("Cross attention enabled:", model.config.decoder.add_cross_attention)
print("Decoder vocabulary size:", model.config.decoder.vocab_size)

# %% [Cell 7]

print("\n===== IMAGE PROCESSOR =====")
print("Processor class:", img_processor.__class__.__name__)
print("Image size:", img_processor.size)
print("Image mean:", img_processor.image_mean)
print("Image std:", img_processor.image_std)
print("Rescale factor:", img_processor.rescale_factor)

# %% [Cell 8]

print("\n===== MODEL PARAMETERS =====")

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Non-trainable parameters: {total_params - trainable_params:,}")

# %% [Cell 9]

from datasets import load_dataset, load_from_disk


def load_data(name: str, size: int):

    data_path = os.path.join(DATA_DIR, name)

    # Load from local cache
    if os.path.exists(data_path):
        return load_from_disk(data_path).select(range(size))  # type: ignore

    # Download the requested split
    ds = load_dataset("intro/flickr8k", split=name).select(range(size))

    # Save locally
    ds.save_to_disk(data_path)

    return ds


# %% [Cell 10]

from PIL.JpegImagePlugin import JpegImageFile


def concat_captions(examples):
    examples["captions"] = [
        [examples[f"caption_{i}"][j] for i in range(5)]
        for j in range(len(examples["image"]))
    ]

    return examples


def feature_extract(images: list[JpegImageFile]):
    inputs = img_processor(
        images=images,
        return_tensors="np",
    ).pixel_values

    return inputs


def feature_preprocess(examples, max_target_length: int):

    # 1. Extract image features
    pixel_values = feature_extract(examples["image"])

    repeated_pixel_values = []
    captions = []

    # 2. Create image-caption pairs
    for pv, img_caps in zip(pixel_values, examples["captions"]):
        for caption in img_caps:
            repeated_pixel_values.append(pv)

            # Append EOS token
            captions.append(caption + tokenizer.eos_token)

    # 4. Tokenize captions
    tokens = tokenizer(
        captions,
        truncation=True,
        padding="max_length",
        max_length=max_target_length,
        return_tensors="np",
    )

    attention_mask = tokens["attention_mask"]

    # 5. Prepare labels
    labels = tokens["input_ids"].copy()
    labels[attention_mask == 0] = -100

    return {
        "pixel_values": repeated_pixel_values,
        "labels": labels,
        "decoder_attention_mask": attention_mask,
    }


# %% [Cell 11]

train_dataset = load_data("train", 100)
val_dataset = load_data("dev", 50)
test_dataset = load_data("test", 25)

# %% [Cell 12]

print("Dataset:", train_dataset)
print("Number of rows:", len(train_dataset))
print("Columns:", train_dataset.column_names)

print("\nFirst sample:")
print(train_dataset[0])

print("\nImage type:", type(train_dataset[0]["image"]))
print("Image size:", train_dataset[0]["image"].size)
print("Image mode:", train_dataset[0]["image"].mode)

# %% [Cell 13]

train_dataset = train_dataset.map(
    concat_captions,
    batched=True,
    batch_size=64,
)

val_dataset = val_dataset.map(
    concat_captions,
    batched=True,
    batch_size=64,
)

test_dataset = test_dataset.map(
    concat_captions,
    batched=True,
    batch_size=64,
)

# %% [Cell 14]

print("Dataset:", train_dataset)
print("Number of rows:", len(train_dataset))
print("Columns:", train_dataset.column_names)

print("\nCaptions of first image:")
for i, caption in enumerate(train_dataset[0]["captions"], start=1):
    print(f"Caption {i}: {caption}")

print("\nNumber of captions per image:", len(train_dataset[0]["captions"]))

# %% [Cell 15]

train_dataset = train_dataset.map(
    feature_preprocess,
    batched=True,
    batch_size=4,
    fn_kwargs={"max_target_length": 64},
    remove_columns=train_dataset.column_names,
)
val_dataset = val_dataset.map(
    feature_preprocess,
    batched=True,
    batch_size=4,
    fn_kwargs={"max_target_length": 64},
    remove_columns=val_dataset.column_names,
)
test_dataset = test_dataset.map(
    feature_preprocess,
    batched=True,
    batch_size=4,
    fn_kwargs={"max_target_length": 64},
    remove_columns=test_dataset.column_names,
)

# %% [Cell 16]

print("Dataset:", train_dataset)
print("Number of rows:", len(train_dataset))
print("Columns:", train_dataset.column_names)

print("\nTrain Dataset features:")
print(train_dataset.features)

# %% [Cell 17]

sample = train_dataset[0]

print("\n========== FIRST PROCESSED SAMPLE ==========")

print("Available keys:", sample.keys())

# Image
print("\nPixel values:")
print("Shape:", np.asarray(sample["pixel_values"]).shape)
print("Data type:", np.asarray(sample["pixel_values"]).dtype)
print("Min value:", np.asarray(sample["pixel_values"]).min())
print("Max value:", np.asarray(sample["pixel_values"]).max())

# Labels (Input IDs)
print("\nLabels:")
print("Shape:", np.asarray(sample["labels"]).shape)
print("Data type:", np.asarray(sample["labels"]).dtype)
print(np.asarray(sample["labels"]))

# Attention Mask
print("\nAttention mask:")
print("Shape:", np.asarray(sample["decoder_attention_mask"]).shape)
print("Data type:", np.asarray(sample["decoder_attention_mask"]).dtype)
print((np.asarray(sample["decoder_attention_mask"])))

print((np.asarray(sample["labels"]) != -100).sum())
print((np.asarray(sample["decoder_attention_mask"]) == 1).sum())

# %% [Cell 18]

train_dataset.set_format(type="torch", columns=train_dataset.column_names)
val_dataset.set_format(type="torch", columns=val_dataset.column_names)
test_dataset.set_format(type="torch", columns=val_dataset.column_names)

# %% [Cell 19]

sample = train_dataset[0]

for key, value in sample.items():
    print(
        key,
        type(value),
        value.shape,
        value.dtype,
    )
print()
print(sample["pixel_values"])
print(sample["labels"])
print(sample["decoder_attention_mask"])

# %% [Cell 20]

import evaluate

bleu = evaluate.load("bleu")


def compute_metrics(val_preds):
    predictions, labels = val_preds

    # Convert generated token IDs into text
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    # Replace -100 with pad token ID before decoding
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)

    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    references = [[caption] for caption in decoded_labels]

    result = bleu.compute(predictions=decoded_preds, references=references)

    return {"bleu": result["bleu"]}  # type: ignore


# %% [Cell 21]

from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, default_data_collator

OUTPUT_DIR = "train_args"

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    # Training
    num_train_epochs=3,
    per_device_train_batch_size=1,
    learning_rate=5e-5,
    weight_decay=0.01,
    # Evaluation
    eval_strategy="epoch",
    per_device_eval_batch_size=1,
    predict_with_generate=False,
    # Saving
    save_strategy="epoch",
    save_total_limit=2,
    # Logging
    logging_strategy="steps",
    logging_steps=50,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,  # type: ignore
    data_collator=default_data_collator,
    compute_metrics=compute_metrics,
)

# %% [Cell 22]

trainer.train()

# %%

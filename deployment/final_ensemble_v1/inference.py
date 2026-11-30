
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import (
    prepare_tweet_for_transformer,
    prepare_cardiff_tweet,
)


class DisasterResponseClassifier:
    """
    Disaster Response Classifier.

    model_type:
        "ensemble" : Original BERTweet + B8 + B11
        "original" : Original BERTweet standalone
    """

    def __init__(self, model_type="ensemble", device=None):
        if model_type not in ("ensemble", "original"):
            raise ValueError(
                "model_type must be either 'ensemble' or 'original'."
            )

        self.model_type = model_type
        self.root = Path(__file__).resolve().parent

        with open(
            self.root / "deployment_config.json",
            encoding="utf-8"
        ) as f:
            self.config = json.load(f)

        with open(
            self.root / self.config["labels_path"],
            encoding="utf-8"
        ) as f:
            label_data = json.load(f)

        self.id2label = {
            int(index): label
            for index, label in label_data["id2label"].items()
        }

        self.num_classes = len(self.id2label)

        if self.num_classes != 10:
            raise ValueError(
                f"Expected 10 labels, found {self.num_classes}."
            )

        self.max_length = self.config["ensemble"]["max_length"]

        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.models = {}
        self.tokenizers = {}

        if self.model_type == "original":
            self.model_names = ["original_bertweet"]
        else:
            self.model_names = [
                "original_bertweet",
                "b8_bertweet",
                "b11_cardiff_roberta"
            ]

        self._load_models()

    def _load_models(self):
        model_configs = self.config["ensemble"]["models"]

        for name in self.model_names:
            model_info = model_configs[name]

            model_path = self.root / model_info["model_path"]
            tokenizer_path = self.root / model_info["tokenizer_path"]

            if not model_path.is_dir():
                raise FileNotFoundError(
                    f"Model directory not found: {model_path}"
                )

            if not tokenizer_path.is_dir():
                raise FileNotFoundError(
                    f"Tokenizer directory not found: {tokenizer_path}"
                )

            tokenizer_kwargs = {"local_files_only": True}

            if name in ("original_bertweet", "b8_bertweet"):
                tokenizer_kwargs["normalization"] = True

            tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_path),
                **tokenizer_kwargs
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                str(model_path),
                local_files_only=True,
                use_safetensors=True
            )

            if model.config.num_labels != self.num_classes:
                raise ValueError(
                    f"{name} has {model.config.num_labels} output labels; "
                    f"expected {self.num_classes}."
                )

            model.to(self.device)
            model.eval()

            self.tokenizers[name] = tokenizer
            self.models[name] = model

            parameter_count = sum(
                parameter.numel()
                for parameter in model.parameters()
            )

            print(
                f"Loaded {name} | device={self.device} | "
                f"parameters={parameter_count:,}"
            )

    def _preprocess(self, text, model_name):
        if model_name == "b11_cardiff_roberta":
            return prepare_cardiff_tweet(text)

        return prepare_tweet_for_transformer(text)

    def _model_probabilities(self, text, model_name):
        tokenizer = self.tokenizers[model_name]
        model = self.models[model_name]

        cleaned_text = self._preprocess(text, model_name)

        inputs = tokenizer(
            cleaned_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            logits = model(**inputs).logits
            probabilities = torch.softmax(logits, dim=-1)[0]

        return probabilities.detach().cpu()

    def predict(self, text):
        """Predict the disaster-response category for one message."""
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        if self.model_type == "original":
            final_probabilities = self._model_probabilities(
                text, "original_bertweet"
            )
        else:
            model_configs = self.config["ensemble"]["models"]
            final_probabilities = torch.zeros(self.num_classes)

            for name in self.model_names:
                weight = float(model_configs[name]["weight"])
                probabilities = self._model_probabilities(
                    text, name
                )
                final_probabilities += weight * probabilities

        predicted_id = int(torch.argmax(final_probabilities).item())

        probability_dict = {
            self.id2label[index]: float(
                final_probabilities[index].item()
            )
            for index in range(self.num_classes)
        }

        return {
            "model_type": self.model_type,
            "predicted_class_id": predicted_id,
            "predicted_label": self.id2label[predicted_id],
            "confidence": float(
                final_probabilities[predicted_id].item()
            ),
            "probabilities": probability_dict
        }

    def predict_batch(self, texts):
        """Predict categories for a list of messages."""
        if not isinstance(texts, (list, tuple)):
            raise TypeError("texts must be a list or tuple of strings.")

        return [self.predict(text) for text in texts]

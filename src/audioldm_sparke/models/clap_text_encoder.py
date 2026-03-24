"""
CLAP Text Encoder for AudioLDM.
Wrapper around LAION-CLAP model for text encoding.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union, Any
from transformers import CLIPTokenizer
import logging

try:
    from laion_clap import CLAP_Module
except ImportError:
    CLAP_Module = None
    logger = logging.getLogger(__name__)
    logger.warning("LAION-CLAP not installed. Please install with: pip install laion-clap")

from ..settings import *


class CLAPTextEncoder(nn.Module):
    """
    CLAP text encoder for AudioLDM.
    Encodes text prompts into embeddings compatible with AudioLDM.
    """

    def __init__(
        self,
        model_path: str = CLAP_MODEL_PATH,
        enable_fusion: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()

        if CLAP_Module is None:
            raise ImportError(
                "LAION-CLAP is required for CLAPTextEncoder. "
                "Install with: pip install laion-clap"
            )

        self.device = device
        self.model_path = model_path
        self.enable_fusion = enable_fusion

        # Load CLAP model
        self.clap_model = CLAP_Module(
            enable_fusion=enable_fusion,
            device=device,
            amodel='HTSAT-tiny' if not enable_fusion else 'HTSAT-base'
        )

        self.clap_model.load_ckpt(model_path)
        self.clap_model.eval()

        # CLAP embedding dimensions
        self.text_embedding_dim = 512  # CLAP text embedding dimension
        self.projection_dim = TEXT_EMBEDDING_DIM  # AudioLDM text embedding dimension

        # Projection layer to match AudioLDM dimensions
        self.text_projection = nn.Linear(
            self.text_embedding_dim,
            self.projection_dim,
            bias=False
        )

        # Initialize projection weights
        nn.init.normal_(self.text_projection.weight, std=0.02)

        # Tokenizer (using CLIP tokenizer as CLAP uses similar tokenization)
        self.tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch32")

    def encode_text(
        self,
        text: Union[str, List[str]],
        return_dict: bool = True,
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Encode text prompt(s) to embeddings.

        Args:
            text: Text prompt(s) to encode
            return_dict: Whether to return dict or tensor

        Returns:
            Text embeddings
        """
        if isinstance(text, str):
            text = [text]

        # Get CLAP text embeddings
        with torch.no_grad():
            clap_embeddings = self.clap_model.get_text_embedding(text)

        # Convert to tensor if needed
        if isinstance(clap_embeddings, list):
            clap_embeddings = torch.stack(clap_embeddings)

        clap_embeddings = clap_embeddings.to(self.device)

        # Project to AudioLDM embedding space
        text_embeddings = self.text_projection(clap_embeddings)

        # Add positional embeddings if needed
        # AudioLDM expects (batch_size, seq_len, embed_dim)
        # CLAP gives (batch_size, embed_dim), so we add sequence dimension
        text_embeddings = text_embeddings.unsqueeze(1)  # (batch_size, 1, embed_dim)

        if return_dict:
            return {
                "text_embeddings": text_embeddings,
                "clap_embeddings": clap_embeddings,
            }
        else:
            return text_embeddings

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass for compatibility with transformers interface.

        Args:
            input_ids: Tokenized input IDs
            attention_mask: Attention mask
            **kwargs: Additional arguments

        Returns:
            Text embeddings
        """
        if input_ids is not None:
            # Decode tokens to text
            texts = self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)
            return self.encode_text(texts, return_dict=False)
        else:
            raise ValueError("Either input_ids or text must be provided")

    def get_text_features(
        self,
        text: Union[str, List[str]],
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Get normalized text features for similarity computation.

        Args:
            text: Text prompt(s)
            normalize: Whether to L2 normalize features

        Returns:
            Text features
        """
        embeddings = self.encode_text(text, return_dict=False)

        if normalize:
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=-1)

        return embeddings

    def compute_text_similarity(
        self,
        text1: Union[str, List[str]],
        text2: Union[str, List[str]],
    ) -> torch.Tensor:
        """
        Compute cosine similarity between text embeddings.

        Args:
            text1: First text prompt(s)
            text2: Second text prompt(s)

        Returns:
            Similarity scores
        """
        features1 = self.get_text_features(text1)
        features2 = self.get_text_features(text2)

        # Compute cosine similarity
        similarity = torch.cosine_similarity(features1, features2, dim=-1)

        return similarity

    @property
    def config(self) -> Dict[str, Any]:
        """Get model configuration."""
        return {
            "model_type": "clap_text_encoder",
            "text_embedding_dim": self.text_embedding_dim,
            "projection_dim": self.projection_dim,
            "enable_fusion": self.enable_fusion,
            "model_path": self.model_path,
        }

    def save_pretrained(self, save_directory: str) -> None:
        """
        Save the model to a directory.

        Args:
            save_directory: Directory to save the model
        """
        import os
        os.makedirs(save_directory, exist_ok=True)

        # Save projection layer
        torch.save(self.text_projection.state_dict(), os.path.join(save_directory, "text_projection.pt"))

        # Save configuration
        import json
        config = self.config
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs) -> "CLAPTextEncoder":
        """
        Load model from pretrained weights.

        Args:
            model_path: Path to pretrained model
            **kwargs: Additional arguments

        Returns:
            Loaded CLAPTextEncoder
        """
        import os
        import json

        # Load configuration
        config_path = os.path.join(model_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                config = json.load(f)
        else:
            config = {}

        # Create model
        model = cls(**{**config, **kwargs})

        # Load projection weights
        projection_path = os.path.join(model_path, "text_projection.pt")
        if os.path.exists(projection_path):
            model.text_projection.load_state_dict(torch.load(projection_path))

        return model

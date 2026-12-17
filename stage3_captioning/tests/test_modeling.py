#!/usr/bin/env python3

import importlib.util
import sys
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))
HAS_TORCH = importlib.util.find_spec("torch") is not None

@unittest.skipUnless(HAS_TORCH, "torch is required")
class ModelingContractTests(unittest.TestCase):
    def test_training_batch_masks_prefix_and_prompt(self):
        import torch

        from modeling import SoftPromptProjector, build_training_batch

        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 1

            def __call__(self, text, **kwargs):
                return {"input_ids": [2, 3]}

        class Embedding(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.randn(10, 8))
                self.embedding_dim = 8

            def forward(self, token_ids):
                return self.weight[token_ids]

        class FakeLanguageModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embeddings = Embedding()

            def get_input_embeddings(self):
                return self.embeddings

        projector = SoftPromptProjector(
            input_dim=6,
            hidden_dim=16,
            output_dim=8,
            prefix_tokens=4,
        )
        inputs, attention_mask, labels = build_training_batch(
            projector,
            Tokenizer(),
            FakeLanguageModel(),
            torch.randn(2, 6),
            ["a", "b"],
            torch.tensor([2, 3]),
            torch.device("cpu"),
            max_length=8,
        )
        self.assertEqual(tuple(inputs.shape), (2, 9, 8))
        self.assertEqual(tuple(attention_mask.shape), (2, 9))
        self.assertEqual(tuple(labels.shape), (2, 9))
        self.assertTrue((labels[:, :6] == -100).all())
        self.assertEqual(
            projector.config(),
            {
                "input_dim": 6,
                "hidden_dim": 16,
                "output_dim": 8,
                "prefix_tokens": 4,
            },
        )

if __name__ == "__main__":
    unittest.main()

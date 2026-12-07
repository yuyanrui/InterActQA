import unittest

try:
    import torch
except ImportError:
    torch = None

from training.interactr1.batching import batch_sft_inputs, padded_sft_tokens
from training.interactr1.train import response_logps, with_completion


@unittest.skipIf(torch is None, "PyTorch required")
class BatchTests(unittest.TestCase):
    def examples(self):
        result = []
        for ids, response in [([1, 2, 3], [4, 5]), ([2, 6], [7, 8, 9])]:
            prompt = {
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                "pixel_values": torch.ones(len(ids), 4),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
            }
            result.append(({}, True, prompt, torch.tensor([response]), None))
        return result

    def test_pack_preserves_images_prompt_response_boundary_and_masks(self):
        examples = self.examples()
        packed, targets, mask = batch_sft_inputs(examples, 0)
        self.assertEqual(
            packed["input_ids"].tolist(), [[1, 2, 3, 4, 5, 0], [0, 2, 6, 7, 8, 9]]
        )
        self.assertEqual(
            packed["attention_mask"].tolist(), [[1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1]]
        )
        self.assertEqual(mask.tolist(), [[1, 1, 0], [1, 1, 1]])
        self.assertEqual(packed["pixel_values"].shape[0], 5)
        self.assertEqual(packed["image_grid_thw"].shape[0], 2)
        self.assertEqual(padded_sft_tokens(examples), 12)

    def test_batched_token_mean_and_gradients_match_separate_examples(self):
        from types import SimpleNamespace

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(12, 8)
                self.output = torch.nn.Linear(8, 12)

            def forward(self, input_ids, attention_mask, logits_to_keep, **kwargs):
                # A deterministic causal model that respects left padding.
                hidden = (
                    self.embedding(input_ids) * attention_mask.unsqueeze(-1)
                ).cumsum(1)
                return SimpleNamespace(logits=self.output(hidden[:, -logits_to_keep:]))

        torch.manual_seed(7)
        model = Model()
        examples = self.examples()
        separate = (
            sum(
                -response_logps(
                    model, with_completion(item[2], item[3]), item[3].shape[-1]
                ).mean()
                for item in examples
            )
            / 2
        )
        separate.backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        packed, targets, mask = batch_sft_inputs(examples, 0)
        logps = response_logps(model, packed, targets.shape[-1])
        batched = (-(logps * mask).sum(-1) / mask.sum(-1)).mean()
        torch.testing.assert_close(batched, separate)
        batched.backward()
        for parameter, expected in zip(model.parameters(), gradients):
            torch.testing.assert_close(parameter.grad, expected)

    def test_unknown_processor_fields_are_not_silently_discarded(self):
        examples = self.examples()
        examples[0][2]["unsupported_positions"] = torch.zeros(1)
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            batch_sft_inputs(examples, 0)

    def test_native_qwen_multimodal_loss_and_gradients_match_with_different_image_grids(
        self,
    ):
        from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

        torch.manual_seed(17)
        config = Qwen2_5_VLConfig(
            text_config={
                "vocab_size": 128,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000,
                    "mrope_section": [1, 1, 2],
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_heads": 4,
                "out_hidden_size": 32,
                "patch_size": 14,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "fullatt_block_indexes": [0],
            },
            image_token_id=121,
            video_token_id=122,
            vision_start_token_id=119,
            vision_end_token_id=120,
            pad_token_id=0,
        )
        config._attn_implementation = "eager"
        model = Qwen2_5_VLForConditionalGeneration(config).eval()
        examples = []
        for ids, response, grid in [
            ([1, 119, 121, 120, 2], [4, 5], [1, 2, 2]),
            ([119, 121, 121, 120, 6, 7, 8], [7, 8, 9], [1, 2, 4]),
        ]:
            prompt = {
                "input_ids": torch.tensor([ids]),
                "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
                "pixel_values": torch.randn(
                    grid[0] * grid[1] * grid[2], 3 * 2 * 14 * 14
                ),
                "image_grid_thw": torch.tensor([grid]),
            }
            examples.append(({}, True, prompt, torch.tensor([response]), None))
        losses = torch.stack(
            [
                -response_logps(
                    model, with_completion(item[2], item[3]), item[3].shape[-1]
                ).mean()
                for item in examples
            ]
        )
        losses.mean().backward()
        gradients = {
            name: p.grad.clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
        model.zero_grad()
        packed, targets, mask = batch_sft_inputs(examples, 0)
        logps = response_logps(model, packed, targets.shape[-1])
        batched = -(logps * mask).sum(-1) / mask.sum(-1)
        torch.testing.assert_close(batched, losses, rtol=1e-5, atol=1e-5)
        batched.mean().backward()
        for name, p in model.named_parameters():
            if name in gradients:
                torch.testing.assert_close(
                    p.grad, gradients[name], rtol=1e-4, atol=1e-5
                )


if __name__ == "__main__":
    unittest.main()

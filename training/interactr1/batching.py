"""Batch SFT microsteps without changing the optimizer's example membership.

Prompts are left padded and completions right padded at a shared boundary.
Packed Qwen image patches/grid rows are concatenated in sample order. Each
example retains its own token-mean loss, preserving the original global mean.
"""


def batch_sft_inputs(examples, pad_token_id):
    import torch

    prompts = [item[2] for item in examples]
    responses = [item[3] for item in examples]
    prompt_length = max(item["input_ids"].shape[-1] for item in prompts)
    response_length = max(item.shape[-1] for item in responses)
    device = responses[0].device
    batch_size = len(examples)
    ids = torch.full(
        (batch_size, prompt_length + response_length),
        pad_token_id,
        dtype=torch.long,
        device=device,
    )
    attention = torch.zeros_like(ids)
    targets = torch.full(
        (batch_size, response_length), pad_token_id, dtype=torch.long, device=device
    )
    response_mask = torch.zeros_like(targets, dtype=torch.float32)
    result = {"input_ids": ids, "attention_mask": attention}
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in prompts[0]:
            result[key] = torch.zeros_like(ids)
    for index, (prompt, response) in enumerate(zip(prompts, responses)):
        plen, rlen = prompt["input_ids"].shape[-1], response.shape[-1]
        ids[index, prompt_length - plen : prompt_length] = prompt["input_ids"][0]
        ids[index, prompt_length : prompt_length + rlen] = response[0]
        attention[index, prompt_length - plen : prompt_length] = prompt[
            "attention_mask"
        ][0]
        attention[index, prompt_length : prompt_length + rlen] = 1
        targets[index, :rlen] = response[0]
        response_mask[index, :rlen] = 1
        for key in ("token_type_ids", "mm_token_type_ids"):
            if key in result:
                result[key][index, prompt_length - plen : prompt_length] = prompt[key][
                    0
                ]
    for key in ("pixel_values", "image_grid_thw"):
        if key in prompts[0]:
            result[key] = torch.cat([prompt[key] for prompt in prompts], dim=0)
    # Other model inputs require explicit support rather than silently dropping
    # fields that could change positions or multimodal semantics.
    known = {
        "input_ids",
        "attention_mask",
        "pixel_values",
        "image_grid_thw",
        "token_type_ids",
        "mm_token_type_ids",
    }
    unknown = set().union(*(set(prompt) for prompt in prompts)) - known
    if unknown:
        raise ValueError(f"Unsupported packed SFT processor inputs: {unknown}")
    return result, targets, response_mask


def padded_sft_tokens(examples):
    return len(examples) * (
        max(item[2]["input_ids"].shape[-1] for item in examples)
        + max(item[3].shape[-1] for item in examples)
    )

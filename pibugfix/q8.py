"""Linear layers that store weights exactly as llama.cpp's Q8_0 format does.

The sampler runs a Q8_0 file. Training on the same rounded weights means both sides are the same model, which
bitsandbytes cannot offer: NF4 rounds differently, and its 8-bit layer needs about 1 GB per 1,000 tokens here.
"""
import torch
from torch import nn

BLOCK = 32


def quantize(weight):
    """Q8_0: each block of 32 values shares one half-precision scale."""
    blocks = weight.float().reshape(weight.shape[0], -1, BLOCK)
    scale = blocks.abs().amax(-1) / 127
    inverse = torch.where(scale > 0, 1 / scale, 0)
    scaled = blocks * inverse[..., None]
    rounded = torch.sign(scaled) * torch.floor(scaled.abs() + 0.5)  # halves away from zero, like C's roundf
    return rounded.to(torch.int8), scale.half()


def dequantize(blocks, scale, dtype=torch.bfloat16):
    return (blocks.to(torch.float32) * scale[..., None].float()).to(dtype).flatten(1)


class FrozenLinear(torch.autograd.Function):
    """x @ W.T with gradient for x only. The full-size weight exists only during each pass, never in between."""

    @staticmethod
    def forward(ctx, x, blocks, scale):
        ctx.blocks, ctx.scale = blocks, scale
        return nn.functional.linear(x, dequantize(blocks, scale, x.dtype))

    @staticmethod
    def backward(ctx, grad):
        return grad @ dequantize(ctx.blocks, ctx.scale, grad.dtype), None, None


class Q8Linear(nn.Linear):
    """Subclasses nn.Linear so that PEFT attaches LoRA to it as usual."""

    def __init__(self, linear, device):
        nn.Module.__init__(self)
        assert linear.bias is None
        self.in_features, self.out_features, self.bias = linear.in_features, linear.out_features, None
        blocks, scale = quantize(linear.weight.data.to(device))
        self.register_buffer("blocks", blocks, persistent=False)
        self.register_buffer("scale", scale, persistent=False)
        # PEFT reads the device and dtype from here.
        self.weight = nn.Parameter(torch.empty(0, device=device, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x):
        return FrozenLinear.apply(x.to(torch.bfloat16), self.blocks, self.scale)


class Q8Head(nn.Module):
    """The output layer, sharing the embedding's rounded table and using it a slice of the vocabulary at a time."""

    def __init__(self, embedding):
        super().__init__()
        self.embedding = [embedding]  # in a list so that it is not registered twice

    def forward(self, x):
        table = self.embedding[0]
        parts = zip(table.blocks.split(16384), table.scale.split(16384))
        return torch.cat([FrozenLinear.apply(x.to(torch.bfloat16), b, s) for b, s in parts], dim=-1)


class Q8Embedding(nn.Module):
    def __init__(self, embedding, device):
        super().__init__()
        parts = [quantize(rows.to(device)) for rows in embedding.weight.data.split(8192)]
        self.register_buffer("blocks", torch.cat([p[0] for p in parts]), persistent=False)
        self.register_buffer("scale", torch.cat([p[1] for p in parts]), persistent=False)

    def forward(self, ids):
        rows = dequantize(self.blocks[ids.flatten()], self.scale[ids.flatten()])
        return rows.view(*ids.shape, -1)


def quantize_model(model, device):
    """Quantize the embedding, the output layer tied to it, and every linear layer, then move the model."""
    assert model.config.tie_word_embeddings
    embedding = Q8Embedding(model.get_input_embeddings(), device)
    model.set_input_embeddings(embedding)
    model.set_output_embeddings(Q8Head(embedding))
    for name, module in list(model.named_modules()):
        if type(module) is nn.Linear:
            parent = model.get_submodule(name.rpartition(".")[0])
            setattr(parent, name.rpartition(".")[2], Q8Linear(module, device))
            module.weight = None
    return model.to(device)

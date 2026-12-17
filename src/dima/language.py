"""BEAM projection and interchangeable causal language backends."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .vision import encoder_layer


@dataclass
class TextBatch:
    ids: Tensor
    valid: Tensor
    labels: Tensor


def tokenize_qa(pairs, tokenizer, device, *, max_length=512):
    """Right-pad teacher forcing sequences and supervise only answer + EOS."""
    if type(max_length) is not int or max_length < 3:
        raise ValueError("QA max_length must allow BOS, an answer token and EOS")
    budget = max_length - 2
    ids, labels = [], []
    for question, answer in pairs:
        question_ids = tokenizer.encode(question, add_special_tokens=False)
        answer_ids = tokenizer.encode(answer, add_special_tokens=False)
        if len(question_ids) + len(answer_ids) > budget:
            # Reserve answer space when the question would consume the entire text budget.
            answer_reserve = min(len(answer_ids), (budget + 1) // 2)
            question_ids = question_ids[:budget - answer_reserve]
            answer_ids = answer_ids[:budget - len(question_ids)]
        prompt = [tokenizer.bos_token_id, *question_ids]
        reply = [*answer_ids, tokenizer.eos_token_id]
        ids.append(torch.tensor(prompt + reply))
        labels.append(torch.tensor([-100] * len(prompt) + reply))
    ragged_valid = [torch.ones_like(row, dtype=torch.bool) for row in ids]
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return TextBatch(
        nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=pad).to(device),
        nn.utils.rnn.pad_sequence(ragged_valid, batch_first=True).to(device),
        nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100).to(device),
    )


class ByteTokenizer:
    pad_token_id, bos_token_id, eos_token_id = 0, 1, 2

    def encode(self, text, *, add_special_tokens=False):
        tokens = [value + 3 for value in text.encode("utf-8")]
        return [self.bos_token_id, *tokens, self.eos_token_id] if add_special_tokens else tokens


class QueryBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.self_attention = encoder_layer(width, heads)
        self.cross_attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm = nn.LayerNorm(width)

    def forward(self, queries, scene, padding):
        queries = self.self_attention(queries)
        context, _ = self.cross_attention(queries, scene, scene, key_padding_mask=padding,
                                          need_weights=False)
        return self.norm(queries + context)


class QFormer(nn.Module):
    def __init__(self, in_width, out_width, queries, heads, layers):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(queries, in_width) * 0.02)
        self.blocks = nn.ModuleList(QueryBlock(in_width, heads) for _ in range(layers))
        self.project = nn.Linear(in_width, out_width)

    def forward(self, scene, valid=None):
        padding = None
        if valid is not None:
            # Keep one attention key when every agent slot is empty.
            scene = torch.cat((torch.zeros_like(scene[:, :1]), scene), dim=1)
            padding = torch.cat((valid.any(dim=1, keepdim=True), ~valid), dim=1)
        queries = self.queries.expand(scene.size(0), -1, -1)
        for block in self.blocks:
            queries = block(queries, scene, padding)
        return self.project(queries)


def upsample_tokens(hidden, length):
    """Interpolate along the token sequence while preserving feature channels."""
    return F.interpolate(hidden.transpose(1, 2), size=length, mode="linear",
                         align_corners=False).transpose(1, 2)


@dataclass
class LanguageOutput:
    penultimate: Tensor
    answer_logits: Tensor | None


class LocalLanguage(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.width = config["width"]
        self.gradient_checkpointing = config.get("gradient_checkpointing", False)
        self.tokenizer = ByteTokenizer()
        self.embed = nn.Embedding(259, self.width)
        self.position = nn.Embedding(config["max_tokens"], self.width)
        if config["layers"] < 2:
            raise ValueError("The local language model needs at least two layers")
        self.layers = nn.ModuleList(
            encoder_layer(self.width, config["heads"]) for _ in range(config["layers"])
        )
        self.norm = nn.LayerNorm(self.width)
        self.head = nn.Linear(self.width, 259, bias=False)
        self.head.weight = self.embed.weight

    def forward(self, prefix, text=None):
        hidden = prefix if text is None else torch.cat((prefix, self.embed(text.ids)), dim=1)
        positions = torch.arange(hidden.size(1), device=hidden.device)
        if positions.numel() > self.position.num_embeddings:
            raise ValueError("Combined BEAM and QA sequence exceeds teacher.max_tokens")
        hidden = hidden + self.position(positions)
        mask = positions[None, :] > positions[:, None]
        padding = None if text is None else torch.cat(
            (torch.zeros_like(prefix[..., 0], dtype=torch.bool), ~text.valid), dim=1
        )
        for i, layer in enumerate(self.layers):
            if self.training and self.gradient_checkpointing:
                hidden = checkpoint(layer, hidden, src_mask=mask, src_key_padding_mask=padding,
                                    use_reentrant=False)
            else:
                hidden = layer(hidden, src_mask=mask, src_key_padding_mask=padding)
            if i == len(self.layers) - 2:
                penultimate = hidden
        # Include the last prefix token to predict the first text token.
        logits = None if text is None else self.head(self.norm(hidden[:, prefix.size(1) - 1:-1]))
        return LanguageOutput(penultimate, logits)


class LlavaLanguage(nn.Module):
    """Use the LLaVA checkpoint's language weights with projected BEAM inputs."""

    def __init__(self, config):
        super().__init__()
        try:
            from accelerate import init_empty_weights
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
            from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                                      LlavaForConditionalGeneration)
        except ImportError as exc:
            raise RuntimeError("Install the optional server dependencies with python -m pip install -e '.[server]'") from exc

        model_id = config["model_id"]
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = getattr(torch, config["dtype"])
        options = {"dtype": dtype, "low_cpu_mem_usage": True}
        qlora = config.get("qlora", {})
        quantized = qlora.get("enabled", False)
        if quantized:
            if torch.device(config.get("device", "cuda")).type != "cuda" or not torch.cuda.is_available():
                raise RuntimeError("4-bit QLoRA requires CUDA and pip install -e '.[server,qlora]'")
            try:
                import bitsandbytes  # noqa: F401
            except (ImportError, OSError, RuntimeError) as exc:
                raise RuntimeError("4-bit QLoRA requires a working bitsandbytes CUDA installation") from exc
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type=qlora.get("quant_type", "nf4"),
                bnb_4bit_use_double_quant=qlora.get("double_quant", True),
                bnb_4bit_compute_dtype=getattr(torch, qlora.get("compute_dtype", config["dtype"])),
            )
            options["device_map"] = {"": torch.cuda.current_device()}
        model = LlavaForConditionalGeneration.from_pretrained(model_id, **options)
        text_config = model.config.text_config
        with init_empty_weights():
            decoder = AutoModelForCausalLM.from_config(text_config)
        decoder.model = model.model.language_model
        decoder.lm_head = model.lm_head
        del model
        if quantized:
            decoder.is_loaded_in_4bit = True
            decoder = prepare_model_for_kbit_training(decoder, use_gradient_checkpointing=False)
        if config.get("gradient_checkpointing", False):
            decoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        lora = config["lora"]
        self.width = text_config.hidden_size
        self.decoder = get_peft_model(decoder, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=lora["rank"], lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"], target_modules=lora["target_modules"],
        ))

    def forward(self, prefix, text=None):
        embed = self.decoder.get_input_embeddings()
        prefix = prefix.to(embed.weight.dtype)
        hidden, valid = prefix, None
        if text is not None:
            hidden = torch.cat((prefix, embed(text.ids)), dim=1)
            valid = torch.cat((torch.ones_like(prefix[..., 0], dtype=torch.bool), text.valid), dim=1)
        # Run the underlying text Transformer with active PEFT-injected projections.
        base = self.decoder.get_base_model()
        output = base.model(inputs_embeds=hidden, attention_mask=valid,
                            output_hidden_states=True, use_cache=False, return_dict=True)
        logits = None
        if text is not None:
            logits = base.lm_head(output.last_hidden_state[:, prefix.size(1) - 1:-1])
        return LanguageOutput(output.hidden_states[-2].float(), logits)


def make_language(config):
    return {"local": LocalLanguage, "llava": LlavaLanguage}[config["backend"]](config)

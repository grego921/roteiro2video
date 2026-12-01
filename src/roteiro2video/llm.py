"""LLM pequeno e opcional para refinar os prompts de imagem de cada cena.

Totalmente opcional: scenes.split_into_scenes funciona sem isso (heuristica).
transformers/torch sao importados tardiamente (lazy) para o core nao
depender deles.

Qwen2.5-Instruct e licenciado Apache-2.0 nos tamanhos 0.5B/1.5B/7B/14B/32B (o
0.5B-Instruct e o default aqui, por ser o mais leve). O tamanho 3B usa a
Qwen Research License (uso nao comercial) -- por isso nao e usado como
default; confirme a licenca antes de trocar o modelo (ver DECISIONS.md).
"""
from __future__ import annotations

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

_SYSTEM_PROMPT = (
    "Voce transforma um trecho de narracao em um prompt curto (uma frase, em "
    "ingles, para um modelo de geracao de imagens) descrevendo a cena visualmente. "
    "Responda apenas com o prompt, sem aspas e sem explicacoes."
)


class TransformersPromptLLM:
    """Implementa scenes.PromptLLM usando um modelo pequeno via transformers."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32
        ).to(device)
        self.device = device

    def image_prompt(self, narration_text: str, style_prefix: str) -> str:
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": narration_text},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=60, do_sample=False)
        generated = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        prompt = generated.strip().strip('"')
        if style_prefix:
            prompt = f"{style_prefix}, {prompt}"
        return prompt

    def unload(self) -> None:
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

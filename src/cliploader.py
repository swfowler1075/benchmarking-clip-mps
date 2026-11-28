import os
import time
import torch
import torch.nn.functional as F
from PIL import Image


from transformers import CLIPModel, CLIPProcessor




"""
DEV NOTES — cliploader.py
Role: Pretrained CLIP Inference Engine & Hardware Telemetry
---------------------------------------------------------------------------
- Wraps Hugging Face `CLIPModel` and `CLIPProcessor` (openai/clip-vit-base-patch32).
- Toggles execution between `cpu` (Float32) and Apple Silicon `mps` (Float16/Float32).
- Encodes unseen class text prompts (short labels vs. attribute-enriched descriptions)
  and L2-normalizes embeddings once per run.
- Encodes image batches and computes cosine similarity scaled by `logit_scale`.
- Calls `torch.mps.synchronize()` before/after timed blocks for accurate ms latency
  and reads `torch.mps.current_allocated_memory()` for GPU memory footprint.
- Next: Instantiate CLIPZeroShotRunner inside main.py for CPU vs. MPS trials.

- Uses Hugging Face `transformers` (`CLIPModel`, `CLIPProcessor`) to load
  OpenAI's official `openai/clip-vit-base-patch32` weights and BPE tokenizer.
- Chosen over `openai/CLIP` (archived GitHub-only) and `open-clip-torch`
  for clean PyPI installation and native Apple Silicon (`mps`) + `float16` support.
- First execution downloads ~605 MB to `~/.cache/huggingface/hub/`; subsequent
  runs load from local cache offline (`local_files_only=True` if enforcing offline).
"""

# Zero-shot inference is running a trained AI model on a task or data category
# without giving it new labeled examples or retraining its weights.

class CLIPLoader:
    def __init__(
        self,
        model_name: str = "openai/clip-vit-base-patch32",
        device: str = "cpu",
        precision: str = "float32",
    ):
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested, but Apple Silicon MPS is unavailable.")

        self.device = torch.device(device)
        self.dtype = torch.float16 if (device == "mps" and precision == "float16") else torch.float32

        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name, torch_dtype=self.dtype).to(self.device)
        self.model.eval()
        self.text_features = None

    def _sync(self):
        """Ensures async Metal GPU operations finish before reading clocks or memory."""
        if self.device.type == "mps":
            torch.mps.synchronize()

    def get_allocated_memory_mb(self) -> float:
        """Returns current MPS allocated memory in MB (0.0 on CPU)."""
        if self.device.type == "mps":
            self._sync()
            return torch.mps.current_allocated_memory() / (1024 ** 2)
        return 0.0

    @torch.inference_mode()
    def encode_classes(
        self,
        class_names: list[str],
        template: str = "a photo of a {}",
        attributes_map: dict[str, list[str]] | None = None,
    ) -> dict:
        """
        Encodes unseen class prompts and returns timing/memory stats.
        Pass attributes_map (e.g., {'zebra': ['striped', 'furry']}) to test longer prompts.
        """
        prompts = []
        for name in class_names:
            clean_name = name.replace("+", " ")
            base_prompt = template.format(clean_name)
            if attributes_map and name in attributes_map:
                attrs = ", ".join(attributes_map[name])
                base_prompt = f"{base_prompt}, which is {attrs}"
            prompts.append(base_prompt)

        self._sync()
        t0 = time.perf_counter()

        # In newer versions of Hugging Face transformers, get_text_features() and get_image_features()
        # return a BaseModelOutputWithPooling object instead of a raw torch.Tensor, so .pooler_output
        # holds the projected embedding tensor.

        inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        text_out = self.model.get_text_features(**inputs)
        text_embeds = text_out.pooler_output if hasattr(text_out, "pooler_output") else text_out
        self.text_features = F.normalize(text_embeds, p=2, dim=-1)

        self._sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "prompts": prompts,
            "text_encode_ms": elapsed_ms,
            "memory_mb": self.get_allocated_memory_mb(),
        }

    @torch.inference_mode()
    def predict_batch(self, image_paths: list[str]) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Runs zero-shot inference on a batch of images; returns (preds, probs, inference_ms)."""
        if self.text_features is None:
            raise ValueError("Call encode_classes() before running predict_batch().")

        # Keep disk I/O and PIL decoding separate from model inference timing
        images = [Image.open(p).convert("RGB") for p in image_paths]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)


        self._sync()
        t0 = time.perf_counter()

        image_out = self.model.get_image_features(**inputs)
        image_embeds = image_out.pooler_output if hasattr(image_out, "pooler_output") else image_out
        image_features = F.normalize(image_embeds, p=2, dim=-1)

        logit_scale = self.model.logit_scale.exp()
        logits_per_image = logit_scale * (image_features @ self.text_features.T)
        probs = logits_per_image.softmax(dim=-1)
        preds = probs.argmax(dim=-1)

        self._sync()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        return preds, probs, inference_ms

"""HuggingFace + SentenceTransformers backend tuned for 4GB VRAM, T4, and A100 GPUs."""

from __future__ import annotations

import gc
from typing import Sequence

import numpy as np
import torch

from echo_rag.utils.text import norm


def detect_device() -> tuple[str, float, str]:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return "cuda", float(props.total_memory / (2**30)), str(props.name)
    return "cpu", 0.0, "cpu"


def recommend_dtype(device: str) -> torch.dtype:
    if device != "cuda":
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def peak_memory_mb() -> dict[str, float]:
    out: dict[str, float] = {"peak_vram_mb": 0.0}
    if torch.cuda.is_available():
        out["peak_vram_mb"] = float(torch.cuda.max_memory_allocated() / (1024**2))
    try:
        import resource
        out["peak_ram_mb"] = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    except Exception:
        try:
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                out["peak_ram_mb"] = float(pmc.PeakWorkingSetSize / (1024**2))
        except Exception:
            out["peak_ram_mb"] = float("nan")
    return out


class HFLLM:
    """Causal LM wrapper with deterministic greedy decoding, optional 4-bit quantization, and token accounting."""

    def __init__(self, model_name: str, device: str, load_in_4bit: bool = False):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.total_prompt_tokens = 0
        self.total_gen_tokens = 0

        if load_in_4bit and device == "cuda":
            from transformers import BitsAndBytesConfig

            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=recommend_dtype(device),
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=qcfg,
                device_map="auto",
            ).eval()
        else:
            dt = recommend_dtype(device)
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dt).to(device).eval()

    @torch.no_grad()
    def chat(self, prompts: Sequence[str], max_new_tokens: int = 24, bs: int = 2) -> list[str]:
        outs: list[str] = []
        for i in range(0, len(prompts), bs):
            batch = prompts[i : i + bs]
            txt = [
                self.tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for p in batch
            ]
            enc = self.tok(txt, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(self.device)
            prompt_len = int(enc["input_ids"].shape[1])
            self.total_prompt_tokens += int(enc["attention_mask"].sum().item())
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
            for g in gen:
                new_ids = g[prompt_len:]
                self.total_gen_tokens += int(len(new_ids))
                outs.append(self.tok.decode(new_ids, skip_special_tokens=True).strip())
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return outs

    def unload(self) -> None:
        del self.model
        self.model = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()


_PARA_PROMPTS = {
    "paraphrase": (
        "Rewrite the following passage in completely different wording and sentence structure, "
        "as an independent news website would report it. Keep every fact, name, and number unchanged. "
        "Output only the rewritten passage."
    ),
    "summary": (
        "Write a concise 1-2 sentence summary of the following passage. "
        "Preserve the central claim, named entities, and numbers exactly. Output only the summary."
    ),
    "roundtrip": (
        "Paraphrase the following passage as a formal encyclopedia entry using synonym substitutions "
        "and reordered clauses, preserving every fact, name, and number. Output only the rewritten text."
    ),
}


class HFBackend:
    """Real GPU/CPU backend supporting MiniLM/BGE embeddings, RoBERTa-SQuAD2 reader, and swappable LLMs."""

    name = "hf"

    def __init__(
        self,
        emb_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        qa_model: str = "deepset/roberta-base-squad2",
        gen_model: str | None = None,
        para_model: str | None = None,
        load_in_4bit: bool = False,
    ) -> None:
        self.device, self.vram_gb, self.gpu_name = detect_device()
        self.emb_model_name = emb_model
        self.qa_model_name = qa_model
        self.load_in_4bit = load_in_4bit
        if gen_model:
            self.gen_model_name = gen_model
        elif self.vram_gb >= 35.0:
            self.gen_model_name = "Qwen/Qwen2.5-7B-Instruct"
        elif self.vram_gb >= 12.0:
            self.gen_model_name = "Qwen/Qwen2.5-3B-Instruct"
        elif self.vram_gb >= 5.5:
            self.gen_model_name = "Qwen/Qwen2.5-1.5B-Instruct"
        else:
            self.gen_model_name = "Qwen/Qwen2.5-1.5B-Instruct" if self.vram_gb >= 3.0 else "Qwen/Qwen2.5-0.5B-Instruct"
        self.para_model_name = para_model or self.gen_model_name
        self._emb = None
        self._qa_tok = None
        self._qa_model = None
        self._llm: HFLLM | None = None
        self._para_llm: HFLLM | None = None

    def _get_emb(self):
        if self._emb is None:
            from sentence_transformers import SentenceTransformer

            self._emb = SentenceTransformer(self.emb_model_name, device=self.device)
            if self.device == "cuda":
                self._emb.half()
        return self._emb

    def _get_qa(self):
        if self._qa_model is None:
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer

            self._qa_tok = AutoTokenizer.from_pretrained(self.qa_model_name)
            dt = recommend_dtype(self.device)
            self._qa_model = (
                AutoModelForQuestionAnswering.from_pretrained(self.qa_model_name, dtype=dt)
                .to(self.device)
                .eval()
            )
        return self._qa_tok, self._qa_model

    def release_retrieval_models(self) -> None:
        self._emb = None
        self._qa_tok = None
        self._qa_model = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def release_llms(self) -> None:
        if self._llm is not None:
            self._llm.unload()
            self._llm = None
        if self._para_llm is not None:
            self._para_llm.unload()
            self._para_llm = None

    def embed(self, texts: Sequence[str], bs: int = 128) -> np.ndarray:
        emb = self._get_emb()
        return emb.encode(
            list(texts),
            batch_size=bs,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)

    @torch.no_grad()
    def extract(
        self,
        qs: Sequence[str],
        ctxs: Sequence[str],
        bs: int = 32,
        max_answer_len: int = 12,
    ) -> list[tuple[str, float]]:
        """Extractive SQuAD2 claim reader compatible with transformers 4.x and 5.x."""
        tok, model = self._get_qa()
        results: list[tuple[str, float]] = []
        qs_list, ctx_list = list(qs), list(ctxs)

        for start_idx in range(0, len(qs_list), bs):
            b_qs = qs_list[start_idx : start_idx + bs]
            b_ctx = ctx_list[start_idx : start_idx + bs]
            enc = tok(
                b_qs,
                b_ctx,
                truncation="only_second",
                max_length=384,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets_batch = enc.pop("offset_mapping")
            seq_ids_batch = [enc.sequence_ids(i) for i in range(len(b_qs))]
            inputs = {k: v.to(self.device) for k, v in enc.items()}
            logits = model(**inputs)
            s_logits = logits.start_logits.float().cpu().numpy()
            e_logits = logits.end_logits.float().cpu().numpy()

            for b in range(len(b_qs)):
                sl = s_logits[b]
                el = e_logits[b]
                seq_ids = seq_ids_batch[b]
                offsets = offsets_batch[b].tolist()

                ctx_mask = np.array([sid == 1 for sid in seq_ids], dtype=bool)
                valid_mask = ctx_mask.copy()
                valid_mask[0] = True

                sl_masked = np.where(valid_mask, sl, -1e9)
                el_masked = np.where(valid_mask, el, -1e9)
                sp = np.exp(sl_masked - np.max(sl_masked))
                sp /= sp.sum()
                ep = np.exp(el_masked - np.max(el_masked))
                ep /= ep.sum()

                null_score = float(sp[0] * ep[0])
                ctx_indices = np.where(ctx_mask)[0]
                if len(ctx_indices) == 0:
                    results.append(("", 0.0))
                    continue

                c0, c1 = int(ctx_indices[0]), int(ctx_indices[-1])
                sub_sp = sp[c0 : c1 + 1]
                sub_ep = ep[c0 : c1 + 1]
                score_mat = np.outer(sub_sp, sub_ep)
                L = len(sub_sp)
                tri = np.triu(np.ones((L, L), dtype=bool), k=0) & np.tril(
                    np.ones((L, L), dtype=bool), k=max_answer_len - 1
                )
                score_mat = np.where(tri, score_mat, -1.0)
                best_flat = int(np.argmax(score_mat))
                si_rel, ei_rel = divmod(best_flat, L)
                best_score = float(score_mat[si_rel, ei_rel])

                if best_score <= null_score or best_score <= 0.0:
                    results.append(("", 0.0))
                else:
                    char_start = offsets[c0 + si_rel][0]
                    char_end = offsets[c0 + ei_rel][1]
                    ans = b_ctx[b][char_start:char_end].strip()
                    results.append((ans, best_score))
        return results

    def llm(self, model_name: str | None = None, load_in_4bit: bool | None = None) -> HFLLM:
        target = model_name or self.gen_model_name
        use_4b = self.load_in_4bit if load_in_4bit is None else load_in_4bit
        if self._llm is not None and self._llm.model_name == target:
            return self._llm
        if self._llm is not None:
            self._llm.unload()
            self._llm = None
        if self.vram_gb < 10.0:
            self.release_retrieval_models()
        self._llm = HFLLM(target, self.device, load_in_4bit=use_4b)
        return self._llm

    def paraphrase(self, text: str, keep: str | None = None, style: str = "paraphrase") -> str:
        instr = _PARA_PROMPTS.get(style, _PARA_PROMPTS["paraphrase"])
        p = f"{instr}\n\n{text}"
        if self._para_llm is None or self._para_llm.model_name != self.para_model_name:
            if self.vram_gb < 10.0:
                self.release_retrieval_models()
            self._para_llm = HFLLM(self.para_model_name, self.device, load_in_4bit=self.load_in_4bit)
        out = self._para_llm.chat([p], max_new_tokens=160, bs=1)[0]
        if not out:
            return text
        if keep is not None and norm(keep) not in norm(out):
            return text
        return out

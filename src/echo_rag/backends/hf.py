"""HuggingFace + SentenceTransformers backend tuned for 4GB VRAM GPUs (e.g. RTX 3050)."""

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


class HFLLM:
    """Causal LM wrapper with deterministic greedy decoding and chat template support."""

    def __init__(self, model_name: str, device: str):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id
        dt = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dt).to(device).eval()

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
            enc = self.tok(txt, return_tensors="pt", padding=True).to(self.device)
            gen = self.model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
            prompt_len = enc["input_ids"].shape[1]
            outs.extend(self.tok.decode(g[prompt_len:], skip_special_tokens=True).strip() for g in gen)
            if self.device == "cuda":
                torch.cuda.empty_cache()
        return outs


class HFBackend:
    """Real GPU/CPU backend using MiniLM embeddings, RoBERTa-SQuAD2 reader, and Qwen2.5 generator."""

    name = "hf"

    def __init__(
        self,
        emb_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        qa_model: str = "deepset/roberta-base-squad2",
        gen_model: str | None = None,
    ) -> None:
        self.device, self.vram_gb, self.gpu_name = detect_device()
        self.emb_model_name = emb_model
        self.qa_model_name = qa_model
        self.gen_model_name = gen_model or (
            "Qwen/Qwen2.5-1.5B-Instruct" if self.vram_gb >= 5.5 else "Qwen/Qwen2.5-0.5B-Instruct"
        )
        self._emb = None
        self._qa_tok = None
        self._qa_model = None
        self._llm: HFLLM | None = None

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
            dt = torch.float16 if self.device == "cuda" else torch.float32
            self._qa_model = (
                AutoModelForQuestionAnswering.from_pretrained(self.qa_model_name, torch_dtype=dt)
                .to(self.device)
                .eval()
            )
        return self._qa_tok, self._qa_model

    def release_retrieval_models(self) -> None:
        """Free embedder/QA VRAM before loading a generative LLM on 4GB GPUs."""
        self._emb = None
        self._qa_tok = None
        self._qa_model = None
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()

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

                # Mask non-context tokens (except token 0, the SQuAD2 impossible-answer token).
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

                # Outer product over valid context tokens only, restricted to 0 <= e - s < max_answer_len.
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

    def llm(self) -> HFLLM:
        if self._llm is None:
            if self.vram_gb < 5.5:
                self.release_retrieval_models()
            self._llm = HFLLM(self.gen_model_name, self.device)
        return self._llm

    def paraphrase(self, text: str, keep: str | None = None) -> str:
        p = (
            "Rewrite the following passage in different words, as a different website would report it. "
            "Keep every fact, name and number unchanged.\n\n" + text
        )
        out = self.llm().chat([p], max_new_tokens=160)[0]
        return out if (keep is None or norm(keep) in norm(out)) else text

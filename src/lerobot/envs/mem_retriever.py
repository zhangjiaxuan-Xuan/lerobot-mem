"""Mem system retriever for eval-time inference.

MemRetrieverForEval wraps the Sim-level MemoryRetriever and provides:
- Per-episode retrieval: query memory at episode start, cache action prior for the episode
- Noise construction: blend retrieved action prior with Gaussian noise via the learned mix curve
- Parallel execution: retrieval runs on CPU while VLM backbone runs on GPU

Self-retrieval exclusion (rule 1) is enforced by passing the current episode_id to
MemoryRetriever.retrieve(exclude_episode=True), which filters candidates with the same
episode_id. LIBERO eval episodes have different episode_ids from rollout memory records.
"""

from __future__ import annotations

import concurrent.futures
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


class MemRetrieverForEval:
    """Retrieves action priors from the Mem index for eval-time inference.

    Usage (inside rollout loop):
        retriever = MemRetrieverForEval.from_paths(index_path, prior_path, normalizer_path, noise_curve_path)

        # At episode start (parallel with env.reset()):
        prior_cache = retriever.retrieve_episode_prior_async(task_descriptions)

        # At each step t:
        noise_t = retriever.build_noise(prior_cache, step=t)
        action = policy.select_action(obs, noise=noise_t)
    """

    ALPHA_MAX: float = 0.8  # must match MemNoiseCurveMixer.ALPHA_MAX

    def __init__(
        self,
        memory_records,
        retriever,
        action_mean: np.ndarray,
        action_std: np.ndarray,
        sigmoid_midpoint: float = 0.93,
        sigmoid_steepness: float = 30.0,
        action_horizon: int = 50,
        device: str | torch.device = "cpu",
    ):
        self._records = memory_records
        self._retriever = retriever
        self._mean = action_mean
        self._std = np.where(action_std > 1e-6, action_std, 1.0)
        self._midpoint = float(sigmoid_midpoint)
        self._steepness = float(sigmoid_steepness)
        self._horizon = action_horizon
        self._device = torch.device(device)

    @classmethod
    def from_paths(
        cls,
        memory_index_path: str | Path,
        retrieval_prior_path: str | Path,
        normalizer_path: str | Path,
        noise_curve_path: str | Path | None = None,
        action_horizon: int = 50,
        top_k: int = 5,
        candidate_limit: int = 32,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> "MemRetrieverForEval":
        from Sim.memory import load_index
        from Sim.prior import load_retrieval_prior
        from Sim.retrieval import MemoryRetriever

        records = load_index(str(memory_index_path))
        prior_params = load_retrieval_prior(str(retrieval_prior_path))
        retriever = MemoryRetriever(
            prior=prior_params,
            lambda_p=0.0,
            action_horizon=action_horizon,
            top_k=top_k,
            candidate_limit=candidate_limit,
            seed=seed,
        )

        import safetensors.torch as sf
        norm_path = Path(normalizer_path)
        if norm_path.is_dir():
            candidates = sorted(norm_path.glob("*normalizer*.safetensors"))
            if not candidates:
                raise FileNotFoundError(f"No normalizer safetensors in {norm_path}")
            norm_path = candidates[0]
        norm_data = sf.load_file(str(norm_path))
        action_mean = norm_data["action.mean"].numpy()
        action_std = norm_data["action.std"].numpy()

        # Load sigmoid parameters from checkpoint (mem_noise_curve.json)
        import json
        sigmoid_midpoint = 0.93   # defaults match MemNoiseCurveMixer init
        sigmoid_steepness = 30.0
        if noise_curve_path is not None:
            curve_path = Path(noise_curve_path)
            if not curve_path.exists():
                for parent in [curve_path.parent, curve_path.parent.parent]:
                    candidate = parent / "mem_noise_curve.json"
                    if candidate.exists():
                        curve_path = candidate
                        break
            if curve_path.exists():
                curve_json = json.loads(curve_path.read_text())
                fmt = curve_json.get("format", "")
                if fmt == "mem_noise_sigmoid_mixer_v1":
                    sigmoid_midpoint = float(curve_json.get("midpoint", sigmoid_midpoint))
                    sigmoid_steepness = float(curve_json.get("steepness", sigmoid_steepness))
                # old knot-based format: fall through to defaults (sigmoid gives
                # reasonable behaviour even without a trained checkpoint)

        return cls(
            memory_records=records,
            retriever=retriever,
            action_mean=action_mean,
            action_std=action_std,
            sigmoid_midpoint=sigmoid_midpoint,
            sigmoid_steepness=sigmoid_steepness,
            action_horizon=action_horizon,
            device=device,
        )

    # ------------------------------------------------------------------
    # Noise curve helpers
    # ------------------------------------------------------------------

    def _mix_alpha(self, similarity: float) -> float:
        """Map retrieval similarity ∈ [0,1] → alpha ∈ [0, ALPHA_MAX].

        alpha = ALPHA_MAX * sigmoid(steepness * (sim - midpoint))

        Matches MemNoiseCurveMixer.mix_alpha() exactly.
        sim=0  → alpha ≈ 0   (pure Gaussian)
        sim=1  → alpha ≤ ALPHA_MAX  (bounded, always ≥ 20% Gaussian)
        """
        sim = float(np.clip(similarity, 0.0, 1.0))
        return self.ALPHA_MAX / (1.0 + math.exp(-self._steepness * (sim - self._midpoint)))

    # ------------------------------------------------------------------
    # Episode-level retrieval
    # ------------------------------------------------------------------

    def _retrieve_one(self, task_description: str, episode_id: str) -> dict:
        """Retrieve for one env. Returns prior dict or zeros on failure."""
        import tempfile, os
        from Sim.memory import MemoryRecord, _text_features

        eligible = [r for r in self._records if r.success]
        if not eligible:
            return {"action_seq": None, "similarity": 0.0}

        length = self._horizon * 4  # context window for query
        text = _text_features(task_description, length)
        vision = np.zeros((length, 8), dtype=np.float32)
        actions = np.zeros((length, self._mean.shape[0]), dtype=np.float32)

        with tempfile.NamedTemporaryFile(suffix=".npz", delete=False) as f:
            tmp_path = f.name
        try:
            np.savez(
                tmp_path,
                language=np.array(task_description),
                text=text,
                vision=vision,
                actions=actions,
                success=np.array(True),
            )
            query = MemoryRecord(
                memory_id=f"eval_query_{episode_id}",
                source="eval",
                raw_path=tmp_path,
                episode_id=episode_id,
                task_name=task_description,
                language=task_description,
                start=0,
                end=length,
                success=True,
            )
            result = self._retriever.retrieve(query, eligible, exclude_episode=True)
        except Exception:
            return {"action_seq": None, "similarity": 0.0}
        finally:
            os.unlink(tmp_path)

        # Build weighted full action sequence
        top_scores = np.array(result.top_scores, dtype=np.float32)
        tau = getattr(self._retriever.prior, "tau_f", 0.1)
        weights = np.exp(top_scores / max(float(tau), 1e-6))
        weights /= max(weights.sum(), 1e-8)

        from Sim.memory import load_raw_trajectory, _window
        max_len = 1024
        action_dim = self._mean.shape[0]
        full_seq = np.zeros((max_len, action_dim), dtype=np.float32)
        for rec, w in zip(result.top_records, weights):
            traj = load_raw_trajectory(rec.raw_path)
            seq = _window(traj.actions, rec.start, rec.start + max_len)
            if seq.shape[0] < max_len:
                pad = np.zeros((max_len - seq.shape[0], seq.shape[1]), dtype=np.float32)
                seq = np.concatenate([seq, pad], axis=0)
            seq = seq[:max_len, :action_dim]
            if seq.shape[1] < action_dim:
                seq = np.pad(seq, ((0, 0), (0, action_dim - seq.shape[1])))
            full_seq += float(w) * seq

        # Normalize to match training batch space
        full_seq_norm = (full_seq - self._mean) / self._std

        return {"action_seq": full_seq_norm, "similarity": float(result.confidence)}

    def retrieve_episode_priors(
        self,
        task_descriptions: Sequence[str],
        episode_ids: Sequence[str] | None = None,
    ) -> list[dict]:
        """Retrieve action priors for a batch of envs.

        Each dict: {"action_seq": np.ndarray [max_len, action_dim] | None, "similarity": float}
        """
        if episode_ids is None:
            episode_ids = [f"eval_{i}" for i in range(len(task_descriptions))]

        results = []
        for task_desc, ep_id in zip(task_descriptions, episode_ids):
            results.append(self._retrieve_one(task_desc, ep_id))
        return results

    def retrieve_episode_priors_async(
        self,
        task_descriptions: Sequence[str],
        episode_ids: Sequence[str] | None = None,
    ) -> "concurrent.futures.Future[list[dict]]":
        """Non-blocking version. Returns a Future to join before first select_action."""
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self.retrieve_episode_priors, task_descriptions, episode_ids)
        executor.shutdown(wait=False)
        return future

    # ------------------------------------------------------------------
    # Noise construction (called at each step)
    # ------------------------------------------------------------------

    def build_noise_batch(
        self,
        prior_caches: list[dict],
        step: int,
        chunk_size: int,
    ) -> torch.Tensor:
        """Build starting noise for flow matching denoising.

        noise = alpha * action_prior[step:step+chunk_size] + (1-alpha) * N(0,1)

        Returns [n_envs, chunk_size, action_dim] tensor on self._device.
        """
        n_envs = len(prior_caches)
        action_dim = self._mean.shape[0]
        noises = []

        for cache in prior_caches:
            seq = cache.get("action_seq")
            sim = cache.get("similarity", 0.0)
            alpha = self._mix_alpha(sim)

            g = torch.randn(chunk_size, action_dim)

            if seq is not None and alpha > 1e-4:
                chunk = seq[step: step + chunk_size]
                if chunk.shape[0] < chunk_size:
                    pad = np.zeros((chunk_size - chunk.shape[0], action_dim), dtype=np.float32)
                    chunk = np.concatenate([chunk, pad], axis=0)
                prior_t = torch.tensor(chunk, dtype=torch.float32)
                noise = alpha * prior_t + (1.0 - alpha) * g
            else:
                noise = g  # pure Gaussian when no prior or alpha≈0

            noises.append(noise)

        return torch.stack(noises, dim=0).to(self._device)

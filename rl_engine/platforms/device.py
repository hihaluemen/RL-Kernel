# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import importlib
from typing import Optional

import torch

from rl_engine.platforms.capabilities import (
    PlatformCapabilities,
    PlatformProbeHooks,
    detect_platform_capabilities,
    probe_live_runtime_cache_tag,
    probe_runtime_cann_version,
    probe_visible_device_count,
    resolve_current_device_index,
)
from rl_engine.platforms.constants import DeviceType
from rl_engine.utils.logger import logger


def _npu_available() -> bool:
    """torch.npu only exists after torch_npu is imported; probe defensively."""
    try:
        import torch_npu  # noqa: F401

        return hasattr(torch, "npu") and torch.npu.is_available()
    except Exception:
        return False


def is_musa_available() -> bool:
    """Return whether torch_musa is installed and a MUSA device is usable."""
    try:
        importlib.import_module("torch_musa")
        return bool(hasattr(torch, "musa") and torch.musa.is_available())
    except Exception as exc:
        logger.warning("MUSA availability check failed: %s", exc)
        return False


def _detect_cann_version_for_context() -> str:
    """Best-effort live-runtime CANN version lookup for DeviceContext.backend_version."""
    return probe_runtime_cann_version() or "N/A"


class DeviceContext:
    """
    Hardware-aware context manager for high-performance RL tasks.

    Provides transparent support for AMD (ROCm/HIP), NVIDIA (CUDA), Huawei
    Ascend (NPU/CANN), and Moore Threads (MUSA) architectures to ensure
    backend-agnostic scaling for RL operators.
    """

    def __init__(self):
        if is_musa_available():
            self.device = torch.device(DeviceType.MUSA.value)
        elif torch.cuda.is_available():
            self.device = torch.device(DeviceType.CUDA.value)
        else:
            self.device = torch.device(DeviceType.CPU.value)
        self.is_rocm = False
        self.is_musa = False
        self.is_npu = False
        self.backend_version = "N/A"
        self.device_type = DeviceType.CPU.value
        self._capabilities_cache: dict[
            tuple[str, int, int, tuple[Optional[str], Optional[str], Optional[str]]],
            PlatformCapabilities,
        ] = {}

        if self.device.type == DeviceType.MUSA.value:
            self.is_musa = True
            self.device_type = DeviceType.MUSA.value
            self.backend_version = str(getattr(torch.version, "musa", "N/A"))
            logger.info_once(
                "RL-Engine initialized with Moore Threads MUSA backend"
                f" (Version: {self.backend_version})"
            )
        elif self.device.type == DeviceType.CUDA.value:
            # Distinct detection for AMD HIP and NVIDIA CUDA
            if hasattr(torch.version, "hip") and torch.version.hip is not None:
                self.is_rocm = True
                self.device_type = DeviceType.ROCM.value
                self.backend_version = torch.version.hip
                logger.info_once(
                    f"RL-Engine initialized with AMD ROCm backend (Version: {self.backend_version})"
                )
            else:
                self.is_rocm = False
                self.device_type = DeviceType.CUDA.value
                self.backend_version = torch.version.cuda
                logger.info_once(
                    f"RL-Engine initialized with NVIDIA CUDA backend"
                    f" (Version: {self.backend_version})"
                )
        else:
            if _npu_available():
                self.device = torch.device(DeviceType.NPU.value)
                self.device_type = DeviceType.NPU.value
                self.is_npu = True
                self.backend_version = _detect_cann_version_for_context()
                logger.info_once(
                    f"RL-Engine initialized with Huawei Ascend NPU backend"
                    f" (CANN Version: {self.backend_version})"
                )
            else:
                self.device_type = DeviceType.CPU.value
                logger.warning("No GPU detected. RL-Engine is falling back to CPU mode.")

    def get_preferred_dtype(self):
        """
        Returns the optimal data type for the current hardware.
        AMD ROCm and Moore Threads MUSA typically use bfloat16 for RL workloads.
        """
        return torch.bfloat16 if self.is_rocm or self.is_musa else torch.float16

    def get_capabilities(
        self,
        *,
        device_index: Optional[int] = None,
        refresh: bool = False,
        probe_hooks: Optional[PlatformProbeHooks] = None,
    ) -> PlatformCapabilities:
        """Return a deterministic platform capability snapshot for this context.

        Probing is performed lazily on first access so importing
        ``rl_engine.platforms.device`` remains lightweight and side-effect free.
        """

        if probe_hooks is not None:
            return detect_platform_capabilities(
                device_index=device_index,
                probe_hooks=probe_hooks,
            )

        pinned_kind = self.device_type
        resolved_index = (
            resolve_current_device_index(pinned_kind) if device_index is None else int(device_index)
        )
        visible_now = probe_visible_device_count(pinned_kind)
        runtime_tag = probe_live_runtime_cache_tag(pinned_kind, resolved_index)
        cache_key = (pinned_kind, resolved_index, visible_now, runtime_tag)

        if refresh:
            if visible_now == 0:
                stale_keys = [k for k in self._capabilities_cache if k[0] == pinned_kind]
            else:
                stale_keys = [
                    k
                    for k in self._capabilities_cache
                    if k[0] == pinned_kind and k[1] == resolved_index
                ]
            for stale_key in stale_keys:
                self._capabilities_cache.pop(stale_key, None)

        cached = self._capabilities_cache.get(cache_key)
        if not refresh and cached is not None and cached.device.device_kind == pinned_kind:
            return cached

        snapshot = detect_platform_capabilities(
            device_index=resolved_index,
            device_kind=pinned_kind,
        )
        # Never cache a cross-backend snapshot under a different pinned backend key.
        if snapshot.device.device_kind != pinned_kind:
            self._capabilities_cache.pop(cache_key, None)
            return snapshot

        visible_count = snapshot.device.visible_device_count
        if visible_count == 0:
            for stale_key in [k for k in self._capabilities_cache if k[0] == pinned_kind]:
                self._capabilities_cache.pop(stale_key, None)
            if device_index is None or resolved_index == 0:
                self._capabilities_cache[cache_key] = snapshot
        elif 0 <= resolved_index < visible_count and snapshot.device.is_known_soc:
            self._capabilities_cache[cache_key] = snapshot
        else:
            self._capabilities_cache.pop(cache_key, None)
        return snapshot

    @property
    def capabilities(self) -> PlatformCapabilities:
        """Lazily probed capability snapshot for the active device."""
        return self.get_capabilities()


device_ctx = DeviceContext()


def get_platform_capabilities(
    *,
    device_index: Optional[int] = None,
    device_kind: Optional[str] = None,
    refresh: bool = False,
    probe_hooks: Optional[PlatformProbeHooks] = None,
) -> PlatformCapabilities:
    """Convenience entry point returning the active platform capability snapshot."""
    if device_kind is not None:
        return detect_platform_capabilities(
            device_index=device_index,
            device_kind=device_kind,
            probe_hooks=probe_hooks,
        )
    return device_ctx.get_capabilities(
        device_index=device_index,
        refresh=refresh,
        probe_hooks=probe_hooks,
    )

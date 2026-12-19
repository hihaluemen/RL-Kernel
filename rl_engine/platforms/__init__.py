# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Device discovery, SoC classification, software-stack probing, and capability checks."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from rl_engine.platforms.capabilities import (
    KNOWN_CAPABILITY_NAMES,
    PLATFORM_CAPABILITIES_SCHEMA_VERSION,
    AscendSocProfile,
    CandidateFilterResult,
    CapabilityCheckResult,
    CapabilityExclusion,
    CapabilityFlags,
    CapabilityRequirements,
    DeviceIdentity,
    ExcludedCandidate,
    PlatformCapabilities,
    PlatformProbeHooks,
    SoftwareStackInfo,
    check_capabilities,
    classify_ascend_soc,
    derive_capabilities,
    detect_platform_capabilities,
    filter_candidates,
    normalize_ascend_soc_version,
    parse_version_tuple,
    probe_live_runtime_cache_tag,
    probe_runtime_cann_version,
    probe_visible_device_count,
    resolve_current_device_index,
    version_at_least,
)
from rl_engine.platforms.constants import BackendLib, Constants, DeviceType, PrecisionType

if TYPE_CHECKING:
    from rl_engine.platforms.device import (
        DeviceContext,
        device_ctx,
        get_platform_capabilities,
        is_musa_available,
    )

_LAZY_DEVICE_EXPORTS = frozenset(
    {"DeviceContext", "device_ctx", "get_platform_capabilities", "is_musa_available"}
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_DEVICE_EXPORTS:
        device_mod = importlib.import_module("rl_engine.platforms.device")
        return getattr(device_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "AscendSocProfile",
    "BackendLib",
    "CandidateFilterResult",
    "CapabilityCheckResult",
    "CapabilityExclusion",
    "CapabilityFlags",
    "CapabilityRequirements",
    "Constants",
    "DeviceContext",
    "DeviceIdentity",
    "DeviceType",
    "ExcludedCandidate",
    "KNOWN_CAPABILITY_NAMES",
    "PLATFORM_CAPABILITIES_SCHEMA_VERSION",
    "PlatformCapabilities",
    "PlatformProbeHooks",
    "PrecisionType",
    "SoftwareStackInfo",
    "check_capabilities",
    "classify_ascend_soc",
    "derive_capabilities",
    "detect_platform_capabilities",
    "device_ctx",
    "filter_candidates",
    "get_platform_capabilities",
    "is_musa_available",
    "normalize_ascend_soc_version",
    "parse_version_tuple",
    "probe_live_runtime_cache_tag",
    "probe_runtime_cann_version",
    "probe_visible_device_count",
    "resolve_current_device_index",
    "version_at_least",
]

# Copyright 2025-2026 Dimensional Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Platform detection helpers for Mac dev-mode.

dimos is a Linux-first stack: ROS 2 (rclpy), CycloneDDS, Unitree SDK and
Drake are not available on macOS. This module provides cheap, cached
predicates so callers can branch on which optional deps are reachable
without each call site re-importing.

Usage::

    from dimos._platform import (
        is_mac_dev_mode,
        available_physics_backend,
        available_robotics_middleware,
    )

    if is_mac_dev_mode():
        ...  # use stubs / mujoco
"""

from __future__ import annotations

from functools import lru_cache
import importlib.util
import logging
import platform
import sys

logger = logging.getLogger(__name__)


def _can_import(module_name: str) -> bool:
    """True iff importlib can find a top-level module without importing it."""
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ValueError):
        return False
    return spec is not None


@lru_cache(maxsize=1)
def is_mac() -> bool:
    """Return True if running on macOS (Darwin)."""
    return sys.platform == "darwin" or platform.system() == "Darwin"


@lru_cache(maxsize=1)
def available_physics_backend() -> str | None:
    """Return the best physics backend that can be imported.

    Order of preference: ``drake`` (Linux-only), then ``mujoco`` (cross
    platform, ARM64 / Mac compatible). Returns ``None`` if neither is
    importable.
    """
    if _can_import("pydrake"):
        return "drake"
    if _can_import("mujoco"):
        return "mujoco"
    return None


@lru_cache(maxsize=1)
def available_robotics_middleware() -> str | None:
    """Return the best robotics middleware module name available.

    Tries ``rclpy`` first (ROS 2), then ``cyclonedds``. Returns ``None``
    when neither is importable, which is the expected state on macOS.
    """
    if _can_import("rclpy"):
        return "rclpy"
    if _can_import("cyclonedds"):
        return "cyclonedds"
    return None


@lru_cache(maxsize=1)
def is_mac_dev_mode() -> bool:
    """Return True when running on macOS without the Linux-only stack.

    "Mac dev mode" means: we're on Darwin AND at least one of the
    Linux-only dependencies (rclpy / cyclonedds / unitree_sdk2py /
    pydrake) cannot be imported. In that case callers should expect
    stubs to be installed and hardware features to be disabled.
    """
    if not is_mac():
        return False
    return (
        available_robotics_middleware() is None
        or not _can_import("pydrake")
        or not _can_import("unitree_sdk2py")
    )


_warned: set[str] = set()


def warn_mac_dev_mode(dep: str) -> None:
    """Emit a single-shot WARNING that ``dep`` is being shimmed.

    Safe to call from import-time guards. The first call per ``dep``
    logs at WARNING level; subsequent calls are no-ops.
    """
    if dep in _warned:
        return
    _warned.add(dep)
    logger.warning(
        "Running in Mac dev mode — %s unavailable, using shim. "
        "Hardware features disabled.",
        dep,
    )

"""
configuration management for pciSeq.
"""

from typing import Dict, Any, Optional
from pciSeq import config
import logging

logger = logging.getLogger(__name__)


# Type specifications for validation
_TYPE_SPECS = {
    "exclude_genes": list,
    "max_iter": int,
    "CellCallTolerance": (float, int),
    "rGene": (float, int),
    "Inefficiency": (float, int),
    "InsideCellBonus": (bool, int, float),
    "MisreadDensity": (float, int, dict),
    "cell_centroid_prior": (int, float, dict),
    "cell_cov_prior": (int, float, dict),
    "SpotReg": (float, int),
    "nNeighbors": int,
    "rSpot": (int, float),
    "rTheta": (int, float),
    "save_data": bool,
    "verbose": bool,
    "elbo_per_step": (list, str),
    "output_path": str,
    "cell_radius": (type(None), float, int),
    "cell_type_prior": str,
    "cell_type_weights": (type(None), dict),
    "voxel_size": list,
    "remove_flat_cells": bool,
    "realtime_viewer": bool,
    "realtime_viewer_port": int,
    "realtime_viewer_fixed_radius": (type(None), float, int),
    "rRho": (int, float),
    "mrf_pooled_classes": (type(None), list),
    "unclassified_class": bool,
    "rUnclassified": (int, float),
}


class Config(dict):
    """
    Simple dict-based configuration with validation.

    Inherits from dict for easy access and serialization, while adding
    validation and logging capabilities.

    Example:
        >>> cfg = Config({'max_iter': 500})
        >>> cfg['max_iter']
        500
        >>> cfg.set_runtime_attrs(coo_matrices)
    """

    def __init__(self, user_opts: Optional[Dict[str, Any]] = None, log_to_file: bool = True):
        """
        Create config from defaults + user overrides.

        Args:
            user_opts: Optional dictionary of user configuration overrides.
            log_to_file: Open the run's log file. True for a real run. The command
                      line's --dry-run passes False: the log is opened in write mode,
                      so resolving a config just to look at it would wipe the log of
                      a run that is going on at the same time.

        Raises:
            KeyError: If user_opts has a key that is not a config option
            TypeError: If any config parameter has incorrect type
        """
        # Start with defaults
        super().__init__(config.DEFAULT.copy())

        # Setup logging early so warnings during merge are captured. The merge has
        # not happened yet, so take output_path straight from the user's options.
        # Without that the log always went to the temp folder, away from the results.
        if log_to_file:
            self._setup_logging((user_opts or {}).get("output_path", self["output_path"]))

        # Merge user options
        if user_opts:
            self._merge_user_opts(user_opts)

        # Validate types
        self._validate_types()

    def _merge_user_opts(self, opts: Dict[str, Any]) -> None:
        """
        Merge user options onto the defaults.

        Logs each override. Any key that isn't in config.DEFAULT raises a
        KeyError, so a typo in an option name fails loudly instead of being
        silently ignored.

        Args:
            opts: User configuration dictionary
        """
        valid_keys = set(config.DEFAULT.keys())

        for key, value in opts.items():
            if key not in valid_keys:
                allowed = ", ".join(sorted(valid_keys))
                raise KeyError(
                    f"Unrecognized configuration option: '{key}'! Valid options are: {allowed}"
                )
            self[key] = value
            logger.info(f"Config override: {key} = {value}")

    def _validate_types(self) -> None:
        """
        Validate all config parameters against type specifications.

        Raises:
            TypeError: If any parameter has incorrect type
        """
        for param_name, allowed_types in _TYPE_SPECS.items():
            # Skip if not in config (runtime params set later)
            if param_name not in self:
                continue

            value = self[param_name]

            # Normalize to tuple for isinstance()
            if not isinstance(allowed_types, tuple):
                allowed_types = (allowed_types,)

            # Check type
            if not isinstance(value, allowed_types):
                # Format error message
                type_names = " or ".join(
                    t.__name__ if hasattr(t, "__name__") else str(t)
                    for t in allowed_types
                )
                raise TypeError(
                    f"Config parameter '{param_name}' must be {type_names}, "
                    f"got {type(value).__name__}"
                )

    def _setup_logging(self, output_path: str) -> None:
        """Setup file handler for logging, in the folder the results go to."""
        from pciSeq.src.core.io import log_file

        log_file({"output_path": output_path})

    def set_runtime_attrs(self, coo) -> None:
        """
        Set configuration attributes that can only be determined at runtime.

        Args:
            coo: Either a single coo_matrix or list of coo_matrices

        Updates:
            - is3D: Whether data is 3D (multiple planes)
        """

        self["is3D"] = self._detect_3d(coo)

    def _detect_3d(self, coo) -> bool:
        """
        Detect if data is 3D based on coo structure.

        Args:
            coo: Either a coo_matrix or list of coo_matrices

        Returns:
            bool: True if 3D (multiple planes), False if 2D (single plane)

        Rules:
            - Single coo_matrix → 2D
            - List with one coo_matrix → 2D
            - List with multiple coo_matrices → 3D
        """
        from scipy.sparse import coo_matrix

        # Single matrix = 2D
        if isinstance(coo, coo_matrix):
            return False

        # List of matrices
        if isinstance(coo, list):
            if len(coo) == 1:
                return False  # Single plane = 2D
            elif len(coo) > 1:
                return True  # Multiple planes = 3D

        raise TypeError("coo must be coo_matrix or list of coo_matrices")

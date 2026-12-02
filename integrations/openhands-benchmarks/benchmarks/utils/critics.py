"""
Critic system for evaluation.

This files provides utility functions
for working with EvalOutput in benchmarks and CriticBase implementations.
"""

import json
import os
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Set

from benchmarks.utils.models import EvalInstanceID, EvalOutput
from openhands.sdk import get_logger
from openhands.sdk.critic import (
    AgentFinishedCritic,
    CriticBase,
    CriticResult,
    EmptyPatchCritic,
    PassCritic,
)
from openhands.sdk.event import LLMConvertibleEvent


logger = get_logger(__name__)


class AgentFinishedWithProductionPatchCritic(AgentFinishedCritic):
    """Require a finish action and a patch that survives SWE-bench filtering."""

    def evaluate(
        self,
        events: list[LLMConvertibleEvent],
        git_patch: str | None = None,
    ) -> CriticResult:
        if git_patch and git_patch.strip():
            # Import lazily to avoid coupling non-SWE benchmark startup to SWE-bench.
            from benchmarks.swebench import constants
            from benchmarks.utils.patch_utils import remove_files_from_patch

            production_patch = remove_files_from_patch(
                git_patch, constants.SETUP_FILES_TO_REMOVE
            )
            if not production_patch.strip():
                return CriticResult(
                    score=0.0,
                    message=(
                        "The patch only changes setup or generated files excluded by "
                        "official SWE-bench evaluation. Modify the production code "
                        "needed to solve the issue before finishing."
                    ),
                )
            git_patch = production_patch
        return super().evaluate(events, git_patch)


CRITIC_NAME_TO_CLASS = {
    "pass": PassCritic,
    # SWE-bench setup-only diffs are not evaluable patches. Keep the legacy
    # name strict as well so already-running queue parents load the fix when
    # they spawn their next per-case run_infer process.
    "finish_with_patch": AgentFinishedWithProductionPatchCritic,
    "finish_with_production_patch": AgentFinishedWithProductionPatchCritic,
    "empty_patch_critic": EmptyPatchCritic,
}


def add_critic_args(parser: ArgumentParser) -> None:
    """Add critic-related arguments to argparse parser."""
    parser.add_argument(
        "--critic",
        type=str,
        default="finish_with_patch",
        help=(
            "Name of the critic to use for evaluation (default: finish_with_patch). "
            "Critics determine whether an agent's output is considered successful "
            "and whether another attempt should be made in iterative evaluation mode. "
            "Available critics: "
            "'pass' - Always accepts the output (no retry logic), "
            "'finish_with_patch' - Requires both AgentFinishAction and non-empty git patch, "
            "'finish_with_production_patch' - Also rejects patches excluded by official SWE-bench filtering, "
            "'empty_patch_critic' - Only requires non-empty git patch."
        ),
    )
    parser.add_argument(
        "--critic-config",
        type=str,
        default=None,
        help="Path to JSON config file with critic parameters (e.g., {'api_key': 'xyz', 'timeout': 120})",
    )


def create_critic(args: Namespace) -> CriticBase:
    """
    Create a critic from parsed argparse arguments.

    Args:
        args: Parsed arguments from argparse

    Returns:
        Critic instance

    Example:
        # Simple critic
        parser = get_parser()
        args = parser.parse_args(['--critic', 'pass'])
        critic = create_critic(args)

        # Critic with config file
        args = parser.parse_args(['--critic', 'client', '--critic-config', 'critic.json'])
        critic = create_critic(args)
    """
    critic_name = args.critic

    # Load config if provided
    kwargs = {}
    if args.critic_config:
        config_path = Path(args.critic_config)
        if not config_path.exists():
            raise ValueError(f"Critic config file not found: {args.critic_config}")

        with open(config_path) as f:
            kwargs = json.load(f)

        logger.info(
            f"Loaded critic config from {args.critic_config}: {list(kwargs.keys())}"
        )

    # Create critic (Pydantic will validate the kwargs)
    if critic_name in CRITIC_NAME_TO_CLASS:
        critic_class = CRITIC_NAME_TO_CLASS[critic_name]
        critic = critic_class(**kwargs)
        logger.info(f"Created critic: {critic_name} with args: {kwargs}")
        return critic
    else:
        raise ValueError(
            f"Unknown critic: {critic_name}. "
            "Available: pass, finish_with_patch, finish_with_production_patch, "
            "empty_patch_critic"
        )


def extract_git_patch(eval_output: EvalOutput) -> str | None:
    """
    Extract git patch from EvalOutput.

    Args:
        eval_output: The evaluation output

    Returns:
        Git patch string or None if not present
    """
    if not eval_output.test_result:
        return None
    return eval_output.test_result.get("git_patch")


def evaluate_output(critic: CriticBase, eval_output: EvalOutput) -> bool:
    """
    Evaluate an EvalOutput using a critic.

    This is a convenience function that extracts history and git_patch
    from EvalOutput and calls the critic's evaluate method.

    Args:
        critic: The SDK critic to use
        eval_output: The evaluation output to check

    Returns:
        True if the instance was successfully completed, False otherwise
    """
    events = eval_output.history
    llm_events: list[LLMConvertibleEvent] = [
        e for e in events if isinstance(e, LLMConvertibleEvent)
    ]

    git_patch = extract_git_patch(eval_output)
    result = critic.evaluate(llm_events, git_patch)

    return result.success


def get_completed_instances(output_file: str) -> Set[EvalInstanceID]:
    """
    Get all instance IDs present in output file
    (completed, regardless of success/failure).

    Reads ``instance_id`` directly from each JSON line WITHOUT validating the
    full ``EvalOutput`` model. Resume must recognise prior completion across
    schema drift — e.g. archives written with an older SDK whose
    tool/observation events no longer match current pydantic models — so a
    stale archive still causes completed instances to be skipped instead of
    silently being re-run from scratch.
    """
    completed_instances: Set[EvalInstanceID] = set()

    if not os.path.exists(output_file):
        return completed_instances

    try:
        with open(output_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Invalid JSON on line {line_num} in {output_file}: {e}"
                    )
                    continue

                instance_id = (
                    data.get("instance_id") if isinstance(data, dict) else None
                )
                if not instance_id:
                    logger.warning(
                        f"Missing 'instance_id' on line {line_num} in {output_file}"
                    )
                    continue
                completed_instances.add(instance_id)

    except Exception as e:
        logger.warning(f"Error reading output file {output_file}: {e}")

    return completed_instances


def get_failed_instances(output_file: str, critic: CriticBase) -> Set[EvalInstanceID]:
    """
    Get the set of failed instance IDs from an output file.

    Args:
        output_file: Path to the JSONL output file
        critic: SDK critic to use for evaluation

    Returns:
        Set of instance IDs that failed
    """
    failed_instances: Set[EvalInstanceID] = set()

    if not os.path.exists(output_file):
        logger.warning(f"Output file {output_file} does not exist")
        return failed_instances

    try:
        with open(output_file, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    output = EvalOutput.model_validate(data)

                    # Evaluate using the critic
                    if not evaluate_output(critic, output):
                        failed_instances.add(output.instance_id)

                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Invalid JSON on line {line_num} in {output_file}: {e}"
                    )
                except Exception as e:
                    logger.warning(
                        f"Error processing line {line_num} in {output_file}: {e}"
                    )

    except Exception as e:
        logger.error(f"Error reading output file {output_file}: {e}")

    logger.info(
        f"Found {len(failed_instances)} failed instances judged by critic in "
        f"{output_file}"
    )
    return failed_instances

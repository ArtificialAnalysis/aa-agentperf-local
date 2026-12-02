"""Exercise the one managed-run pipeline through the CLI and the TUI against a fake local runtime."""

import asyncio
import hashlib
import os
import socket
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import orjson
import pytest
from pydantic import BaseModel

from agentperf_local.cli import main
from agentperf_local.common.models import read_record
from agentperf_local.deployment.catalog import (
    BUNDLED_RECIPES_DIGEST,
    BUNDLED_RECIPES_ROOT,
    DeploymentFramework,
    ModelCandidate,
    ModelCatalog,
    load_model_catalog,
)
from agentperf_local.deployment.frameworks import FrameworkIdentity, FrameworkOffer
from agentperf_local.deployment.managed import DeploymentPlan
from agentperf_local.deployment.managed_run import RunActivity, RunActivityKind
from agentperf_local.deployment.model_cache import VerifiedArtifact, VerifiedDeployment
from agentperf_local.deployment.qualification import QUALIFICATION_PROBE_IDS
from agentperf_local.provenance.benchmark import SourceProvenance
from agentperf_local.provenance.hardware import HardwareSnapshot
from agentperf_local.provenance.hardware_facts import AcceleratorSnapshot
from agentperf_local.replay.config import RunConfig
from agentperf_local.replay.runner import RunBoundaryEvent, RunObserver, RunResult
from agentperf_local.submission.contract import ManagedDeployment, SubmissionRequest
from agentperf_local.submission.framework_commit import GITHUB_API_URL_ENV
from agentperf_local.tui.controller import LocalManagedReplayController
from agentperf_local.tui.evidence import SelectionKind
from agentperf_local.tui.replay_contract import ManagedDeploymentChoice, ReplayRequest
from tests.fake_nvidia_smi import write_looping_nvidia_smi
from tests.replay_workload import write_replay_workload
from tests.submission_server import LocalSubmissionServer, fake_commit

CHOSEN_DEVICE_INDEX = 1
CHOSEN_ACCELERATOR = "NVIDIA RTX PRO 6000"
DRIVER_VERSION = "580.95.05"
RELEASE_REVISION = "3" * 40
# Each fake runtime reports its version the way the real one does, so the submission can name its commit.
FAKE_RUNTIME_VERSIONS: dict[DeploymentFramework, str] = {
    "llama-cpp": "version: 6890 (c1d0e7a00)",
    "vllm": "0.11.0",
}
FAKE_RUNTIME_REFS: dict[DeploymentFramework, str] = {"llama-cpp": "c1d0e7a00", "vllm": "v0.11.0"}
SUBMIT_KEY_ENV = "AGENTPERF_TEST_SUBMIT_KEY"
SUBMIT_KEY = "aa-test-key"
REPLAY_TIMEOUT_SECONDS = 30.0


def _closed_loopback_port() -> int:
    """Return a loopback port that no server holds."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        address = probe.getsockname()
    if not isinstance(address, tuple) or len(address) < 2 or not isinstance(address[1], int):
        raise AssertionError("loopback probe did not report a port")
    return address[1]


def _accelerator(name: str) -> AcceleratorSnapshot:
    return AcceleratorSnapshot(
        vendor="NVIDIA",
        name=name,
        memory_bytes=96 * 1024**3,
        core_count=None,
        driver_version=DRIVER_VERSION,
        api="CUDA",
    )


def _two_gpu_hardware() -> HardwareSnapshot:
    return HardwareSnapshot(
        operating_system="Linux",
        operating_system_version="test",
        kernel_version="test",
        architecture="x86_64",
        cpu_model="test-cpu",
        logical_cpu_count=8,
        memory_bytes=64 * 1024**3,
        accelerators=(_accelerator("NVIDIA GeForce RTX 5090"), _accelerator(CHOSEN_ACCELERATOR)),
        warnings=(),
    )


class _FakeRuntime(BaseModel, frozen=True):
    """Name the catalog model the fake runtime serves and the port it listens on."""

    catalog: ModelCatalog
    candidate: ModelCandidate
    framework: DeploymentFramework
    port: int
    offer_collector: Callable[[HardwareSnapshot, ModelCandidate, int | None], tuple[FrameworkOffer, ...]]


def _install_fake_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, framework: DeploymentFramework, *server_arguments: str
) -> _FakeRuntime:
    """Serve a catalog model from tests.managed_server with a cached artifact and a fake nvidia-smi."""
    fake_smi = write_looping_nvidia_smi(tmp_path / "bin" / "nvidia-smi")
    monkeypatch.setenv("PATH", f"{fake_smi.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setattr("agentperf_local.cli.options.collect_hardware_snapshot", _two_gpu_hardware)
    monkeypatch.setattr(
        "agentperf_local.provenance.benchmark.collect_source_provenance",
        lambda: SourceProvenance(client_version="0.3.0", source_revision=RELEASE_REVISION, source_state="release"),
    )
    catalog = load_model_catalog(BUNDLED_RECIPES_ROOT)
    candidate = next(model for model in catalog.models if framework in model.deployment.frameworks)
    recipe = candidate.deployment
    assert recipe is not None
    artifact_path = tmp_path / "model.gguf"
    artifact_path.write_bytes(b"verified fixture")
    metadata = artifact_path.stat()
    pinned = recipe.artifacts[0]
    artifact = VerifiedDeployment(
        model_path=artifact_path,
        artifacts=(
            VerifiedArtifact(
                filename=pinned.filename,
                path=artifact_path,
                sha256=f"sha256:{pinned.sha256}",
                size_bytes=pinned.size_bytes,
                device_id=metadata.st_dev,
                inode=metadata.st_ino,
                modified_ns=metadata.st_mtime_ns,
            ),
        ),
    )
    port = _closed_loopback_port()
    runtime_digest = f"sha256:{'1' * 64}"

    def provide_artifact(cache_root: Path, selected: ModelCandidate, **_: object) -> VerifiedDeployment:
        del cache_root, selected
        return artifact

    def offer(
        snapshot: HardwareSnapshot, selected: ModelCandidate, context_tokens: int | None = None
    ) -> tuple[FrameworkOffer, ...]:
        del selected, context_tokens
        return (
            FrameworkOffer(
                framework=framework,
                display_name=framework,
                accelerator_platform="nvidia-cuda",
                installed=True,
                available_memory_bytes=snapshot.accelerators[0].memory_bytes,
                minimum_memory_bytes=1,
                memory_fit=True,
                installation_hint="",
                support_note="",
            ),
        )

    def make_plan(
        snapshot: HardwareSnapshot,
        selected: ModelCandidate,
        planned_framework: DeploymentFramework,
        verified: VerifiedDeployment,
        *,
        catalog_digest: str,
        port: int,
        device_environment: tuple[tuple[str, str], ...] = (),
        context_tokens: int | None = None,
    ) -> DeploymentPlan:
        del snapshot, context_tokens
        return DeploymentPlan(
            profile_id=selected.profile_id,
            model_release_slug=selected.model_release_slug,
            hf_repository=selected.hf_repository,
            hf_revision=selected.hf_revision,
            catalog_digest=catalog_digest,
            framework=planned_framework,
            accelerator_platform="nvidia-cuda",
            accelerator_backend="cuda",
            model_path=verified.model_path,
            artifact_manifest_sha256=verified.manifest_sha256,
            artifact_size_bytes=verified.size_bytes,
            context_tokens=recipe.context_tokens,
            model_alias=candidate.profile_id,
            host="127.0.0.1",
            port=port,
            command=(
                sys.executable,
                "-m",
                "tests.managed_server",
                "--port",
                str(port),
                "--alias",
                candidate.profile_id,
                "--platform",
                "cuda",
                "--backend",
                planned_framework,
                *server_arguments,
            ),
            server_launch_command="python -m tests.managed_server",
            runtime=FrameworkIdentity(
                version=FAKE_RUNTIME_VERSIONS[planned_framework],
                executable_sha256=runtime_digest,
                fingerprint=runtime_digest,
            ),
            device_environment=device_environment,
        )

    monkeypatch.setattr("agentperf_local.deployment.managed_run.require_installed_runtime", lambda *_: None)
    monkeypatch.setattr("agentperf_local.deployment.managed_run.ensure_model_artifacts", provide_artifact)
    monkeypatch.setattr("agentperf_local.deployment.managed_run.create_deployment_plan", make_plan)
    monkeypatch.setattr("agentperf_local.cli.replay.framework_offers", offer)
    return _FakeRuntime(catalog=catalog, candidate=candidate, framework=framework, port=port, offer_collector=offer)


@dataclass(slots=True)
class _RecordingObserver:
    """Keep what the TUI would show: each run step and the server's log lines."""

    activities: list[RunActivity] = field(default_factory=list)
    server_log: list[str] = field(default_factory=list)

    def on_boundary(self, event: RunBoundaryEvent) -> None:
        del event

    async def on_finalizing(self) -> None:
        return

    def on_artifact_progress(self, downloaded_bytes: int, total_bytes: int) -> None:
        del downloaded_bytes, total_bytes

    def on_activity(self, activity: RunActivity) -> None:
        self.activities.append(activity)

    def on_server_log(self, lines: tuple[str, ...]) -> None:
        self.server_log.extend(lines)


def _tui_launch(
    runtime: _FakeRuntime, manifest_path: Path, output_dir: Path
) -> tuple[LocalManagedReplayController, ReplayRequest]:
    """Build the controller and request the TUI submits for the fake runtime's model on the chosen device."""
    recipe = runtime.candidate.deployment
    assert recipe is not None
    choice = ManagedDeploymentChoice(
        candidate=runtime.candidate,
        recipe_text=runtime.catalog.recipe_text(runtime.candidate.profile_id),
        catalog_as_of=runtime.catalog.as_of,
        catalog_digest=BUNDLED_RECIPES_DIGEST,
        framework=runtime.framework,
        device_index=CHOSEN_DEVICE_INDEX,
        port=runtime.port,
    )
    request = ReplayRequest(
        manifest_path=manifest_path,
        output_dir=output_dir,
        base_url=f"http://127.0.0.1:{runtime.port}/v1",
        endpoint_model=runtime.candidate.profile_id,
        client_backend="python",
        selection_kind=SelectionKind.BUNDLED_CATALOG_CANDIDATE,
        catalog_profile_id=runtime.candidate.profile_id,
        catalog_digest=runtime.catalog.digest,
        candidate_revision=runtime.candidate.hf_revision,
        managed_deployment=choice,
    )
    controller = LocalManagedReplayController(
        catalog_as_of=runtime.catalog.as_of, hardware=_two_gpu_hardware(), offer_collector=runtime.offer_collector
    )
    return controller, request


def _port_is_free(port: int) -> bool:
    """Report whether nothing listens on the port; recent client connections may still linger in TIME_WAIT."""
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


@pytest.mark.parametrize("framework", ("llama-cpp", "vllm"))
@pytest.mark.parametrize("entry_point", ("cli", "tui"))
def test_managed_run_binds_every_record_to_one_run_and_the_chosen_device(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry_point: str,
    framework: DeploymentFramework,
) -> None:
    runtime = _install_fake_runtime(tmp_path, monkeypatch, framework)
    manifest_path = write_replay_workload(tmp_path / "workload", name="managed-e2e", task_count=2)
    output_dir = tmp_path / "results"
    if entry_point == "cli":
        monkeypatch.setenv(SUBMIT_KEY_ENV, SUBMIT_KEY)
        with LocalSubmissionServer() as submission_server:
            status = main(
                [
                    "managed-run",
                    str(manifest_path),
                    "--output-dir",
                    str(output_dir),
                    "--profile-id",
                    runtime.candidate.profile_id,
                    "--framework",
                    framework,
                    "--device",
                    str(CHOSEN_DEVICE_INDEX),
                    "--client",
                    "python",
                    "--port",
                    str(runtime.port),
                    "--submit-base-url",
                    submission_server.base_url,
                    "--submit-key-env",
                    SUBMIT_KEY_ENV,
                ]
            )
        captured = capsys.readouterr()
        assert status == 0, captured.err
        # A configured submit key turns on the advisory allowlist check; this checkout is never listed.
        assert "self-reported only" in captured.err
        # The key is read for that check only; no console line or recorded file holds it.
        assert SUBMIT_KEY not in captured.out + captured.err
        assert all(SUBMIT_KEY.encode() not in path.read_bytes() for path in output_dir.iterdir())
    else:
        controller, request = _tui_launch(runtime, manifest_path, output_dir)
        assert asyncio.run(controller.execute(request, _RecordingObserver())).success

    assert sorted(path.name for path in output_dir.iterdir()) == [
        "deployment.json",
        "deployment.log",
        "failures.json",
        "measurement.json",
        "power.json",
        "qualification.json",
        "summary.json",
        "tasks.json",
        "telemetry.jsonl",
        "tools.json",
        "turns.jsonl",
    ]
    deployment_bytes = (output_dir / "deployment.json").read_bytes()
    deployment = orjson.loads(deployment_bytes)
    measurement = orjson.loads((output_dir / "measurement.json").read_bytes())
    summary = orjson.loads((output_dir / "summary.json").read_bytes())
    power = orjson.loads((output_dir / "power.json").read_bytes())
    qualification = orjson.loads((output_dir / "qualification.json").read_bytes())
    telemetry_header = orjson.loads((output_dir / "telemetry.jsonl").read_bytes().splitlines()[0])
    run_id = measurement["run_id"]
    assert summary["run_id"] == power["run_id"] == qualification["run_id"] == telemetry_header["run_id"] == run_id
    assert measurement["deployment_digest"] == f"sha256:{hashlib.sha256(deployment_bytes).hexdigest()}"
    assert deployment["deployment"]["catalog_digest"] == BUNDLED_RECIPES_DIGEST
    assert deployment["deployment"]["device_environment"] == {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": str(CHOSEN_DEVICE_INDEX),
    }
    for record in (deployment, measurement):
        assert [accelerator["name"] for accelerator in record["hardware"]["accelerators"]] == [CHOSEN_ACCELERATOR]
    # vLLM otherwise picks tools automatically and stops at the first parsed call; the rule lives in one place.
    expected_tool_choice = "none" if framework == "vllm" else None
    assert summary["config"]["sampling"]["extra_body"].get("tool_choice") == expected_tool_choice
    assert power["phases"][0]["sampled_power_energy_valid"] is True, power["phases"][0]
    assert _port_is_free(runtime.port)

    submission_path = tmp_path / "submission.json"
    with LocalSubmissionServer() as service:
        monkeypatch.setenv(GITHUB_API_URL_ENV, service.base_url)
        assert main(["prepare-submission", str(output_dir), "--output", str(submission_path)]) == 0
        assert main(["submit", str(submission_path), "--base-url", service.base_url, "--yes"]) == 0
    capsys.readouterr()
    encoded = submission_path.read_bytes()
    request = read_record(SubmissionRequest, encoded, "submission")
    body = request.deployment
    assert isinstance(body, ManagedDeployment)
    assert [captured.status for captured in service.service.captured] == [202]
    assert request.run_id == run_id
    assert body.profile_id == runtime.candidate.profile_id
    assert body.model_release_slug == runtime.candidate.model_release_slug
    assert body.recipe == runtime.catalog.recipe_text(runtime.candidate.profile_id)
    assert body.framework_version == FAKE_RUNTIME_VERSIONS[framework]
    assert body.framework_commit == fake_commit(FAKE_RUNTIME_REFS[framework])
    assert request.hardware.accelerator.product == CHOSEN_ACCELERATOR
    assert request.hardware.accelerator.driver_version == DRIVER_VERSION
    assert request.power is not None and request.power.sampled_power_energy_valid
    assert [outcome.probe_id for outcome in request.qualification.outcomes] == list(QUALIFICATION_PROBE_IDS)
    assert all(turn.cached_input_tokens is not None for turn in request.turns)
    assert str(tmp_path).encode() not in encoded


@pytest.mark.parametrize("cancel_run", (True, False))
async def test_a_stopped_managed_replay_stops_the_server_and_drops_its_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel_run: bool,
) -> None:
    runtime = _install_fake_runtime(tmp_path, monkeypatch, "llama-cpp")
    started = asyncio.Event()

    async def stopped_run_manifest(manifest_path: Path, config: RunConfig, *, observer: RunObserver) -> RunResult:
        del manifest_path, config, observer
        started.set()
        if not cancel_run:
            raise RuntimeError("fixture replay failure")
        await asyncio.Event().wait()
        raise AssertionError("a canceled replay never finishes")

    monkeypatch.setattr("agentperf_local.deployment.managed_run.run_manifest", stopped_run_manifest)
    controller, request = _tui_launch(
        runtime, write_replay_workload(tmp_path / "workload", name="managed-stop"), tmp_path / "results"
    )
    observer = _RecordingObserver()

    replay = asyncio.create_task(controller.execute(request, observer))
    async with asyncio.timeout(REPLAY_TIMEOUT_SECONDS):
        await started.wait()
    if cancel_run:
        replay.cancel()
    with pytest.raises(asyncio.CancelledError if cancel_run else RuntimeError):
        await replay

    assert [activity.kind for activity in observer.activities] == [
        RunActivityKind.SETUP_CHECKED,
        RunActivityKind.MODEL_CHECKING,
        RunActivityKind.MODEL_READY,
        RunActivityKind.SERVER_STARTING,
        RunActivityKind.SERVER_READY,
        RunActivityKind.GPU_VERIFIED,
        RunActivityKind.OUTPUT_POLICY_CHOSEN,
        RunActivityKind.QUALIFYING,
        RunActivityKind.QUALIFIED,
        RunActivityKind.REPLAY_STARTING,
        RunActivityKind.POWER_STARTED,
        RunActivityKind.SERVER_STOPPING,
        RunActivityKind.SERVER_STOPPED,
    ]
    # The log tail outlives the server, so its startup line reaches the view.
    assert any("offloaded 1/1 layers to GPU" in line for line in observer.server_log)
    assert (request.output_dir / "deployment.json").is_file()
    assert not (request.output_dir / "measurement.json").exists()
    assert _port_is_free(runtime.port)


def test_a_cli_managed_run_without_progress_or_power_runs_unobserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = _install_fake_runtime(tmp_path, monkeypatch, "llama-cpp")
    manifest_path = write_replay_workload(tmp_path / "workload", name="managed-unobserved")
    output_dir = tmp_path / "results"

    status = main(
        [
            "managed-run",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--profile-id",
            runtime.candidate.profile_id,
            "--framework",
            "llama-cpp",
            "--device",
            str(CHOSEN_DEVICE_INDEX),
            "--client",
            "python",
            "--port",
            str(runtime.port),
            "--no-power",
        ]
    )

    assert status == 0, capsys.readouterr().err
    summary = orjson.loads((output_dir / "summary.json").read_bytes())
    assert summary["observer"]["enabled"] is False
    assert summary["observer"]["duration_ms"] == 0


@pytest.mark.parametrize(
    ("entry_point", "requested_policy", "expected_policy"),
    (
        pytest.param("cli", "exact", None, id="cli-exact-refused"),
        pytest.param("cli", "recorded", "recorded", id="cli-recorded"),
        pytest.param("tui", None, "recorded", id="tui-adopts-recorded"),
    ),
)
def test_a_runtime_that_drops_ignore_eos_runs_only_under_the_recorded_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entry_point: str,
    requested_policy: str | None,
    expected_policy: str | None,
) -> None:
    """A runtime without ignore_eos, such as Splash, fails every exact turn, so the policy is settled first."""
    runtime = _install_fake_runtime(tmp_path, monkeypatch, "llama-cpp", "--drop-ignore-eos")
    manifest_path = write_replay_workload(tmp_path / "workload", name="managed-policy")
    output_dir = tmp_path / "results"
    if entry_point == "cli":
        assert requested_policy is not None
        status = main(
            [
                "managed-run",
                str(manifest_path),
                "--output-dir",
                str(output_dir),
                "--profile-id",
                runtime.candidate.profile_id,
                "--framework",
                "llama-cpp",
                "--client",
                "python",
                "--port",
                str(runtime.port),
                "--no-power",
                "--output-token-policy",
                requested_policy,
            ]
        )
        captured = capsys.readouterr()
        assert status == (1 if expected_policy is None else 0), captured.err
        if expected_policy is None:
            assert "server ignores ignore_eos" in captured.err
            assert "--output-token-policy recorded" in captured.err
            assert not (output_dir / "measurement.json").exists()
            assert not (output_dir / "deployment.json").exists()
            return
    else:
        controller, request = _tui_launch(runtime, manifest_path, output_dir)
        observer = _RecordingObserver()
        execution = asyncio.run(controller.execute(request, observer))
        assert execution.output_token_policy == expected_policy
        chosen = next(
            activity for activity in observer.activities if activity.kind is RunActivityKind.OUTPUT_POLICY_CHOSEN
        )
        assert chosen.ignore_eos_probe is not None
        assert chosen.ignore_eos_probe.output_token_policy == expected_policy

    summary = orjson.loads((output_dir / "summary.json").read_bytes())
    assert summary["config"]["output_tokens"]["policy"] == expected_policy
    assert _port_is_free(runtime.port)


def test_a_refused_runtime_stops_the_run_before_the_model_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A llama.cpp older than the recipe's floor is refused before the long model download, not after."""
    runtime = _install_fake_runtime(tmp_path, monkeypatch, "llama-cpp")
    downloads: list[str] = []

    def refuse(*_: object) -> None:
        raise ValueError("this recipe needs llama.cpp build 12828 or newer, but build 12774 is installed")

    def download(cache_root: Path, selected: ModelCandidate, **_: object) -> VerifiedDeployment:
        del cache_root
        downloads.append(selected.profile_id)
        raise AssertionError("the model was downloaded for a refused runtime")

    monkeypatch.setattr("agentperf_local.deployment.managed_run.require_installed_runtime", refuse)
    monkeypatch.setattr("agentperf_local.deployment.managed_run.ensure_model_artifacts", download)
    manifest_path = write_replay_workload(tmp_path / "workload", name="managed-refused-runtime")

    status = main(
        [
            "managed-run",
            str(manifest_path),
            "--output-dir",
            str(tmp_path / "results"),
            "--profile-id",
            runtime.candidate.profile_id,
            "--framework",
            "llama-cpp",
            "--port",
            str(runtime.port),
            "--no-power",
        ]
    )

    assert status == 1
    assert "build 12774 is installed" in capsys.readouterr().err
    assert downloads == []


def test_a_runtime_that_refuses_ignore_eos_with_tools_runs_exact_with_tool_choice_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A runtime that refuses ignore_eos with tools keeps the exact policy through tool_choice none."""
    runtime = _install_fake_runtime(tmp_path, monkeypatch, "llama-cpp", "--refuse-ignore-eos-with-tools")
    manifest_path = write_replay_workload(tmp_path / "workload", name="managed-tools-with-ignore-eos")
    output_dir = tmp_path / "results"

    status = main(
        [
            "managed-run",
            str(manifest_path),
            "--output-dir",
            str(output_dir),
            "--profile-id",
            runtime.candidate.profile_id,
            "--framework",
            "llama-cpp",
            "--client",
            "python",
            "--port",
            str(runtime.port),
            "--no-power",
        ]
    )

    assert status == 0, capsys.readouterr().err
    summary = orjson.loads((output_dir / "summary.json").read_bytes())
    assert summary["config"]["output_tokens"]["policy"] == "exact"
    assert summary["config"]["sampling"]["extra_body"]["tool_choice"] == "none"


@pytest.mark.parametrize("precreated", (True, False), ids=("user-folder", "pipeline-folder"))
def test_a_managed_run_that_fails_to_start_removes_only_a_folder_it_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], precreated: bool
) -> None:
    runtime = _install_fake_runtime(tmp_path, monkeypatch, "llama-cpp")

    def refuse_to_start(plan: DeploymentPlan, log_path: Path) -> None:
        del plan
        log_path.parent.mkdir(parents=True, exist_ok=True)
        raise RuntimeError("fixture start failure")

    monkeypatch.setattr("agentperf_local.deployment.managed_run.start_managed_deployment", refuse_to_start)
    output_dir = tmp_path / "results"
    if precreated:
        output_dir.mkdir()

    status = main(
        [
            "managed-run",
            str(write_replay_workload(tmp_path / "workload", name="managed-start-failure")),
            "--output-dir",
            str(output_dir),
            "--profile-id",
            runtime.candidate.profile_id,
            "--framework",
            "llama-cpp",
            "--client",
            "python",
            "--port",
            str(runtime.port),
        ]
    )

    assert status == 1
    assert "fixture start failure" in capsys.readouterr().err
    assert output_dir.is_dir() is precreated


@dataclass(slots=True)
class _FailingStopObserver(_RecordingObserver):
    """Raise when the server-stopping step arrives, as a broken view might."""

    def on_activity(self, activity: RunActivity) -> None:
        if activity.kind is RunActivityKind.SERVER_STOPPING:
            raise RuntimeError("fixture observer failure")
        self.activities.append(activity)


async def test_an_observer_failure_while_stopping_still_stops_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = _install_fake_runtime(tmp_path, monkeypatch, "llama-cpp")
    controller, request = _tui_launch(
        runtime, write_replay_workload(tmp_path / "workload", name="managed-observer-failure"), tmp_path / "results"
    )

    with pytest.raises(RuntimeError, match="fixture observer failure"):
        async with asyncio.timeout(REPLAY_TIMEOUT_SECONDS):
            await controller.execute(request, _FailingStopObserver())

    assert _port_is_free(runtime.port)

"""GPU-free launch regression tests: uv run python -m unittest discover -s gpu_baseline/gsm8k/tests."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "gpu_baseline/gsm8k"
COMMON = ROOT / "gpu_baseline/common"

# One recorder implements the external commands; the real launch, batch, node and staging scripts execute.
RECORDER = r'''
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

name, args = Path(sys.argv[1]).name, sys.argv[2:]
with open(os.environ["COMMAND_LOG"], "a") as log:
    log.write(json.dumps([name, args]) + "\n")

def wait_for(path):
    for _ in range(500):
        if path.exists():
            return
        time.sleep(.02)
    raise RuntimeError(f"stub timed out waiting for {path}")

if name == "sbatch":
    if os.environ.get("RUN_BATCH") == "1":
        index = next(i for i, arg in enumerate(args) if arg.endswith(".sbatch"))
        copied = Path(os.environ["STUB_ROOT"]) / "slurm_script"
        shutil.copyfile(args[index], copied)
        env = dict(os.environ, SLURM_JOB_ID="123", SLURM_JOB_NODELIST="node-[1-2]")
        sys.exit(subprocess.call(["bash", str(copied), *args[index + 1:]], env=env))
    print("Submitted batch job 123")
elif name == "scontrol":
    print("node-1\nnode-2")
elif name == "srun":
    sys.exit(subprocess.call(args[args.index("bash"):]))
elif name == "ip":
    print("1.1.1.1 via 10.0.0.1 dev eth0 src " + os.environ.get("NODE_IP", "10.0.0.2"))
elif name == "sleep":
    time.sleep(.02)
elif name == "docker":
    if args[:2] == ["image", "inspect"]:
        if os.environ.get("MISSING_IMAGE") == "1" and "--format" not in args:
            sys.exit(1)
        print("sha256:test-image")
    elif args[0] == "run" and "/opt/gpu_baseline/common/ray_entry.sh" in args:
        ray = Path(next(a[:-5] for a in args if a.endswith(":/ray")))
        index = args.index("/opt/gpu_baseline/common/ray_entry.sh")
        role = args[index + 1]
        if role == "head":
            (ray / "head_ready").write_text("10.0.0.2:6379")
            wait_for(ray / "worker_started")
            (ray / "done").touch()
            sys.exit(int(os.environ.get("TRAIN_RC", "0")))
        else:
            (ray / "worker_started").touch()
            wait_for(ray / "done")
'''


class LaunchTests(unittest.TestCase):
    def setUp(self):
        storage = ROOT / ".docker-data"
        storage.mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="launch-test-", dir=storage)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.work = self.root / "work with spaces"
        for name in ("models/Qwen3-8B", "models/Qwen3.8-27B", "gsm8k_4k"):
            (self.work / name).mkdir(parents=True)
        (self.work / "models/Qwen3.8-27B/config.json").write_text("{}")
        self.log = self.root / "commands.jsonl"
        recorder = self.root / "record.py"
        recorder.write_text(RECORDER)
        for command in ("docker", "sbatch", "srun", "scontrol", "ip", "sleep"):
            stub = self.bin / command
            stub.write_text(
                '#!/usr/bin/env bash\nexec uv run --no-project python "$TEST_RECORDER" "$0" "$@"\n'
            )
            stub.chmod(0o755)
        self.env = {
            key: value for key, value in os.environ.items()
            if key not in {
                "MODEL", "THINK", "STEPS", "DOCKER", "IMAGE_TAR", "LOCAL_MODEL_ROOT",
                "GPU_BASELINE_DIR", "SLURM_JOB_ID", "RAY_ADDRESS",
            }
        }
        self.env.update(
            PATH=f"{self.bin}:{os.environ['PATH']}",
            UV_CACHE_DIR="/tmp/gpu-gsm8k-test-uv",
            GPU_BASELINE_IMAGE="test:gpu",
            WORK_PATH=str(self.work),
            TEST_RECORDER=str(recorder),
            COMMAND_LOG=str(self.log),
            STUB_ROOT=str(self.root),
        )

    def launch(self, model, overrides, settings):
        env = dict(self.env, **settings)
        if model is not None:
            env["MODEL"] = model
        return subprocess.run(
            ["bash", str(TASK / "launch.sh"), *overrides],
            cwd=self.root, env=env, text=True, capture_output=True, timeout=30,
        )

    def calls(self, name):
        rows = self.log.read_text().splitlines() if self.log.exists() else []
        return [args for command, args in map(json.loads, rows) if command == name]

    def test_explicit_model_before_any_side_effect(self):
        for model in (None, "", "7b"):
            with self.subTest(model=model):
                result = self.launch(model, [], {"GPU_BASELINE_IMAGE": "", "WORK_PATH": ""})
                self.assertEqual(result.returncode, 2)
                self.assertIn("8b", result.stderr)
                self.assertIn("27b", result.stderr)
                self.assertFalse(self.log.exists())
                self.assertFalse((self.work / "runs").exists())

    def test_8b_mounts_defaults_and_quoted_overrides(self):
        overrides = ['trainer.experiment_name="a b"', "trainer.total_training_steps=3"]
        result = self.launch("8b", overrides, {})
        self.assertEqual(result.returncode, 0, result.stderr)
        args, = self.calls("docker")
        for item in (
            f"{self.work}/models/Qwen3-8B:/model:ro",
            f"{self.work}/gsm8k_4k:/data/gsm8k_4k:ro",
            "MODEL=8b", "THINK=0", "STEPS=50", "QWEN38_TOKEN_MASK=0",
        ):
            self.assertIn(item, args)
        self.assertEqual(args[-4:], ["bash", "/opt/gpu_baseline/gsm8k/run.sh", *overrides])
        self.assertEqual(self.calls("sbatch"), [])

    def test_8b_explicit_settings_and_docker_wrapper(self):
        result = self.launch("8b", [], {"THINK": "1", "STEPS": "2", "DOCKER": "env docker"})
        self.assertEqual(result.returncode, 0, result.stderr)
        args, = self.calls("docker")
        self.assertIn("THINK=1", args)
        self.assertIn("STEPS=2", args)

    def test_27b_submission_resolves_helpers(self):
        overrides = ['trainer.logger=[console,file]', 'trainer.experiment_name="a b"']
        result = self.launch("27b", overrides, {"GPU_BASELINE_DIR": "/wrong/path"})
        self.assertEqual(result.returncode, 0, result.stderr)
        args, = self.calls("sbatch")
        self.assertIn(str(COMMON / "run_2node.sbatch"), args)
        self.assertIn(str(COMMON), args)
        self.assertIn("gpu-27b-think0", args)
        self.assertIn("QWEN38_TOKEN_MASK=1", args)
        self.assertEqual(args[-4:], ["bash", "/opt/gpu_baseline/gsm8k/run.sh", *overrides])
        self.assertEqual(self.calls("docker"), [])

    def test_27b_copied_batch_both_nodes_and_staging(self):
        overrides = ['trainer.experiment_name="a b"', "trainer.save_freq=2"]
        local = self.root / "local models"
        result = self.launch("27b", overrides, {
            "RUN_BATCH": "1", "THINK": "1", "STEPS": "2",
            "DOCKER": "env docker", "IMAGE_TAR": "/shared/image with spaces.tar",
            "MISSING_IMAGE": "1", "LOCAL_MODEL_ROOT": str(local),
        })
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        calls = self.calls("docker")
        runs = [args for args in calls if args[0] == "run"]
        self.assertEqual(len(runs), 2)
        for args in runs:
            for item in (
                "MODEL=27b", "THINK=1", "STEPS=2", "QWEN38_TOKEN_MASK=1",
                f"{local}/Qwen3.8-27B:/model:ro",
                f"{self.work}/gsm8k_4k:/data/gsm8k_4k:ro",
            ):
                self.assertIn(item, args)
        head = next(args for args in runs if "head" in args)
        worker = next(args for args in runs if "worker" in args)
        self.assertEqual(head[-4:], ["bash", "/opt/gpu_baseline/gsm8k/run.sh", *overrides])
        self.assertEqual(worker[-3:], ["worker", "10.0.0.2", "10.0.0.2"])
        self.assertEqual(sum(args[:2] == ["load", "-i"] for args in calls), 2)
        self.assertTrue((local / "Qwen3.8-27B/.staged").is_file())
        self.assertEqual(len(self.calls("srun")), 2)
        self.assertEqual((self.work / "runs/gpu-27b-think1-123/ray").stat().st_mode & 0o777, 0o700)

    def test_27b_training_failure_reaches_batch_exit(self):
        result = self.launch("27b", [], {"RUN_BATCH": "1", "TRAIN_RC": "7"})
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)

    def test_training_entry_preserves_override_precedence(self):
        stub = self.bin / "uv"
        stub.write_text(
            '#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$TRAIN_ARGS"\n'
            'printf "%s\\n" "$QWEN38_TOKEN_MASK" > "$TRAIN_MASK"\n'
        )
        stub.chmod(0o755)
        output = self.root / "training-args"
        mask = self.root / "training-mask"
        overrides = ["trainer.total_training_steps=3", 'trainer.experiment_name="a b"']
        for model, config, expected_mask in (("8b", "qwen3_8b", "0"), ("27b", "qwen38_27b", "1")):
            with self.subTest(model=model):
                result = subprocess.run(
                    ["bash", str(TASK / "run.sh"), *overrides], cwd=self.root,
                    env=dict(self.env, MODEL=model, THINK="1", STEPS="2",
                             MODEL_DIR="/model", DATA_DIR="/data/gsm8k_4k", RUN_DIR="/runs",
                             TRAIN_ARGS=str(output), TRAIN_MASK=str(mask)),
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                args = output.read_bytes().decode().split("\0")[:-1]
                self.assertEqual(args, [
                    "run", "--no-project", "python", "-m", "verl.trainer.main_ppo",
                    "--config-path", str(TASK / "config"), "--config-name", config,
                    "data.apply_chat_template_kwargs.enable_thinking=true",
                    "trainer.total_training_steps=2", *overrides,
                ])
                self.assertEqual(mask.read_text().strip(), expected_mask)

    def test_non_private_node_rejected_before_docker(self):
        out = self.root / "run"
        out.mkdir()
        result = subprocess.run(
            ["bash", str(COMMON / "node.sh"), "head", str(out),
             str(self.work / "models/Qwen3.8-27B"), str(self.work / "gsm8k_4k"),
             "/data/gsm8k_4k", "", "MODEL=27b", "--", "bash", "/training.sh"],
            env=dict(self.env, NODE_IP="203.0.113.1"), capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("non-private", result.stderr)
        self.assertEqual(self.calls("docker"), [])


if __name__ == "__main__":
    unittest.main()

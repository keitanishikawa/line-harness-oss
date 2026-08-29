"""ulx の純ロジックと、バックグラウンド学習の一連の流れをテストする。

ultralytics 本体は入れずに、偽の `yolo` 実行ファイルを venv に置いて代用する。
"""

import importlib.util
import json
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from importlib.machinery import SourceFileLoader
from pathlib import Path

ULX_PATH = Path(__file__).resolve().parents[1] / "ulx"


def load_ulx():
    loader = SourceFileLoader("ulx", str(ULX_PATH))
    spec = importlib.util.spec_from_loader("ulx", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


ulx = load_ulx()


class ParseKVTest(unittest.TestCase):
    def test_json_values_are_typed(self):
        got = ulx.parse_kv(["epochs=50", "batch=32", "amp=true", "lr0=0.01"])
        self.assertEqual(got, {"epochs": 50, "batch": 32, "amp": True, "lr0": 0.01})

    def test_plain_strings_stay_strings(self):
        got = ulx.parse_kv(["model=yolo11n.pt", "data=coco8.yaml", "device=0,1"])
        self.assertEqual(got["model"], "yolo11n.pt")
        self.assertEqual(got["data"], "coco8.yaml")
        self.assertEqual(got["device"], "0,1")

    def test_rejects_bad_input(self):
        with self.assertRaises(ValueError):
            ulx.parse_kv(["epochs"])
        with self.assertRaises(ValueError):
            ulx.parse_kv(["=50"])


class YoloArgsTest(unittest.TestCase):
    def test_renders_python_types_for_ultralytics_cli(self):
        got = ulx.yolo_args(
            {"epochs": 50, "amp": True, "exist_ok": False, "device": [0, 1], "model": "yolo11n.pt"}
        )
        self.assertEqual(got, ["epochs=50", "amp=True", "exist_ok=False", "device=0,1", "model=yolo11n.pt"])


class RunIdTest(unittest.TestCase):
    def test_avoids_collision(self):
        first = ulx.new_run_id("train", set())
        second = ulx.new_run_id("train", {first})
        self.assertNotEqual(first, second)
        self.assertTrue(second.startswith(first))


class RemoteFlagTest(unittest.TestCase):
    def test_strips_only_remote_flags(self):
        argv = ["--remote", "user@gpu", "--remote-dir", "~/ulx", "train", "--set", "epochs=1"]
        self.assertEqual(ulx.strip_remote_flags(argv), ["train", "--set", "epochs=1"])

    def test_keeps_values_that_look_like_remote_dir(self):
        argv = ["--remote-dir", "~/ulx", "predict", "--source", "~/ulx"]
        self.assertEqual(ulx.strip_remote_flags(argv), ["predict", "--source", "~/ulx"])

    def test_supports_equals_form(self):
        argv = ["--remote=user@gpu", "--remote-dir=~/w", "doctor"]
        self.assertEqual(ulx.strip_remote_flags(argv), ["doctor"])

    def test_builds_quoted_ssh_command(self):
        cmd = ulx.build_remote_command("user@gpu", "/workspace/ulx", ["train", "--set", "data=my set.yaml"])
        self.assertEqual(cmd[0], "ssh")
        self.assertEqual(cmd[1], "user@gpu")
        self.assertIn("cd /workspace/ulx && ./ulx", cmd[2])
        self.assertIn("'data=my set.yaml'", cmd[2])


class RemotePathQuotingTest(unittest.TestCase):
    """`~` はリモートのシェルに展開させたいので、クォートの外に出す必要がある。"""

    def test_tilde_stays_unquoted(self):
        self.assertEqual(ulx.quote_remote_path("~/ulx"), "~/ulx")
        self.assertEqual(ulx.quote_remote_path("~"), "~")

    def test_tilde_path_with_space_quotes_only_the_rest(self):
        self.assertEqual(ulx.quote_remote_path("~/my dir"), "~/'my dir'")

    def test_absolute_path_is_quoted_normally(self):
        self.assertEqual(ulx.quote_remote_path("/work space/ulx"), "'/work space/ulx'")

    def test_remote_command_keeps_tilde_expandable(self):
        cmd = ulx.build_remote_command("user@gpu", "~/ulx", ["doctor"])
        self.assertIn("cd ~/ulx && ./ulx doctor", cmd[2])
        self.assertNotIn("'~", cmd[2])


class ResultsCsvTest(unittest.TestCase):
    def test_reads_last_row_and_counts_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            path.write_text(
                "epoch,train/box_loss,metrics/mAP50-95(B)\n1,1.5,0.10\n2,1.2,0.35\n",
                encoding="utf-8",
            )
            got = ulx.read_results_csv(path)
            self.assertEqual(got["rows"], 2)
            self.assertEqual(got["epoch"], 2.0)
            self.assertAlmostEqual(got["metrics/mAP50-95(B)"], 0.35)

    def test_missing_file_is_empty(self):
        self.assertEqual(ulx.read_results_csv(Path("/nonexistent/results.csv")), {})


class TrainLifecycleTest(unittest.TestCase):
    """偽の yolo を使って train → status → logs → runs の流れを通しで確認する。"""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        bin_dir = self.root / ".venv-ul" / "bin"
        bin_dir.mkdir(parents=True)
        (bin_dir / "python").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        # 偽 yolo: project=/name= から出力先を割り出し、results.csv と best.pt を書いて終わる
        (bin_dir / "yolo").write_text(
            "#!/bin/sh\n"
            'echo "fake yolo: $@"\n'
            'for a in "$@"; do\n'
            '  case "$a" in project=*) project=${a#project=};; name=*) name=${a#name=};; esac\n'
            "done\n"
            'out="$project/$name"\n'
            'mkdir -p "$out/weights"\n'
            'printf "epoch,metrics/mAP50-95(B)\\n1,0.42\\n" > "$out/results.csv"\n'
            'touch "$out/weights/best.pt" "$out/weights/last.pt"\n'
            'echo done\n',
            encoding="utf-8",
        )
        for name in ("python", "yolo"):
            path = bin_dir / name
            path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

    def tearDown(self):
        self.tmp.cleanup()

    def run_ulx(self, *args):
        proc = subprocess.run(
            [sys.executable, str(ULX_PATH), "--workdir", str(self.root), *args],
            capture_output=True,
            text=True,
        )
        payload = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else None
        return proc, payload

    def test_background_train_reaches_succeeded(self):
        proc, payload = self.run_ulx("train", "--set", "model=yolo11n.pt", "data=coco8.yaml", "epochs=1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(payload["ok"])
        run_id = payload["run"]["run_id"]
        self.assertEqual(payload["run"]["state"], "running")

        status = None
        for _ in range(60):  # 偽 yolo はすぐ終わるが、念のため 6 秒まで待つ
            _, status = self.run_ulx("status", run_id)
            if status["run"]["state"] != "running":
                break
            time.sleep(0.1)

        self.assertEqual(status["run"]["state"], "succeeded")
        self.assertEqual(status["run"]["returncode"], 0)
        self.assertEqual(status["run"]["epochs_done"], 1)
        self.assertTrue(status["run"]["best_weights"].endswith("best.pt"))

        _, logs = self.run_ulx("logs", run_id, "--tail", "50")
        self.assertTrue(any("fake yolo" in line for line in logs["lines"]))

        _, listing = self.run_ulx("runs")
        self.assertEqual(listing["count"], 1)
        self.assertEqual(listing["runs"][0]["run_id"], run_id)

    def test_stop_kills_a_long_running_job(self):
        # 偽 yolo を「終わらない学習」に差し替えて、stop が本当に止められるか確認する
        yolo = self.root / ".venv-ul" / "bin" / "yolo"
        yolo.write_text('#!/bin/sh\necho "long run"\nsleep 300\n', encoding="utf-8")
        yolo.chmod(yolo.stat().st_mode | stat.S_IEXEC)

        _, started = self.run_ulx("train", "--set", "model=yolo11n.pt", "data=coco8.yaml")
        run_id = started["run"]["run_id"]
        pid = started["run"]["pid"]
        self.assertTrue(ulx.pid_alive(pid))

        proc, stopped = self.run_ulx("stop", run_id)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(stopped["ok"])
        self.assertEqual(stopped["run"]["state"], "stopped")
        self.assertFalse(ulx.pid_alive(pid))

    def test_missing_required_params_are_reported(self):
        proc, payload = self.run_ulx("train", "--set", "epochs=1")
        self.assertEqual(proc.returncode, 2)
        self.assertFalse(payload["ok"])
        self.assertEqual(sorted(payload["missing"]), ["data", "model"])

    def test_doctor_without_venv_explains_next_step(self):
        with tempfile.TemporaryDirectory() as empty:
            proc = subprocess.run(
                [sys.executable, str(ULX_PATH), "--workdir", empty, "doctor"],
                capture_output=True,
                text=True,
            )
            payload = json.loads(proc.stdout)
            self.assertEqual(proc.returncode, 2)
            self.assertFalse(payload["ok"])
            self.assertIn("setup", payload["hint"])


if __name__ == "__main__":
    unittest.main()

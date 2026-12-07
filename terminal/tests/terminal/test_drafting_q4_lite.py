"""DFlash2 for a Qwen4-35B target (the q4_lite geometry: Melc-L, Qwen4-35B-A3B quantizations) whose run config names its drafter pack: upstream
#7927's q4_lite_draft_mode in strata_control/drafting.py, with QuantLab's three changes (12/08):
  - a config written for the MTP (the launcher's --mtp-max-t 4 --lookup-max-t 12) starts DFlash2 without those two: --mtp-max-t caps DFlash2's
    window too (generate.cpp set_max_drafts), and the engine leaves --lookup-max-t off with DFlash2.  The person's own (user_args) stay.
  - the tap: a pack of RadixArk's Qwen4 drafter (its cfg source line, or hidden 2048 with taps 19..35) gets --draft-tap block-input unless the
    config gives a tap.
  - the MTP retry stays (upstream turns it off for this case): an Auto start that picked DFlash2 and ends before it is ready starts again with
    the MTP form of the same config (serve/server.py mtp_retry_args).
Other backends (HIP...) and an engine without --draft-fallback start the MTP.  Runs with the standard library:
    cd terminal && python -m unittest tests.terminal.test_drafting_q4_lite -v"""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server
from strata_control import drafting

RADIX = b"cfg hidden 2048\ncfg layers 5\ncfg taps 19,23,27,31,35\ncfg vocab 248320\ncfg source RadixArk/Qwen4-35B-A3B-Dflash2\n"
MTP_FORM = ["--spec", "6", "--mtp-max-t", "4", "--spec-min-p", "0.5", "--lookup-max-t", "12", "--mtp", "/models/melc-shared/mtp-rt"]


def write_pack(folder: Path, name: str, index: bytes) -> Path:
    p = folder / name
    p.write_bytes(struct.pack("<4sII", b"DF2P", 1, len(index)) + index + bytes(64))
    return p


def flag(args: list[str], name: str) -> str | None:
    return args[args.index(name) + 1] if name in args else None


class Q4LiteDrafting(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.pack = write_pack(self.dir, "qwen4-35b-a3b-df2-q8-sel4.pack", RADIX)

    def tearDown(self):
        self.tmp.cleanup()

    def daily(self, **extra):
        """the launcher's run config of Melc-L (shape q4_lite, the MTP form) with the DFlash2 pack named"""
        cfg = {"model_name": "melc-l", "shape": "q4_lite", "cwd": str(self.dir),
               "args": ["--expert-cache", "auto", *MTP_FORM, "--draft", "dflash2", "--draft-model", str(self.pack)]}
        cfg.update(extra)
        return cfg

    def test_cuda_starts_dflash2_without_the_mtp_window_caps(self):
        cfg = self.daily()
        choice = drafting.apply(cfg, backend="cuda")
        args = cfg["args"]
        self.assertEqual(choice.drafter, "dflash2")
        self.assertEqual(args.count("--draft"), 1)
        self.assertEqual(flag(args, "--draft"), "dflash2")
        self.assertEqual(flag(args, "--draft-model"), str(self.pack))
        self.assertEqual(flag(args, "--draft-fallback"), "none")
        self.assertEqual(flag(args, "--draft-tap"), "block-input")
        self.assertEqual(flag(args, "--spec"), "6")
        self.assertEqual(flag(args, "--draft-conf"), "0.35")
        self.assertNotIn("--mtp-max-t", args)
        self.assertNotIn("--lookup-max-t", args)
        self.assertEqual(flag(args, "--mtp"), "/models/melc-shared/mtp-rt")   # the head's subset (DIR/draft_vocab.bin); no MTP layer is loaded
        self.assertEqual(flag(args, "--expert-cache"), "auto")

    def test_the_persons_own_window_flags_stay(self):
        cfg = self.daily(user_args=["--mtp-max-t", "8"])
        drafting.apply(cfg, backend="cuda")
        self.assertEqual(flag(cfg["args"], "--mtp-max-t"), "8")
        self.assertNotIn("--lookup-max-t", cfg["args"])

    def test_config_tap_wins_and_other_packs_get_no_tap(self):
        cfg = self.daily(draft_tap="output")
        drafting.apply(cfg, backend="cuda")
        self.assertNotIn("--draft-tap", cfg["args"])
        other = write_pack(self.dir, "other.pack", b"cfg hidden 2560\ncfg taps 5,15,25,35,45\n")
        cfg = self.daily()
        cfg["args"][cfg["args"].index("--draft-model") + 1] = str(other)
        self.assertEqual(drafting.apply(cfg, backend="cuda").drafter, "dflash2")
        self.assertNotIn("--draft-tap", cfg["args"])

    def test_hip_and_an_engine_without_the_fallback_start_the_mtp(self):
        cfg = self.daily()
        choice = drafting.apply(cfg, backend="hip")
        self.assertEqual((choice.drafter, choice.note), ("mtp", drafting.NOT_THIS_CARD))
        self.assertNotIn("--draft", cfg["args"])
        self.assertNotIn("--draft-model", cfg["args"])
        self.assertEqual(flag(cfg["args"], "--mtp-max-t"), "4")
        self.assertEqual(flag(cfg["args"], "--lookup-max-t"), "12")
        cfg = self.daily()
        with mock.patch.object(drafting, "engine_form", return_value=drafting.FORM_NONE):
            choice = drafting.apply(cfg, backend="cuda")
        self.assertEqual((choice.drafter, choice.note), ("mtp", drafting.NOT_SERVED))
        self.assertNotIn("--draft-model", cfg["args"])

    def test_mtp_and_off_choices(self):
        for mode in ("mtp", "off"):
            cfg = self.daily(drafting=mode)
            self.assertEqual(drafting.apply(cfg, backend="cuda").drafter, mode)
            self.assertNotIn("--draft", cfg["args"])
            self.assertNotIn("--draft-model", cfg["args"])
            self.assertEqual("--mtp" in cfg["args"], mode == "mtp")
            if mode == "mtp":
                self.assertEqual(flag(cfg["args"], "--mtp-max-t"), "4")

    def test_mtp_retry_is_the_mtp_form_of_the_same_config(self):
        cfg = self.daily()
        with mock.patch.object(drafting, "hardware_for", return_value=("cuda", ["sm_86"])):
            first = server.engine_args(dict(cfg, args=list(cfg["args"])), announce=False)
            alt = server.mtp_retry_args(dict(cfg, args=list(cfg["args"])), None)
        self.assertEqual(flag(first, "--draft"), "dflash2")
        self.assertIsNotNone(alt)
        self.assertNotIn("--draft", alt)
        self.assertNotIn("--draft-model", alt)
        self.assertEqual(flag(alt, "--mtp-max-t"), "4")
        self.assertEqual(flag(alt, "--lookup-max-t"), "12")

    def test_named_pack_without_mtp_folder_gets_the_shipped_subset(self):
        subset = self.dir / "draft_vocab.bin"
        subset.write_bytes(bytes(4))
        cfg = {"exe": "component:strata-q4-lite", "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
        with mock.patch.object(drafting, "shipped_vocab", return_value=subset):
            choice = drafting.apply(cfg, backend="cuda")
        self.assertEqual(choice.drafter, "dflash2")
        self.assertEqual(flag(cfg["args"], "--mtp-draft-vocab"), str(subset))
        self.assertEqual(flag(cfg["args"], "--draft-model"), "q4.pack")
        self.assertGreaterEqual(int(flag(cfg["args"], "--spec")), 2)

    def test_no_named_pack_is_not_this_branch(self):
        cfg = {"exe": "component:strata-q4-lite", "model_name": "Qwen4-35B-A3B", "args": []}
        self.assertIsNone(drafting.q4_lite_draft_mode(cfg))
        choice = drafting.apply(cfg, backend="cuda", data_dir=self.dir)
        self.assertNotEqual(choice.drafter, "dflash2")
        self.assertNotIn("--draft-model", cfg["args"])
        cfg = {"model_name": "melc-l", "shape": "q4_lite", "args": [*MTP_FORM]}   # the MTP form alone: no pack named
        self.assertIsNone(drafting.q4_lite_draft_mode(cfg))

    def test_arch_only_config_reads_the_relative_pack(self):
        write_pack(self.dir, "q4.pack", b"cfg hidden 2048\ncfg taps 19,23,27,31,35\n")
        cfg = {"arch": "qwen4exp", "cwd": str(self.dir), "drafting": "dflash2", "args": ["--draft-model", "q4.pack"]}
        self.assertEqual(drafting.apply(cfg, backend="cuda").drafter, "dflash2")
        self.assertEqual(flag(cfg["args"], "--draft-model"), "q4.pack")
        self.assertEqual(flag(cfg["args"], "--draft-tap"), "block-input")

    def test_another_model_is_not_this_branch(self):
        cfg = {"model_name": "qwen3.8-flash-next-gyro-gyro-s", "args": ["--draft", "dflash2", "--draft-model", "x.pack"]}
        self.assertIsNone(drafting.q4_lite_draft_mode(cfg))


if __name__ == "__main__":
    unittest.main()

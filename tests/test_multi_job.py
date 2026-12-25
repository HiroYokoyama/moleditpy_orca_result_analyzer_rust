"""Compound / ``$new_job`` outputs: each job's values stay with that job.

The fixture joins the benzene Opt Freq and NMR samples the way ORCA 6 prints a
two-job run: one input echo with ``$new_job`` and a ``$$$ JOB NUMBER n $$$``
banner before each job's body.
"""

import contextlib
import io
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(__file__))
from _parser_loader import load_standalone_parser

import gui_harness

OrcaParser = load_standalone_parser("orca_parser_multi_job").OrcaParser

SAMPLES = os.path.join(os.path.dirname(__file__), "sample_outputs", "basic")
_END = "****END OF INPUT****"


def _read(name):
    with open(os.path.join(SAMPLES, name), encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _banner(n):
    return f"\n                 $$$$$$$$$$$$$$$$  JOB NUMBER  {n} $$$$$$$$$$$$$$\n"


def two_job_output():
    """benzene-opt.out then benzene-opt-nmr.out as jobs 1 and 2 of one run."""
    opt, nmr = _read("benzene-opt.out"), _read("benzene-opt-nmr.out")
    head, opt_body = opt.split(_END, 1)
    nmr_body = nmr.split(_END, 1)[1]
    echo = "|100> $new_job\n|101> ! B3LYP def2-SVP NMR\n|102> * xyzfile 0 1 benzene-opt.xyz\n"
    head = head.rsplit("\n", 1)[0] + "\n" + echo + "|103>                          "
    return head + _END + "\n" + _banner(1) + opt_body + _banner(2) + nmr_body


def _parse(text):
    parser = OrcaParser()
    parser.load_from_memory(text)
    return parser


class TestJobsAreKeptApart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = _parse(two_job_output())
        cls.opt = _parse(_read("benzene-opt.out")).data
        cls.nmr = _parse(_read("benzene-opt-nmr.out")).data

    def test_each_job_is_listed_with_its_keywords(self):
        jobs = self.parser.data["jobs"]
        self.assertEqual([j["index"] for j in jobs], [1, 2])
        self.assertEqual(jobs[0]["keywords"], "B3LYP def2-SVP Opt Freq")
        self.assertEqual(jobs[1]["keywords"], "B3LYP def2-SVP NMR")

    def test_each_job_reports_its_own_energy_and_thermochemistry(self):
        job1, job2 = self.parser.data["jobs"]
        self.assertEqual(job1["scf_energy"], self.opt["scf_energy"])
        self.assertEqual(job1["thermal"]["gibbs"], self.opt["thermal"]["gibbs"])
        self.assertTrue(job1["optimized"])
        self.assertEqual(job2["scf_energy"], self.nmr["scf_energy"])
        self.assertIsNone(job2["thermal"])
        self.assertEqual(job2["n_nmr_shieldings"], len(self.nmr["nmr_shielding"]))

    def test_top_level_keys_are_the_last_job_without_borrowing(self):
        data = self.parser.data
        self.assertEqual(data["scf_energy"], self.nmr["scf_energy"])
        self.assertEqual(data["nmr_shielding"], self.nmr["nmr_shielding"])
        self.assertEqual(data["thermal"], {})
        self.assertEqual(data["frequencies"], [])

    def test_full_data_of_an_earlier_job_is_available(self):
        job1 = self.parser.job_data[0]
        self.assertEqual(job1["thermal"]["gibbs"], self.opt["thermal"]["gibbs"])
        self.assertEqual(len(job1["frequencies"]), len(self.opt["frequencies"]))
        self.assertEqual(job1["termination_status"], "Terminated normally")

    def test_single_job_output_lists_one_job(self):
        jobs = self.opt["jobs"]
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["index"], 1)
        self.assertEqual(jobs[0]["keywords"], "B3LYP def2-SVP Opt Freq")

    def test_progress_runs_once_across_all_jobs(self):
        seen = []
        OrcaParser().load_from_memory(
            two_job_output(), progress=lambda d, t, label: seen.append((d, t))
        )
        done = [d for d, _ in seen]
        self.assertEqual(done, sorted(done))
        self.assertEqual(seen[-1][0], seen[-1][1])
        self.assertEqual(len({t for _, t in seen}), 1)


M = gui_harness.load_isolated("cli")


def _cli(path, *extra):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = M.main(["parse", path, *extra])
    return code, out.getvalue(), err.getvalue()


class TestSummaryNamesTheJob(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls._tmp.name, "benzene-opt-nmr-2jobs.out")
        with open(cls.path, "w", encoding="utf-8") as fh:
            fh.write(two_job_output())

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_values_are_tagged_and_every_job_is_listed(self):
        code, out, _ = _cli(self.path)
        self.assertEqual(code, 0)
        scf = next(line for line in out.splitlines() if line.startswith("Energy:"))
        self.assertTrue(scf.endswith("[job 2]"))
        self.assertNotIn("Gibbs:", out)
        self.assertIn("Jobs:        2 in this run; values above are from job 2", out)
        self.assertIn("  Job 1:     B3LYP def2-SVP Opt Freq", out)
        self.assertIn("G -", out)

    def test_job_option_selects_an_earlier_job(self):
        code, out, _ = _cli(self.path, "--job", "1")
        self.assertEqual(code, 0)
        self.assertIn("Gibbs:", out)
        self.assertIn("Frequencies:", out)

    def test_unknown_job_is_an_error(self):
        code, _, err = _cli(self.path, "--job", "3", "--json")
        self.assertEqual(code, 2)
        self.assertIn("no job 3", err)


G = gui_harness.load_isolated("gui")


class TestJobSelector(unittest.TestCase):
    def setUp(self):
        self.parser = _parse(two_job_output())
        self.dlg = G.OrcaResultAnalyzerDialog(
            MagicMock(), self.parser, "", context=MagicMock()
        )
        for name in ("load_structure_3d", "update_button_states"):
            patcher = patch.object(self.dlg, name)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_a_window_opened_with_a_file_lists_its_jobs(self):
        self.assertEqual(self.dlg.cmb_job.count(), 2)
        self.assertEqual(self.dlg.cmb_job.currentIndex(), 1)

    def test_selecting_a_job_swaps_the_data_every_dialog_reads(self):
        last = self.parser.data
        self.dlg.select_job(0)
        self.assertIs(self.parser.data, self.parser.job_data[0])
        self.assertIn("gibbs", self.parser.data["thermal"])
        self.dlg.select_job(1)
        self.assertIs(self.parser.data, last)

    def test_a_refused_close_keeps_the_current_job(self):
        last = self.parser.data
        with patch.object(self.dlg, "close_all_sub_dialogs", return_value=False):
            self.dlg.select_job(0)
        self.assertIs(self.parser.data, last)


def compound_output():
    """The same two jobs as steps of a %compound input, with the banners and
    input echoes of ORCA 6.0.1."""
    head, opt = _read("benzene-opt.out").split(_END, 1)
    nmr = _read("benzene-opt-nmr.out").split(_END, 1)[1]
    bar = "#" * 80

    def step(name, keywords=""):
        text = f"\n{bar}\n\n\n{' ' * 32}COMPOUND JOB {name} \n\n{bar}\n"
        if keywords:
            text += f"INPUT FILE\n|  1>     ! {keywords}\n|  2>      {_END}\n"
        return text

    start = head.index("INPUT FILE")
    return (
        head[:start]
        + step("MainJOB")
        + f"INPUT FILE\n|  1> %maxcore 1400\n|  2>      {_END}\n"
        + step(" 1", "B3LYP Opt Freq")
        + opt
        + step(" 2", "B3LYP NMR")
        + nmr
    )


class TestCompoundSteps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parser = _parse(compound_output())

    def test_each_step_is_a_job_with_its_own_keywords(self):
        jobs = self.parser.data["jobs"]
        self.assertEqual([j["index"] for j in jobs], [1, 2])
        self.assertEqual([j["keywords"] for j in jobs], ["B3LYP Opt Freq", "B3LYP NMR"])

    def test_the_last_step_has_nothing_of_the_first(self):
        first, last = self.parser.job_data
        self.assertTrue(first["frequencies"])
        self.assertFalse(last["frequencies"])
        self.assertTrue(last["nmr_shielding"])



if __name__ == "__main__":
    unittest.main()

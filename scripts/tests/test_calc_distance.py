#!/usr/bin/env python3
"""Unit tests for scripts/calc_distance.py (offline; no network).

Run with:
    python3 -m unittest discover -s scripts/tests
"""

import importlib.util
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPT = os.path.abspath(os.path.join(_HERE, "..", "calc_distance.py"))
_spec = importlib.util.spec_from_file_location("calc_distance", _SCRIPT)
cd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cd)


class HaversineTests(unittest.TestCase):
    def test_zero_distance_for_identical_coordinates(self):
        self.assertEqual(cd.haversine_miles(37.618999, -122.375, 37.618999, -122.375), 0.0)

    def test_symmetry(self):
        d1 = cd.haversine_miles(37.618999, -122.375, 51.4706, -0.461941)
        d2 = cd.haversine_miles(51.4706, -0.461941, 37.618999, -122.375)
        self.assertAlmostEqual(d1, d2, places=9)

    def test_equator_one_degree_longitude(self):
        expected = math.radians(1.0) * cd.EARTH_RADIUS_MILES
        self.assertAlmostEqual(cd.haversine_miles(0.0, 0.0, 0.0, 1.0), expected, places=9)

    def test_antipodal_points_equal_half_circumference(self):
        expected = math.pi * cd.EARTH_RADIUS_MILES
        self.assertAlmostEqual(cd.haversine_miles(0.0, 0.0, 0.0, 180.0), expected, places=6)


class AirportDatabaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.airports = cd.load_airports()

    def test_load_airports_contains_expected_hubs_and_fields(self):
        self.assertGreaterEqual(len(self.airports), 6000)
        for code in ("SFO", "LAX", "LHR", "JFK", "NRT", "SYD"):
            with self.subTest(code=code):
                self.assertIn(code, self.airports)
                rec = self.airports[code]
                for key in ("name", "city", "country", "lat", "lon"):
                    self.assertIn(key, rec)
                self.assertIsInstance(rec["lat"], (int, float))
                self.assertIsInstance(rec["lon"], (int, float))

    def test_missing_airport_database_exits_fatal(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_script = str(Path(tmp) / "scripts" / "calc_distance.py")
            with unittest.mock.patch.object(cd, "__file__", fake_script):
                with self.assertRaises(SystemExit) as ctx:
                    cd.load_airports()
            self.assertIn("FATAL:", str(ctx.exception))
            self.assertIn("missing", str(ctx.exception))


class LookupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.airports = cd.load_airports()

    def test_lookup_exact_and_normalizes_case_and_whitespace(self):
        sfo = cd.lookup(self.airports, "SFO")
        self.assertEqual(sfo["code"], "SFO")
        self.assertEqual(sfo["city"], "San Francisco")

        lax = cd.lookup(self.airports, "  lax\t")
        self.assertEqual(lax["code"], "LAX")
        self.assertEqual(lax["city"], "Los Angeles")

    def test_lookup_unknown_code_raises_system_exit(self):
        for bad in ("ZZZ", "NOPE", ""):
            with self.subTest(code=bad):
                with self.assertRaises(SystemExit) as ctx:
                    cd.lookup(self.airports, bad)
                self.assertEqual(
                    str(ctx.exception),
                    f"FATAL: IATA code '{bad.upper().strip()}' not found in airport database.",
                )


class CalculateSegmentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.airports = cd.load_airports()

    def test_known_short_haul_sfo_to_lax(self):
        segments = cd.calculate_segments(["SFO", "LAX"], self.airports)
        self.assertEqual(len(segments), 1)
        self.assertEqual(
            segments[0],
            {
                "leg": 1,
                "from": "SFO",
                "from_city": "San Francisco",
                "to": "LAX",
                "to_city": "Los Angeles",
                "distance_miles": 338,
                "cumulative_miles": 338,
            },
        )

    def test_known_triangle_sfo_lhr_jfk_sfo(self):
        segments = cd.calculate_segments(["SFO", "LHR", "JFK", "SFO"], self.airports)
        self.assertEqual([s["leg"] for s in segments], [1, 2, 3])
        self.assertEqual([s["distance_miles"] for s in segments], [5354, 3442, 2580])
        self.assertEqual([s["cumulative_miles"] for s in segments], [5354, 8796, 11376])

    def test_known_round_the_world_itinerary(self):
        codes = ["JFK", "LHR", "FRA", "NRT", "HKG", "SYD", "LAX", "JFK"]
        segments = cd.calculate_segments(codes, self.airports)
        self.assertEqual(len(segments), 7)
        self.assertEqual(
            [s["distance_miles"] for s in segments],
            [3442, 407, 5820, 1841, 4594, 7494, 2469],
        )
        # Cumulative accumulates unrounded floats before rounding (leg 6: 16104 + 7494 -> 23599).
        self.assertEqual(
            [s["cumulative_miles"] for s in segments],
            [3442, 3849, 9669, 11510, 16104, 23599, 26068],
        )

    def test_same_origin_and_destination_is_zero(self):
        segments = cd.calculate_segments(["SFO", "SFO"], self.airports)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0]["distance_miles"], 0)
        self.assertEqual(segments[0]["cumulative_miles"], 0)

    def test_normalizes_lowercase_codes(self):
        segments = cd.calculate_segments(["sfo", " lax "], self.airports)
        self.assertEqual(segments[0]["from"], "SFO")
        self.assertEqual(segments[0]["to"], "LAX")

    def test_fewer_than_two_codes_raises_system_exit(self):
        for codes in ([], ["SFO"]):
            with self.subTest(codes=codes):
                with self.assertRaises(SystemExit) as ctx:
                    cd.calculate_segments(codes, self.airports)
                self.assertIn("Need at least 2 airport codes", str(ctx.exception))

    def test_unknown_code_in_middle_of_route_raises_system_exit(self):
        with self.assertRaises(SystemExit) as ctx:
            cd.calculate_segments(["SFO", "ZZZ", "LAX"], self.airports)
        self.assertIn("IATA code 'ZZZ' not found", str(ctx.exception))


class FormatTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.airports = cd.load_airports()

    def test_markdown_table_and_all_ok_bands(self):
        segments = cd.calculate_segments(["SFO", "LHR", "JFK", "SFO"], self.airports)
        total = segments[-1]["cumulative_miles"]
        out = cd.format_table(segments, total)
        self.assertIn("| Leg | From | To | Segment Miles | Cumulative |", out)
        self.assertIn("| 1 | SFO (San Francisco) | LHR (London) | 5,354 | 5,354 |", out)
        self.assertIn("| 3 | JFK (New York) | SFO (San Francisco) | 2,580 | 11,376 |", out)
        self.assertIn("**Total: 11,376 miles**", out)
        self.assertEqual(out.count("**OK**"), 5)
        self.assertEqual(out.count("**OVER**"), 0)
        self.assertIn("Star Alliance RTW Tier 1 (≤26,000): **OK** (14,624 miles to spare)", out)

    def test_exact_cap_is_ok_with_zero_to_spare(self):
        segments = cd.calculate_segments(["SFO", "LAX"], self.airports)
        out = cd.format_table(segments, 26000)
        self.assertIn("Star Alliance RTW Tier 1 (≤26,000): **OK** (0 miles to spare)", out)

    def test_partial_over_bands(self):
        segments = cd.calculate_segments(
            ["JFK", "LHR", "FRA", "NRT", "HKG", "SYD", "LAX", "JFK"], self.airports
        )
        out = cd.format_table(segments, segments[-1]["cumulative_miles"])
        self.assertIn("Star Alliance RTW Tier 1 (≤26,000): **OVER** (over by 68 miles)", out)
        self.assertIn("Star Alliance RTW Tier 2 (≤29,000): **OK** (2,932 miles to spare)", out)

    def test_all_bands_over(self):
        segments = cd.calculate_segments(["SFO", "LAX"], self.airports)
        out = cd.format_table(segments, 40000)
        self.assertEqual(out.count("**OVER**"), 5)
        self.assertEqual(out.count("**OK**"), 0)
        self.assertIn("over by 1,000 miles", out)


class CliTests(unittest.TestCase):
    def _run_main(self, argv, stdin_text=None):
        buf = io.StringIO()
        stdin_ctx = (
            unittest.mock.patch.object(sys, "stdin", io.StringIO(stdin_text))
            if stdin_text is not None
            else unittest.mock.patch.object(sys, "stdin", sys.stdin)
        )
        with unittest.mock.patch.object(sys, "argv", ["calc_distance.py", *argv]), stdin_ctx:
            with redirect_stdout(buf):
                cd.main()
        return buf.getvalue()

    def test_main_markdown_table(self):
        out = self._run_main(["SFO", "LAX"])
        self.assertIn("SFO (San Francisco)", out)
        self.assertIn("**Total: 338 miles**", out)

    def test_main_json_output(self):
        out = self._run_main(["--json", "SFO", "LHR", "JFK", "SFO"])
        payload = json.loads(out)
        self.assertEqual(payload["total_miles"], 11376)
        self.assertEqual(len(payload["segments"]), 3)
        self.assertEqual(payload["segments"][0]["from"], "SFO")
        self.assertEqual(payload["segments"][-1]["to"], "SFO")

    def test_main_reads_codes_from_stdin_with_dash(self):
        out = self._run_main(["-", "--json"], stdin_text="  sfo  lax \n")
        payload = json.loads(out)
        self.assertEqual(payload["total_miles"], 338)
        self.assertEqual(len(payload["segments"]), 1)

    def test_main_empty_stdin_exits_2(self):
        buf = io.StringIO()
        with unittest.mock.patch.object(sys, "argv", ["calc_distance.py", "-"]), \
             unittest.mock.patch.object(sys, "stdin", io.StringIO("   \n")):
            with redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cd.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("usage:", buf.getvalue())

    def test_main_no_args_prints_help_and_exits_2(self):
        buf = io.StringIO()
        with unittest.mock.patch.object(sys, "argv", ["calc_distance.py"]):
            with redirect_stdout(buf):
                with self.assertRaises(SystemExit) as ctx:
                    cd.main()
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("usage:", buf.getvalue())

    def test_subprocess_json_cli(self):
        proc = subprocess.run(
            [sys.executable, _SCRIPT, "--json", "SFO", "LAX"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["total_miles"], 338)

    def test_subprocess_stdin_cli(self):
        proc = subprocess.run(
            [sys.executable, _SCRIPT, "-"],
            input="SFO LAX\n", capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("**Total: 338 miles**", proc.stdout)

    def test_subprocess_unknown_iata_exits_nonzero(self):
        proc = subprocess.run(
            [sys.executable, _SCRIPT, "SFO", "ZZZ"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("FATAL: IATA code 'ZZZ' not found", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_subprocess_single_code_exits_nonzero(self):
        proc = subprocess.run(
            [sys.executable, _SCRIPT, "SFO"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("FATAL: Need at least 2 airport codes", proc.stderr)


if __name__ == "__main__":
    unittest.main()

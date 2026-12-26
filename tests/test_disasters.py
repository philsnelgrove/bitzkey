"""Disasters (see DROUGHT_YEARS): droughts, crevasses that fill into rivers, and tremors that close them. As the C++ tests."""
import unittest

import tools.Simulation as world
from tools.Simulation import Simulation
import tempfile
from pathlib import Path

from tools.WorldFile import load_world, save_world


class ShortYear:
    def __enter__(self):
        self.kept = (world.YEAR_LENGTH, world.DROUGHT_YEARS, world.CREVASSE_YEARS, world.TREMOR_YEARS)
        world.YEAR_LENGTH = 48
        world.DROUGHT_YEARS = world.CREVASSE_YEARS = world.TREMOR_YEARS = 0.0
        return self

    def __exit__(self, *_):
        world.YEAR_LENGTH, world.DROUGHT_YEARS, world.CREVASSE_YEARS, world.TREMOR_YEARS = self.kept


class DisasterTests(unittest.TestCase):
    def test_a_crevasse_swallows_blocks_and_fills_into_a_river_that_a_tremor_closes(self):
        with ShortYear():
            sim = Simulation(40, 40, 0, 7)
            crevasse = sim.open_crevasse(10, 0, 40)
            self.assertGreaterEqual(crevasse["squares"], 40)
            self.assertTrue(sim.crevasse_at(10, 0))
            self.assertFalse(sim.suits("terrestrial", (10, 0)))
            self.assertTrue(sim.suits("avian", (10, 0)))
            sim.turn += world.YEAR_LENGTH
            self.assertTrue(sim.river_at(10, 0))
            self.assertTrue(sim.suits("terrestrial", (10, 0)))
            self.assertEqual(sim.slowness(10, 0), world.RIVER_SLOW)
            squares = len(sim.rift)
            quake = sim.tremor(0.5)
            self.assertEqual(quake["closed"], squares)
            self.assertFalse(sim.rift)

    def test_shares_out_of_bounds_are_refused(self):
        sim = Simulation(20, 20, 0, 3)
        with self.assertRaises(ValueError):
            sim.start_drought(0.95)
        with self.assertRaises(ValueError):
            sim.tremor(0.05)
        self.assertEqual(sim.disasters, [])

    def test_disasters_are_saved_with_the_world(self):
        with ShortYear():
            sim = Simulation(40, 40, 0, 7)
            sim.open_crevasse(5, 3, 20)
            sim.start_drought(0.5)
            with tempfile.TemporaryDirectory() as folder:
                save_world(sim, Path(folder) / "w.bitzkey")
                loaded = load_world(Path(folder) / "w.bitzkey")
            self.assertEqual(loaded.rift, sim.rift)
            self.assertEqual(loaded.drought_ends, sim.drought_ends)
            self.assertEqual(loaded.doomed, sim.doomed)
            self.assertEqual([d["kind"] for d in loaded.disasters], ["crevasse", "drought"])


if __name__ == "__main__":
    unittest.main()

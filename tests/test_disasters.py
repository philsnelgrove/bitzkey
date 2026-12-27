"""Disasters (see DROUGHT_YEARS): droughts, crevasses that fill into rivers, and tremors that close them. As the C++ tests."""
import unittest

import tools.Simulation as world
from tools.Simulation import Simulation
import tempfile
from pathlib import Path

from tools.Genome import encode_dna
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

    def test_a_drought_lasts_a_month_and_spares_land_by_water(self):
        with ShortYear():
            sim = Simulation(40, 40, 0, 7)
            month = max(1, world.YEAR_LENGTH // 12)  # the world sets the year from its settings
            for x in range(20):
                sim._add_agent(encode_dna("plant"), x * 2, 20)
            start = sim.turn
            plants = [a for a in sim.living if a.species == "plant"]
            dry = [a for a in plants if not sim.near_water(a.x, a.y)]
            drought = sim.start_drought(0.9)
            self.assertEqual(sim.drought_ends, start + month)
            self.assertAlmostEqual(sim.drought_share(), 0.9)
            self.assertLessEqual(abs(len(sim.doomed) - len(dry) * 0.9), 0.5)
            dry_ids = {a.identifier for a in dry}
            self.assertTrue(all(identifier in dry_ids for identifier, _ in sim.doomed))
            self.assertTrue(all(start < when <= start + month for _, when in sim.doomed))
            sim.turn += month
            self.assertFalse(sim.in_drought)
            self.assertEqual(sim.drought_share(), 0.0)
            self.assertEqual(drought["kind"], "drought")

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

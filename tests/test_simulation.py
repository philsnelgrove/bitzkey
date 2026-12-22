import os; os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one maths thread before numpy loads: brain sums alike to the last bit, whatever else runs
import math
import random
import unittest
from unittest.mock import patch
import tools.Simulation as simulation_module

from tools.Brain import sound_output, ACTIONS, ALERT_CALL, FIRST_CALL, SENSES, SILENT, Brain
from tools.Exchange import Imported
from tools.Genome import NOCTURNAL, decode_body, encode_dna
from tools.Simulation import (Death, DAY_LENGTH, FULL_STAMINA, SPAWN_SPREAD, DEATH_PENALTY, PARENT_GRIEF, PARENT_JOY, BREED_COOLDOWN, PREGNANT_REMORSE, ATTACK_JOY, FEAST_JOY, FRESH_KILL_MEALS, KILL_MEAL, KILL_MEAL_FOR_SIZE, BIRTH_REACH, PLANT_GESTATION, Bitzkey, gestation, CORPSE_TURNS, GRASS_DIEBACK, HOT, MEDIUM, PLANT_MEAL, PLANT_MEAL_FOR_SIZE, SEED_OFFSETS,
                              SIGHT_OFFSETS, SPAWN_SPREAD, UPROOT_BITE, UPROOT_MEALS, Simulation, litter_size,
                              nearby_offsets)


from tools.Simulation import ARMOUR_JOY, BUILD_THRILL, COMMUNICATION_JOY, CRAFT_JOY, DON_JOY, GEAR_DESIRE, EIGHT_TURN_DAYS, FIRE_COMFORT, TOOL_JOY, WEAPON_FORCE

def setUpModule():  # grown bodies: a Bitzkey made at age 0 isn't feeble here, unless a test says so
    global _grown, _common, _grazers, _plenty
    _grown = patch.multiple("tools.Simulation", OFF_HOURS_SIGHT=1.0, FEEBLE_YOUTH=0.0, BLIND_BREEDING=0.0, SMALL_HIDING=0.0, DEFAULT_YEAR_LENGTH=360, SLEEP=0, GRAZER_SPAWN_GROUP=5,
                            GRAZER_INFANCY=1.0, GRAZER_GESTATION=1.0,  # grazers as other animals, unless a test says so
                            **EIGHT_TURN_DAYS)  # and small grazer groups, so a test's world stays small  # and 360-turn years, no sleeping, spans in eight-turn days
    _grown.start()
    _common = patch("tools.Simulation.RARE_BREEDING_COST", 1.0)  # the few Bitzkeys of a test breed at the usual cost
    _common.start()
    _grazers = patch("tools.Simulation.GRAZER_RARE_BREEDING_COST", 1.0)  # grazers too
    _grazers.start()
    _plenty = [patch("tools.Simulation.RARE_PREY", 0),  # a test's lone hunters may breed with no prey alive
               patch("tools.Simulation.FULL_LITTER_FOOD", 2.0),  # and full litters at twice the need, as these figures assume
               patch("tools.Simulation.PREDATOR_FULL_LITTER_FOOD", 2.0)]
    for each in _plenty:
        each.start()


def tearDownModule():
    _grown.stop()
    _common.stop()
    _grazers.stop()
    for each in _plenty:
        each.stop()


def deliver(simulation: Simulation, first: Bitzkey, second: Bitzkey, litter: int | None = 1) -> None:
    """Mate two animals and, rather than wait out the gestation, give birth at once: to a litter of
    `litter` young, or of the size breeding sets with None."""
    if litter is None:
        simulation._breed(first, second)
    else:
        with patch("tools.Simulation.litter_size", return_value=litter):
            simulation._breed(first, second)
    simulation._give_birth(first)


def lay_plenty_of_grass(simulation: Simulation) -> None:
    """Grass on every cell, so animals judge food plentiful enough to breed."""
    simulation.grass.update({(x, y): 3 for x in range(simulation.width) for y in range(simulation.height)})


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.simulation = Simulation(width=10, height=10, population=0, seed=3)
        self.simulation.grass.clear()

    def test_grass_density_sets_starting_grass_and_regrowth(self):
        sparse = Simulation(width=20, height=20, population=0, seed=1, grass_density=5)
        lush = Simulation(width=20, height=20, population=0, seed=1, grass_density=50)

        self.assertEqual(sum(sparse.grass.values()), 20)
        self.assertEqual(sum(lush.grass.values()), 200)
        self.assertAlmostEqual(lush.grass_regrowth, 10 * sparse.grass_regrowth)
        with patch("tools.Simulation.GRASS_DIEBACK", 10 ** 9):  # no grass dies back
            for _ in range(100):
                lush._take_turn()
        self.assertAlmostEqual(sum(lush.grass.values()), 200 + 100 * lush.grass_regrowth, delta=8)

    @patch("tools.Simulation.BIOME_GROUPS", 0)  # the population alone, without the biomes' groups
    def test_random_population_spawns_in_clustered_groups_grazers_by_grazer_group_the_rest_three_to_five(self):
        from tools.Simulation import GRAZER_SPAWN_GROUP
        for population in (3, 7, 90, 101):
            simulation = Simulation(width=50, height=50, population=population, seed=population)
            groups = {}
            for agent in simulation.agents:
                groups.setdefault(agent.dna, []).append(agent)

            self.assertLessEqual(len(simulation.agents), population)  # each where there is room: a large group may run out
            self.assertGreaterEqual(len(simulation.agents), population - 5)
            for members in groups.values():
                if members[0].species == "grazer":
                    self.assertLessEqual(len(members), GRAZER_SPAWN_GROUP + 2)  # or the rest, rather than leave a group too small
                    continue
                if members[0].species == "plant":
                    continue  # plants may share a genome between groups
                self.assertIn(len(members), (3, 4, 5))
                # Within SPAWN_SPREAD of the centre, or BIRTH_REACH further where a square is full.
                spread = 2 * (SPAWN_SPREAD + BIRTH_REACH)
                self.assertLessEqual(max(agent.x for agent in members) - min(agent.x for agent in members), spread)
                self.assertLessEqual(max(agent.y for agent in members) - min(agent.y for agent in members), spread)

    @patch("tools.Simulation.BIOME_GROUPS", 0)  # the population alone, without the biomes' groups
    def test_a_population_too_small_for_a_group_spawns_together(self):
        simulation = Simulation(width=20, height=20, population=2, seed=1)

        self.assertEqual(len({agent.dna for agent in simulation.agents}), 1)
        self.assertEqual(len(simulation.agents), 2)

    @patch("tools.Simulation.BIOME_GROUPS", 0)  # the population alone, without the biomes' groups
    def test_each_imported_genome_spawns_as_a_clustered_group(self):
        genomes = [encode_dna("predator", size=4), encode_dna("grazer", fear=4)]

        simulation = Simulation(width=20, height=20, population=10, seed=1,
                                imported=[Imported(dna) for dna in genomes])

        imported = simulation.agents[10:]
        for dna in genomes:
            members = [agent for agent in imported if agent.dna == dna]
            self.assertIn(len(members), (3, 4, 5))
            self.assertLessEqual(max(agent.x for agent in members) - min(agent.x for agent in members), 4)
            self.assertTrue(all(agent.brain is not None for agent in members))
        self.assertEqual(len(imported), sum(agent.dna in genomes for agent in imported))

    def test_imported_brains_are_copied_to_every_member_of_the_group(self):
        trained = Brain.random(random.Random(5))

        simulation = Simulation(width=20, height=20, population=0, seed=1,
                                imported=[Imported(encode_dna("predator"), trained)])

        brains = [agent.brain for agent in simulation.agents]
        self.assertTrue(all(brain == trained for brain in brains))
        self.assertEqual(len({id(brain) for brain in brains + [trained]}), len(brains) + 1)

    def test_imported_temperament_is_given_to_every_member_of_the_group(self):
        saved = {"fear": 6.5, "curiosity": 1.25}

        simulation = Simulation(width=20, height=20, population=0, seed=1,
                                imported=[Imported(encode_dna("grazer", fear=2, patience=7), mind=saved)])

        for agent in simulation.agents:
            self.assertEqual((agent.mind["fear"], agent.mind["curiosity"]), (6.5, 1.25))
            self.assertEqual(agent.mind["patience"], 7.0)
            self.assertEqual(agent.inborn["fear"], 2)
        self.assertEqual(len({id(agent.mind) for agent in simulation.agents}), len(simulation.agents))

    def test_animals_get_brains_and_plants_do_not(self):
        plant = self.simulation._add_agent(encode_dna("plant"), 1, 1)
        grazer = self.simulation._add_agent(encode_dna("grazer"), 2, 2)

        self.assertIsNone(plant.brain)
        self.assertIsNotNone(grazer.brain)

    def test_thinking_never_changes_genome(self):
        dna = encode_dna("grazer", intellect=7, libido=7)
        agents = [self.simulation._add_agent(dna, 5, 5), self.simulation._add_agent(dna, 5, 6)]

        for _ in range(10):
            self.simulation._take_turn()

        self.assertTrue(all(agent.dna == dna for agent in agents))

    def test_body_sets_health_pool_and_energy_burn(self):
        small = self.simulation._add_agent(encode_dna("grazer"), 1, 1)
        large = self.simulation._add_agent(encode_dna("grazer", size=7, strength=7, speed=7), 2, 2)

        self.assertEqual((small.max_health, small.health), (60, 60))
        self.assertEqual((large.max_health, large.health), (150, 150))
        self.assertGreater(large.burn * large.stomach, small.burn * small.stomach)  # eats more a turn
        self.assertEqual((small.steps, large.steps), (2, 6))  # grazers: 1 and 4, half as far again
        predator = self.simulation._add_agent(encode_dna("predator", speed=7), 3, 3)
        self.assertEqual(predator.steps, 4)

    def test_mind_starts_inborn_and_copies_independently(self):
        agent = self.simulation._add_agent(encode_dna("grazer", fear=3), 1, 1)
        duplicate = agent.copy()

        agent.mind["fear"] = 6.0

        self.assertEqual(duplicate.mind["fear"], 3.0)

    def test_experience_reshapes_temperament_more_in_clever_minds(self):
        dull = self.simulation._add_agent(encode_dna("grazer", fear=2), 1, 1)
        bright = self.simulation._add_agent(encode_dna("grazer", fear=2, intellect=7), 2, 2)

        for agent in (dull, bright):
            self.simulation._experience(agent, "wounded")

        self.assertGreater(dull.mind["fear"], 2)
        self.assertGreater(bright.mind["fear"], dull.mind["fear"])
        self.assertEqual(bright.inborn["fear"], 2)

    def test_temperament_drifts_back_toward_inborn(self):
        agent = self.simulation._add_agent(encode_dna("grazer", fear=2), 1, 1)
        agent.mind["fear"] = 7.0

        for _ in range(100):
            self.simulation._settle(agent)

        self.assertLess(agent.mind["fear"], 7.0)
        self.assertGreater(agent.mind["fear"], 2.0)

    @patch("tools.Simulation.FOCUS_RECOVERY", 0.25)
    @patch("tools.Simulation.FOCUS_BOREDOM", 1.0)
    def test_the_kind_of_focus_turned_to_tires_by_one_the_rest_rest_and_one_long_tired_is_not_turned_to(self):
        grazer = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        self.simulation._index_cells()
        with patch.object(Simulation, "_act"), patch.object(Simulation, "_learn_batch"):
            for _ in range(5):
                before = [1000.0, 4.0, 8.0, 0.0]  # danger so tiring it is never chosen
                grazer.focus_tired = list(before)
                self.simulation._think(grazer)
                self.assertNotEqual(grazer.focus, 0)
                self.assertEqual(grazer.focus_tired, [tired + 1 if kind == grazer.focus else tired * 0.75 for kind, tired in enumerate(before)])

    @patch("tools.Simulation.CAPTURE_RATE", 0.01)  # slow: the pull set stays the strongest
    @patch("tools.Simulation.CAPTURE_THRESHOLD", 0.1)
    @patch("tools.Simulation.CAPTURE_NOISE", 0.0)
    def test_an_unsensed_pull_takes_its_focus_unless_it_holds_it_at_a_cost(self):
        from tools.Brain import HOLD_ON, HOLD_LET
        grazer = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        for at in range(4):
            self.simulation._add_agent(encode_dna("grazer"), 6 + at, 5)  # company all about
        self.simulation._index_cells()
        taken = held = 0
        with patch.object(Simulation, "_act"), patch.object(Simulation, "_learn_batch"):
            for _ in range(20):
                hunger = grazer.hunger
                grazer.focus_pull = [0.0, 0.0, 5.0, 0.0]  # company pulls hard
                grazer.focus, grazer.focus_turn = 0, self.simulation.turn - 1
                self.simulation._think(grazer)
                self.assertIn(grazer.hold_choice, (HOLD_ON, HOLD_LET))
                if grazer.hold_choice == HOLD_LET and grazer.focus != 2:
                    self.fail("a pull past the threshold, not held, takes its focus")
                if grazer.hold_choice == HOLD_LET:
                    taken += 1
                    self.assertEqual(grazer.captured_turn, self.simulation.turn)
                else:
                    held += 1
                    self.assertGreater(grazer.hunger, hunger)  # holding costs food
                self.simulation.turn += 1
        self.assertGreater(taken + held, 0)

    def test_a_schema_lesion_takes_its_schema_from_its_senses_or_scrambles_it_kind_to_kind(self):
        from tools.Brain import AGENCY_SENSE
        agent = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        self.simulation._index_cells()
        agent.schema, agent.schema_turn = [0.1, 0.7, 0.2, 0.4], self.simulation.turn - 1
        sensed = lambda: list(self.simulation._sense(agent)[0][AGENCY_SENSE + 3:AGENCY_SENSE + 7])
        self.assertEqual(sensed(), [0.1, 0.7, 0.2, 0.4])
        with patch("tools.Simulation.SCHEMA_LESION", 1.0):
            self.assertEqual(sensed(), [0.0, 0.0, 0.0, 0.0])
        with patch("tools.Simulation.SCHEMA_LESION", 2.0):
            self.assertEqual(sensed(), [0.7, 0.2, 0.4, 0.1])  # as the C++ version's

    def test_it_senses_its_own_focus_and_how_long_it_has_held_it_across_sleep(self):
        from tools.Brain import OWN_FOCUS_SENSE, FOCUS_KINDS
        agent = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        self.simulation._index_cells()
        self.assertEqual(self.simulation._sense(agent)[0][OWN_FOCUS_SENSE + 1], 0.0)  # no focus yet: none sensed
        agent.focus, agent.focus_held, agent.focus_turn = 1, 20, 0  # chosen at the first turn, any time before: held across sleep
        senses = self.simulation._sense(agent)[0]
        self.assertEqual(senses[OWN_FOCUS_SENSE + 1], 1.0)  # its focus itself, bare
        self.assertEqual(senses[OWN_FOCUS_SENSE], 0.0)
        self.assertEqual(senses[OWN_FOCUS_SENSE + FOCUS_KINDS], 0.5)  # 20 / (20 + 20), as the C++ version's
        with patch("tools.Simulation.FOCUS_DIM", 0.0):  # no focus: none sensed
            self.assertEqual(self.simulation._sense(agent)[0][OWN_FOCUS_SENSE + 1], 0.0)

    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    def test_breeding_needs_a_ready_mate_and_room(self):
        lay_plenty_of_grass(self.simulation)
        dna = encode_dna("grazer")
        agent = self.simulation._add_agent(dna, 5, 5)
        mate = self.simulation._add_agent(dna, 5, 6)
        breed = ACTIONS.index("breed")
        self.simulation._index_cells()

        self.assertIn(breed, self.simulation._sense(agent)[1])
        mate.cooldown = 3
        self.assertNotIn(breed, self.simulation._sense(agent)[1])
        mate.cooldown = 0
        for x in (4, 5, 6):  # the largest plant in every square around, its own and the mate's among them
            for y in (4, 5, 6):
                self.simulation._add_agent(encode_dna("plant", size=7), x, y)
        self.assertIn(breed, self.simulation._sense(agent)[1])  # room still: each takes 8 of a square's 10
        with patch("tools.Simulation.BIRTH_REACH", 1), patch("tools.Simulation.CELL_SPACE", 8):
            self.assertNotIn(breed, self.simulation._sense(agent)[1])  # every square near full
        agent.womb = [(dna, {}, None, 0.0, 1, -1)]
        self.assertNotIn(breed, self.simulation._sense(agent)[1])  # already carrying young

    def test_animals_shun_mates_whose_ring_or_dot_differ_too_far_from_their_own(self):
        dna = encode_dna("grazer", size=2, fear=3)
        animal = self.simulation._add_agent(dna, 1, 1)
        close = self.simulation._add_agent(dna ^ (0x08 << 56) ^ 0x10, 2, 2)  # ring 0.8%, dot 1.6% apart
        ringed = self.simulation._add_agent(dna ^ (0x40 << 56), 3, 3)        # ring 6.3% apart
        dotted = self.simulation._add_agent(dna ^ 0xFF, 4, 4)                # dot 25% apart
        other_species = self.simulation._add_agent(encode_dna("omnivore", size=2, fear=3), 5, 5)

        self.assertTrue(self.simulation._compatible(animal, close))
        self.assertFalse(self.simulation._compatible(animal, ringed))
        self.assertFalse(self.simulation._compatible(animal, dotted))
        self.assertFalse(self.simulation._compatible(animal, other_species))

    def test_tolerance_widens_the_mates_an_animal_accepts_and_both_must_accept(self):
        dna = encode_dna("grazer", size=2)
        animal = self.simulation._add_agent(dna, 1, 1)
        strange = self.simulation._add_agent(dna ^ (0xFF << 56) ^ 0xFF, 2, 2)  # ring and dot 25% apart
        self.assertFalse(self.simulation._willing(animal, strange))
        animal.mind["tolerance"] = 7.0  # accepts any ring or dot
        self.assertTrue(self.simulation._willing(animal, strange))
        self.assertFalse(self.simulation._compatible(animal, strange))  # but the stranger shuns it
        strange.mind["tolerance"] = 2.0  # ring limit 32%, dot limit 43%
        self.assertTrue(self.simulation._compatible(animal, strange))
        animal.mind["tolerance"] = 0.0
        self.assertFalse(self.simulation._compatible(animal, strange))

    def test_predators_cannot_eat_grass(self):
        predator = self.simulation._add_agent(encode_dna("predator", sight=7), 5, 5)
        grazer = self.simulation._add_agent(encode_dna("grazer", sight=7), 2, 2)
        self.simulation.grass.update({(5, 5): 1, (2, 2): 1, (3, 3): 1, (7, 7): 1})
        self.simulation._index_cells()
        grass_actions = {ACTIONS.index("eat"), ACTIONS.index("forage")}

        self.assertFalse(grass_actions & set(self.simulation._sense(predator)[1]))
        self.assertEqual(grass_actions & set(self.simulation._sense(grazer)[1]), grass_actions)

    @patch("tools.Simulation.PREY_PER_PREDATOR", 0.0)  # the prey at home aside
    def test_breeding_is_the_greatest_pleasure_and_courting_into_reach_the_next_and_failing_costs_nothing(self):
        from tools.Simulation import BREED_JOY, COURT_JOY, FEAST_JOY, LIBIDO_IN_JOY, mating_joy
        cold = self.simulation._add_agent(encode_dna("predator", sight=7, libido=0), 2, 2)
        self.assertAlmostEqual(mating_joy(cold, BREED_JOY), 3.0)  # three quarters of it even with no libido
        self.assertAlmostEqual(mating_joy(cold, COURT_JOY), 1.875)
        self.assertGreater(mating_joy(cold, COURT_JOY), FEAST_JOY)  # the strongest pleasure besides
        self.assertEqual((BREED_JOY, COURT_JOY, LIBIDO_IN_JOY), (4.0, 2.5, 0.25))

        mate = self.simulation._add_agent(cold.dna, 2, 8)  # six cells off: a predator closes two a step
        self.simulation._index_cells()
        situation = self.simulation._sense(cold)[2]
        self.simulation._act(cold, "court", situation)
        self.assertEqual(cold.reward, 0.0)  # not yet in reach: nothing, and nothing lost
        situation = self.simulation._sense(cold)[2]
        cold.reward = 0.0
        while abs(cold.y - mate.y) > 2:  # on until in reach
            self.simulation._act(cold, "court", situation)
        self.assertAlmostEqual(cold.reward, 1.875)

        cold.reward = mate.reward = 0.0
        mate.cooldown = 3  # it bred with another first
        self.simulation._act(cold, "breed", {"mate": mate})
        self.assertEqual((cold.last_action, cold.reward), ("was spurned", 0.0))
        mate.cooldown = 0
        with patch("tools.Simulation.litter_size", return_value=1):
            self.simulation._breed(cold, mate)
        self.assertAlmostEqual(cold.reward, 3.0)
        self.assertAlmostEqual(mate.reward, 3.0)  # both parents

    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0)  # the plants at home aside
    def test_ready_animals_court_a_willing_mate_they_can_see(self):
        dna = encode_dna("grazer", sight=7)
        suitor = self.simulation._add_agent(dna, 2, 2)
        mate = self.simulation._add_agent(dna, 2, 7)
        court = ACTIONS.index("court")
        self.simulation._index_cells()
        senses, options, situation = self.simulation._sense(suitor)

        self.assertIn(court, options)
        self.assertNotIn(ACTIONS.index("breed"), options)
        self.simulation._act(suitor, "court", situation)
        self.assertEqual((suitor.x, suitor.y), (2, 4))  # a grazer's two cells a step
        mate.cooldown = 4
        self.assertNotIn(court, self.simulation._sense(suitor)[1])
        mate.cooldown, suitor.cooldown = 0, 4
        self.assertNotIn(court, self.simulation._sense(suitor)[1])

    def test_hunters_chase_prey_they_can_see(self):
        predator = self.simulation._add_agent(encode_dna("predator", sight=7, speed=3), 2, 2)
        grazer = self.simulation._add_agent(encode_dna("grazer"), 2, 7)
        self.simulation._index_cells()
        senses, options, situation = self.simulation._sense(predator)

        self.assertIn(ACTIONS.index("hunt"), options)
        self.assertNotIn(ACTIONS.index("attack"), options)
        self.simulation._act(predator, "hunt", situation)
        self.assertEqual((predator.x, predator.y), (2, 5))  # its two steps, and one more for the chase
        self.assertNotIn(ACTIONS.index("hunt"), self.simulation._sense(grazer)[1])

    def test_hunter_that_reaches_its_prey_pounces(self):
        predator = self.simulation._add_agent(encode_dna("predator", sight=7, speed=5), 2, 2)
        grazer = self.simulation._add_agent(encode_dna("grazer"), 2, 6)
        self.simulation._index_cells()
        situation = self.simulation._sense(predator)[2]

        self.simulation._act(predator, "hunt", situation)

        self.assertEqual(predator.last_action, "pounced")
        self.assertLess(grazer.health, grazer.max_health)

    def test_prey_flees_a_hunter_close_by(self):
        predator = self.simulation._add_agent(encode_dna("predator"), 5, 3)
        grazer = self.simulation._add_agent(encode_dna("grazer", sight=7), 5, 6)
        self.simulation._index_cells()
        senses, options, situation = self.simulation._sense(grazer)

        self.assertIn(ACTIONS.index("flee"), options)
        self.simulation._act(grazer, "flee", situation)
        self.assertGreater(abs(grazer.y - predator.y), 4)
        self.assertNotIn(ACTIONS.index("flee"), self.simulation._sense(predator)[1])

    @patch("tools.Simulation.BREED_RESERVE", 10)  # a reserve, as it may be set to
    @patch("tools.Simulation.FOOD_NEEDED", 3.0)
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    @patch("tools.Simulation.GRAZER_BREEDING_COST", 1.0)  # a grazer's full cost, as these figures assume
    def test_only_animals_that_can_afford_it_breed(self):
        lay_plenty_of_grass(self.simulation)
        dna = encode_dna("grazer", fertility=7)  # breeding costs it 10 hunger
        agent = self.simulation._add_agent(dna, 5, 5)
        mate = self.simulation._add_agent(dna, 5, 6)
        breed = ACTIONS.index("breed")
        self.simulation._index_cells()

        agent.hunger = 80  # 80 + 10 leaves exactly the 10 to spare
        self.assertIn(breed, self.simulation._sense(agent)[1])
        agent.hunger = 81
        self.assertNotIn(breed, self.simulation._sense(agent)[1])
        agent.hunger, mate.hunger = 0, 85
        self.assertNotIn(breed, self.simulation._sense(agent)[1])

    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0)  # the plants at home aside
    @patch("tools.Simulation.GRAZER_BREEDING_COST", 1.0)  # a grazer's full cost, as these figures assume
    def test_nobody_courts_a_partner_who_cannot_afford_to_breed(self):
        dna = encode_dna("grazer", sight=7, fertility=7)
        suitor = self.simulation._add_agent(dna, 2, 2)
        mate = self.simulation._add_agent(dna, 2, 7)
        mate.hunger = 95
        self.simulation._index_cells()

        self.assertNotIn(ACTIONS.index("court"), self.simulation._sense(suitor)[1])
        mate.hunger = 0
        self.assertIn(ACTIONS.index("court"), self.simulation._sense(suitor)[1])

    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    def test_population_cap_withdraws_breeding(self):
        lay_plenty_of_grass(self.simulation)
        dna = encode_dna("grazer")
        agent = self.simulation._add_agent(dna, 5, 5)
        self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        self.simulation._population = 2

        self.assertIn(ACTIONS.index("breed"), self.simulation._sense(agent)[1])  # no cap by default
        self.simulation.population_cap = 2
        self.assertNotIn(ACTIONS.index("breed"), self.simulation._sense(agent)[1])

    @patch("tools.Simulation.BREED_COOLDOWN", 1.0)  # the usual rest after breeding, as it may be set to
    @patch("tools.Simulation.GRAZER_BREEDING_COST", 1.0)  # a grazer's full cost, as these figures assume
    def test_fertile_parents_breed_cheaply_and_their_child_gets_the_energy(self):
        self.simulation.body_mutation = 0  # the young's stomach as its parents', not by chance
        dna = encode_dna("grazer", fertility=7, libido=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()

        deliver(self.simulation, first, second)

        child = self.simulation.agents[-1]
        self.assertEqual((child.x, child.y), (5, 5))  # in its mother's square, with room for it
        self.assertEqual(child.hunger, 100 - 2 * 10)
        self.assertEqual(child.generation, 1)
        self.assertNotIn(child.brain, (first.brain, second.brain))
        self.assertEqual((first.hunger, first.cooldown, first.children, second.children), (10, 15, 1, 1))
        self.assertGreater(first.reward, 0)

    def test_breeding_past_full_hunger_leaves_the_parent_starving_not_dead(self):
        dna = encode_dna("grazer")
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        first.hunger = 90
        self.simulation._index_cells()
        self.simulation._population = 2

        self.simulation._breed(first, second)

        self.assertTrue(first.alive)  # full hunger wears its health away rather than killing it
        self.assertGreater(first.hunger, 100)
        self.assertTrue(first.womb)
        self.assertEqual(self.simulation.deaths, 0)
        with patch.object(Simulation, "_think_all"), patch.object(Simulation, "_dies_of_age", return_value=False):
            self.simulation._take_turn()
        self.assertEqual(first.hunger, 100)  # its hunger stops at full
        self.assertLess(first.health, first.max_health)
        self.assertTrue(second.alive)

    def test_child_brain_is_built_from_its_parents_brains(self):
        dna = encode_dna("grazer", fertility=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()

        deliver(self.simulation, first, second)

        child = self.simulation.agents[-1]
        for index, weights in enumerate(child.brain.layers[0][0]):
            nearest = min(max(abs(a - b) for a, b in zip(weights, parent.brain.layers[0][0][index]))
                          for parent in (first, second))
            self.assertLess(nearest, 0.3)  # one parent's neuron, plus small mutations

    def test_intellect_deepens_a_brain_to_four_layers_then_widens_it_and_plants_have_none(self):
        for intellect, shape in ((0, (1, 38)), (1, (1, 38)), (3, (3, 38)), (4, (4, 38)), (5, (4, 43)), (7, (4, 53))):
            animal = self.simulation._add_agent(encode_dna("grazer", intellect=intellect), 1, 1)
            self.assertEqual((animal.brain.depth, animal.brain.width), shape)
        self.assertIsNone(self.simulation._add_agent(encode_dna("plant", intellect=7), 2, 2).brain)
        imported = self.simulation._add_agent(encode_dna("omnivore", intellect=6), 3, 3, brain=Brain.random(random.Random(1)))
        self.assertEqual((imported.brain.depth, imported.brain.width), (4, 48))  # a saved brain is resized to fit

    def test_a_child_brain_is_shaped_by_its_own_inborn_intellect(self):
        first = self.simulation._add_agent(encode_dna("grazer", fertility=7, intellect=1), 5, 5)
        second = self.simulation._add_agent(encode_dna("grazer", fertility=7, intellect=6), 5, 6)
        self.simulation._index_cells()
        for _ in range(5):
            first.cooldown = second.cooldown = 0
            first.hunger = second.hunger = 0
            deliver(self.simulation, first, second)
            child = self.simulation.agents[-1]
            intellect = simulation_module.thinking_intellect(child.inborn["intellect"], child.species)  # a predator by mutation thinks the more
            self.assertEqual((child.brain.depth, child.brain.width), (max(1, min(4, intellect)), 38 + 5 * max(0, intellect - 4)))

    def test_the_brain_senses_its_own_genes_but_not_which_actions_are_open(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", size=7, intellect=3), 5, 5)
        self.simulation.grass[(5, 5)] = 1
        self.simulation._index_cells()
        senses, options, _ = self.simulation._sense(grazer)
        self.assertIn(ACTIONS.index("eat"), options)
        self.assertFalse([name for name in SENSES if name.startswith("open_")])
        self.assertEqual((senses[SENSES.index("size")], senses[SENSES.index("inborn_intellect")]), (1.0, 3 / 7))

    def test_groups_spawn_where_their_home_temperature_is_usual(self):
        from tools.Genome import decode_climate
        from tools.Simulation import zone_temperature
        for seed in range(1, 4):
            simulation = Simulation(width=100, height=100, population=90, seed=seed)
            reach = SPAWN_SPREAD + simulation_module.BIRTH_REACH
            for agent in simulation.agents:  # each within the spread of a centre at home, or BIRTH_REACH further where full
                home = decode_climate(agent.dna)[0]
                nearby = [zone_temperature(y, 100) for y in range(agent.y - reach, agent.y + reach + 1)]
                self.assertIn(min(home, 2), nearby, f"#{agent.identifier} at row {agent.y}")  # very cold homes take the arctic
        simulation = Simulation(width=100, height=100, population=0, seed=1)
        self.assertEqual(simulation._home_rows(HOT), list(range(40, 60)))
        self.assertEqual(simulation._home_rows(3), list(range(2, 20)) + list(range(80, 98)))  # very cold: the arctic
        with patch("tools.Simulation.SPAWN_AT_HOME", 0):
            anywhere = Simulation(width=100, height=100, population=90, seed=1)
        self.assertGreater(len({agent.y // 20 for agent in anywhere.agents}), 1)

    def test_every_zone_starts_with_plants_and_an_animal_group_is_always_kept(self):
        for seed in range(1, 6):
            simulation = Simulation(width=100, height=100, population=90, seed=seed)
            plants = [agent for agent in simulation.agents if agent.species == "plant"]
            for rows in simulation._zones():  # arctic, temperate, equator, temperate, arctic
                self.assertTrue(any(rows[0] - SPAWN_SPREAD <= plant.y <= rows[-1] + SPAWN_SPREAD for plant in plants))
            self.assertTrue(any(agent.species != "plant" for agent in simulation.agents))
        few = Simulation(width=100, height=100, population=8, seed=2)  # two groups: not enough for every zone
        self.assertEqual(len({agent.species == "plant" for agent in few.agents}), 2)  # a plant group and an animal group

    def test_a_starving_grazer_with_food_scarce_may_uproot_a_plant_beside_it(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        simulation.grass.clear()
        simulation.grass_regrowth = 0  # no grass to come
        grazer = simulation._add_agent(encode_dna("grazer", size=7), 10, 10)  # a big stomach
        plant = simulation._add_agent(encode_dna("plant", size=0), 11, 10)  # 60 health
        simulation._index_cells()
        grazer.hunger = 50
        self.assertNotIn(ACTIONS.index("uproot"), simulation._sense(grazer)[1])  # not starving
        grazer.hunger = 85
        plant.fruit = 0  # picked bare: it can't be browsed, but it can be uprooted
        options, situation = simulation._sense(grazer)[1:]
        self.assertIn(ACTIONS.index("uproot"), options)
        self.assertNotIn(ACTIONS.index("browse"), options)
        meal = UPROOT_MEALS * FRESH_KILL_MEALS * KILL_MEAL / grazer.stomach  # half a feast on a body of its size
        simulation._act(grazer, "uproot", situation)
        self.assertAlmostEqual(grazer.hunger, max(0.0, 85 - meal))  # it may fill it
        self.assertEqual((plant.health, grazer.last_action), (60 - UPROOT_BITE, "uprooted"))
        grazer.hunger = 85
        simulation._act(grazer, "uproot", simulation._sense(grazer)[2])
        self.assertFalse(plant.alive)
        self.assertEqual(plant.last_action, "uprooted")  # it destroyed the plant
        for x in (12, 13, 14):  # with food enough about, it waits for the plants to recover
            simulation._add_agent(encode_dna("plant"), x, 10)
        simulation._add_agent(encode_dna("plant"), 10, 11)
        simulation._index_cells()
        self.assertNotIn(ACTIONS.index("uproot"), simulation._sense(grazer)[1])
        omnivore = simulation._add_agent(encode_dna("omnivore"), 10, 9)
        omnivore.hunger = 85
        simulation._index_cells()
        self.assertNotIn(ACTIONS.index("uproot"), simulation._sense(omnivore)[1])  # grazers only

    def test_a_brain_learns_from_changes_in_its_comfort_not_how_comfortable_it_is(self):
        grazer = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        self.simulation._index_cells()
        with patch.object(Simulation, "_comfort", return_value=0.4), \
                patch.object(Simulation, "_act"), patch.object(Simulation, "_learn_batch") as learn, \
                patch("tools.Simulation.RESTING_UNEASE", 0.0), patch("tools.Simulation.SURPRISE_JOY", 0.0), \
                patch("tools.Simulation.FORESIGHT_LEARNING", 0.0), \
                patch("tools.Simulation.HABITUATION", 0.0):  # comfort alone, whatever it chose; the same senses each time
            self.simulation._think(grazer)  # its first decision: nothing to learn from yet
            self.assertEqual(learn.call_args.args[1], [None])
            self.assertEqual(grazer.last_comfort, 0.4)
            grazer.last_wellbeing = self.simulation._wellbeing(grazer)
            held, boredom = list(grazer.held), grazer.boredom  # what it held and felt as it sensed, before its choice changed them
            unsure, surprised = grazer.unsure, grazer.surprised_u  # and its self-model's senses, which its choice moves too
            focus = grazer.focus, grazer.focus_turn, grazer.focus_held  # and its own focus, sensed since 3.296
            self.simulation._think(grazer)  # just as comfortable: no success or failure in that
        (agent, target, outcome, _), = learn.call_args.args[1]  # the batch's one lesson: (agent, target, outcome, call target)
        self.assertIs(agent, grazer)
        grazer.held, grazer.boredom = held, boredom
        grazer.unsure, grazer.surprised_u = unsure, surprised
        grazer.focus, grazer.focus_turn, grazer.focus_held = focus
        values = grazer.brain.values(self.simulation._sense(grazer)[0])
        best = max(values[option] for option in self.simulation._sense(grazer)[1])
        self.assertAlmostEqual(target, Simulation._discount(grazer) * best)

    def test_child_inherits_what_experience_taught_its_parents(self):
        dna = encode_dna("grazer", fertility=7, fear=2, curiosity=5, libido=6)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        first.mind.update(fear=4.0, curiosity=3.0, libido=7.0)
        second.mind.update(fear=3.0, curiosity=5.0, libido=7.0)
        self.simulation._index_cells()

        self.simulation.mind_mutation = 0
        deliver(self.simulation, first, second)

        child = self.simulation.agents[-1]
        # its mind starts at the average of its parents' current minds, not their genes
        self.assertEqual(child.mind["fear"], 3.5)
        self.assertEqual(child.mind["curiosity"], 4.0)
        self.assertEqual(child.mind["libido"], 7.0)
        self.assertEqual(child.mind["patience"], 0.0)
        # and its dot shows it, the half rounding either way
        self.assertIn(child.inborn["fear"], (3, 4))
        self.assertEqual((child.inborn["curiosity"], child.inborn["libido"]), (4, 7))

    @patch("tools.Simulation.GRAZER_BREEDING_COST", 1.0)  # a grazer's full cost, as these figures assume
    def test_a_parent_gives_its_young_no_more_energy_than_it_has_left(self):
        self.simulation.body_mutation = 0  # the young's stomach as its parents', not by chance
        dna = encode_dna("grazer", fertility=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        second.hunger = 96  # has 4 left to give, though breeding costs 10
        self.simulation._index_cells()
        self.simulation._population = 2

        deliver(self.simulation, first, second)

        self.assertEqual(self.simulation.agents[-1].hunger, 100 - (10 + 4))
        self.assertTrue(second.alive)  # starving, not dead

    def test_intellect_decides_whether_brain_learns(self):
        self.simulation.grass_regrowth = 0  # no grass to cheer the slow one into thinking
        slow = self.simulation._add_agent(encode_dna("grazer", intellect=0), 1, 1)
        quick = self.simulation._add_agent(encode_dna("grazer", intellect=7), 8, 8)
        slow_brain, quick_brain = slow.brain.copy(), quick.brain.copy()

        for _ in range(5):
            self.simulation._take_turn()

        self.assertEqual(slow.brain, slow_brain)
        self.assertNotEqual(quick.brain, quick_brain)

    def test_armour_blunts_and_weapons_sharpen_blows(self):
        brute = self.simulation._add_agent(encode_dna("predator", strength=5, weapons=7), 1, 1)
        plain = self.simulation._add_agent(encode_dna("predator", strength=5), 2, 2)
        soft = self.simulation._add_agent(encode_dna("grazer"), 3, 3)
        armoured = self.simulation._add_agent(encode_dna("grazer", armour=7), 4, 4)

        self.assertGreater(self.simulation._damage(brute, soft), self.simulation._damage(plain, soft))
        self.assertLess(self.simulation._damage(plain, armoured), self.simulation._damage(plain, soft))

    def test_kill_is_counted_and_corpse_is_buried(self):
        hunter = self.simulation._add_agent(encode_dna("predator", strength=7), 5, 5)
        victim = self.simulation._add_agent(encode_dna("grazer"), 5, 6)
        victim.health = 1
        self.simulation._index_cells()

        self.simulation._attack(hunter, victim)

        self.assertFalse(victim.alive)
        self.assertIsNone(victim.brain)
        self.assertEqual(self.simulation.deaths, 1)
        self.assertGreater(hunter.mind["aggression"], hunter.inborn["aggression"])
        for _ in range(EIGHT_TURN_DAYS["CORPSE_TURNS"]):
            self.simulation._take_turn()
        self.assertNotIn(victim, self.simulation.agents)

    def test_armed_prey_stings_its_attacker(self):
        hunter = self.simulation._add_agent(encode_dna("predator", fear=3), 5, 5)
        victim = self.simulation._add_agent(encode_dna("grazer", weapons=7, size=7), 5, 6)
        self.simulation._index_cells()

        self.simulation._attack(hunter, victim)

        self.assertLess(hunter.health, hunter.max_health)
        self.assertGreater(hunter.mind["fear"], 3)
        self.assertGreater(victim.mind["fear"], victim.inborn["fear"])

    def test_a_history_left_behind_is_cleared_away_once_stale(self):
        import os
        import time
        from tools.Simulation import STALE_HISTORY_HOURS, remove_stale_histories
        import tempfile
        from pathlib import Path
        from tools.Simulation import HISTORY_PREFIX
        old, new = (Path(tempfile.mkdtemp(prefix=HISTORY_PREFIX)) for _ in range(2))  # as earlier versions left them
        long_ago = time.time() - (STALE_HISTORY_HOURS + 1) * 3600
        os.utime(old, (long_ago, long_ago))
        remove_stale_histories()
        self.assertEqual((old.exists(), new.exists()), (False, True))
        new.rmdir()

    def test_plants_seed_less_the_more_plants_shade_them(self):
        plant = self.simulation._add_agent(encode_dna("plant", fertility=7), 5, 5)  # a 10% chance alone
        self.simulation._index_cells()
        seeded = []
        for shade in range(4):
            if shade:
                self.simulation._add_agent(encode_dna("plant"), 5 + shade, 5)  # within three cells
                self.simulation._index_cells()
            count = 0
            for roll in (0.02, 0.05, 0.08):
                with patch.object(self.simulation.random, "random", return_value=roll),                         patch.object(self.simulation.random, "randrange", return_value=0):  # beside it, on the map
                    before = len(self.simulation.agents)
                    self.simulation._seed(plant)
                    count += len(self.simulation.agents) > before or bool(self.simulation.seeds)  # sprouted or waits
                    del self.simulation.agents[before:]
                    self.simulation.seeds.clear()
                    self.simulation._index_cells()
                plant.hunger = 0
            seeded.append(count)
        self.assertEqual(seeded, [3, 2, 1, 0])  # a chance of 10%, then two thirds, a third and none

    def test_the_simulation_ends_when_no_animals_are_left(self):
        simulation = Simulation(width=10, height=10, population=0, seed=1)
        plant = simulation._add_agent(encode_dna("plant"), 1, 1)
        grazer = simulation._add_agent(encode_dna("grazer"), 5, 5)
        self.assertIsNone(simulation.end_reason)

        grazer.health = 0
        simulation._die(grazer, "killed")

        self.assertEqual(simulation.end_reason, "extinct")
        self.assertTrue(plant.alive)

    def test_the_simulation_ends_when_every_cell_is_taken(self):
        simulation = Simulation(width=10, height=10, population=0, seed=1)
        simulation._add_agent(encode_dna("grazer"), 0, 0)
        for x in range(10):
            for y in range(10):
                if (x, y) != (0, 0):
                    simulation._add_agent(encode_dna("plant"), x, y)

        self.assertEqual(simulation.end_reason, "full")

    def test_an_ended_simulation_stops(self):
        with patch.multiple("tools.Simulation", CLIMATE_DAMAGE=0, STARVING_DAMAGE=0):  # a world that lasts, whatever its chance until it is ended
            simulation = Simulation(width=20, height=20, population=30, seed=4)
            for _ in range(16):
                simulation.advance()
            for agent in simulation.living:
                if agent.species != "plant":
                    agent.health = 0
                    simulation._die(agent, "killed")

            simulation.advance()
            self.assertTrue(simulation.ended)
            self.assertEqual(simulation.turn, 16)

class NewTraitTests(unittest.TestCase):
    def setUp(self):
        self.simulation = Simulation(width=12, height=12, population=0, seed=3)
        self.simulation.grass.clear()

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)  # no limit from the energy given
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    @patch("tools.Simulation.GRAZER_BREEDING_COST", 1.0)  # a grazer's full cost, as these figures assume
    def test_litter_size_sets_how_many_young_share_the_parents_energy(self):
        lay_plenty_of_grass(self.simulation)
        dna = encode_dna("grazer", fertility=7, litter=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        self.simulation._population = 2

        deliver(self.simulation, first, second, litter=None)

        young = self.simulation.agents[2:]
        self.assertEqual(len(young), 6)
        for child in young:  # the parents give 10% of their small stomachs each, shared six ways
            self.assertAlmostEqual(child.hunger, 100 - 2 * 10 * 0.5 / 6 / child.stomach)
        self.assertEqual((first.children, second.children), (6, 6))

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.NEWBORN_FOOD", 5.0)
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    def test_parents_conceive_only_as_many_young_as_they_can_feed(self):
        dna = encode_dna("grazer", fertility=7, litter=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        self.simulation._population = 2

        first.hunger = second.hunger = 90  # each with 10% of a stomach left to give

        deliver(self.simulation, first, second, litter=None)

        # six young by their traits, but 10% of a stomach from each parent feeds only four at 5% each
        self.assertEqual(len(self.simulation.agents), 2 + 4)

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)
    @patch("tools.Simulation.NEWBORN_FOOD", 5.0)
    def test_what_parents_could_give_sets_the_litter_not_their_cheap_breeding(self):
        for species in ("grazer", "predator"):  # the fertile pay little, and a predator half that: no smaller litters
            simulation = Simulation(width=12, height=12, population=0, seed=3)
            dna = encode_dna(species, fertility=7, litter=7)
            first = simulation._add_agent(dna, 5, 5)
            second = simulation._add_agent(dna, 5, 6)
            simulation._index_cells()
            simulation._population = 2
            with patch("tools.Simulation.PREY_PER_PREDATOR", 0.0):
                deliver(simulation, first, second, litter=None)
            self.assertEqual(len(simulation.agents), 2 + 6)  # all six of their traits: 25% each could feed ten at 5%

    def test_a_pair_too_poor_to_feed_any_young_at_newborn_food_still_has_one(self):
        dna = encode_dna("grazer", fertility=7, litter=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        self.simulation._population = 2

        first.hunger = second.hunger = 98  # 2% of a stomach left each: not enough for one young at 5%

        deliver(self.simulation, first, second, litter=None)

        self.assertEqual(len(self.simulation.agents), 2 + 1)  # but always at least one

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    def test_large_bodies_with_a_low_litter_trait_have_single_young(self):
        dna = encode_dna("grazer", fertility=7, litter=0, size=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()

        deliver(self.simulation, first, second, litter=None)

        self.assertEqual(len(self.simulation.agents), 3)

    def test_smaller_bodies_have_bigger_litters(self):
        for litter in range(8):
            sizes = [litter_size([(litter, size)] * 2) for size in range(8)]
            self.assertEqual(sizes, sorted(sizes, reverse=True), f"litter trait {litter}")
        self.assertEqual((litter_size([(7, 0)] * 2), litter_size([(0, 7)] * 2)), (12, 1))  # twice the usual, smallest
        with patch("tools.Simulation.SMALL_LITTERS", 1.0):
            self.assertEqual(litter_size([(7, 0)] * 2), 6)
        self.assertEqual(litter_size([(4, 3)] * 2), round(4 * (1 + 4 / 7)))  # a middling body, part way
        self.assertEqual(litter_size([(7, 0), (0, 7)]), litter_size([(3, 3)] * 2))  # parents average out

    def test_a_struck_animal_can_defend_against_its_assailant_alongside(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", size=7, strength=7), 5, 5)
        bystander = self.simulation._add_agent(encode_dna("predator"), 4, 5)
        predator = self.simulation._add_agent(encode_dna("predator", size=7, strength=7, armour=7), 5, 6)
        self.simulation._index_cells()
        self.assertNotIn(ACTIONS.index("defend"), self.simulation._sense(grazer)[1])

        self.simulation._attack(predator, grazer)
        senses, options, situation = self.simulation._sense(grazer)
        self.assertIn(ACTIONS.index("defend"), options)
        self.assertIs(situation["assailant"], predator)  # not the bystander, which never struck
        self.assertEqual(senses[SENSES.index("assailant_near")], 1)

        health, hunger = predator.health, grazer.hunger
        damage = self.simulation._damage(grazer, predator, defending=True)  # its full force, in defence
        self.simulation._act(grazer, "defend", situation)
        self.assertAlmostEqual(predator.health, health - damage)
        self.assertGreater(grazer.hunger, hunger)  # striking back costs effort, and feeds nothing
        self.assertEqual(grazer.last_action, "defended")

    def test_a_counterblow_scales_with_size_and_strength_and_can_kill(self):
        attacker = self.simulation._add_agent(encode_dna("predator"), 5, 5)
        small = self.simulation._add_agent(encode_dna("grazer"), 5, 6)
        large = self.simulation._add_agent(encode_dna("grazer", size=7, strength=7), 6, 5)
        self.assertGreater(self.simulation._damage(large, attacker), 2 * self.simulation._damage(small, attacker))

        attacker.health = 1
        self.simulation._index_cells()
        self.simulation._defend(large, attacker)
        self.assertFalse(attacker.alive)

    def test_the_chance_to_defend_passes_once_the_animal_has_chosen(self):
        grazer = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        predator = self.simulation._add_agent(encode_dna("predator", weapons=0), 5, 6)
        self.simulation._index_cells()
        self.simulation._attack(predator, grazer)
        self.assertEqual(grazer.assailant, predator.identifier)

        self.simulation._think(grazer)
        self.assertIsNone(grazer.assailant)

    def test_the_fearless_never_break_and_the_fearful_flee_their_assailant(self):
        brave = self.simulation._add_agent(encode_dna("grazer", fear=0), 5, 5)
        timid = self.simulation._add_agent(encode_dna("grazer", fear=7, strength=7, intellect=7), 2, 2)  # strong enough to defend; too clever to freeze
        brute = self.simulation._add_agent(encode_dna("predator", weapons=0), 5, 6)
        bully = self.simulation._add_agent(encode_dna("predator", weapons=0), 2, 3)
        self.simulation._index_cells()
        self.simulation._attack(brute, brave)
        self.assertFalse(brave.panicked)

        timid.health = 1  # all but dead, and fully fearful: certain to break, whatever the roll
        with patch.object(self.simulation.random, "random", return_value=0.0):
            self.simulation._struck(timid, bully)
        self.assertTrue(timid.panicked)
        senses, options, situation = self.simulation._sense(timid)
        self.assertIn(ACTIONS.index("defend"), options)  # it could have fought, but fear decides
        self.simulation._think(timid)
        self.assertEqual(timid.last_action, "panicked")
        self.assertGreater(abs(timid.x - bully.x) + abs(timid.y - bully.y), 1)
        self.assertFalse(timid.panicked)

    def test_morale_breaks_more_often_the_more_hurt_and_afraid(self):
        striker = self.simulation._add_agent(encode_dna("predator"), 1, 1)
        def breaks(fear, health_share):
            victim = self.simulation._add_agent(encode_dna("grazer", fear=fear), 3, 3)
            victim.health = victim.max_health * health_share
            broke = 0
            for _ in range(2000):
                victim.panicked = False
                self.simulation._struck(victim, striker)
                broke += victim.panicked
                victim.mind["fear"] = float(fear)  # undo what panicking taught it
            return broke / 2000
        self.assertAlmostEqual(breaks(7, 1.0), 0.3, delta=0.04)
        self.assertGreater(breaks(7, 0.2), 0.8)
        self.assertLess(breaks(2, 0.2), 0.35)

    def test_armed_plants_strike_back_at_browsers_and_unarmed_ones_cannot(self):
        thorny = self.simulation._add_agent(encode_dna("plant", size=7, strength=7, weapons=7), 5, 5)
        bare = self.simulation._add_agent(encode_dna("plant", size=7, strength=7, weapons=0), 9, 9)
        first = self.simulation._add_agent(encode_dna("grazer"), 5, 6)
        second = self.simulation._add_agent(encode_dna("grazer"), 9, 10)
        self.simulation._index_cells()

        self.simulation._browse(first, thorny)
        self.simulation._browse(second, bare)
        self.assertAlmostEqual(first.max_health - first.health, self.simulation._damage(thorny, first))
        self.assertEqual(second.health, second.max_health)
        self.assertEqual(thorny.last_action, "new")  # a plant has no brain to reward

    def test_a_plants_thorns_come_mostly_from_its_weapons_and_never_from_strength(self):
        grazer = self.simulation._add_agent(encode_dna("grazer"), 1, 1)
        def thorns(**traits):
            return self.simulation._damage(self.simulation._add_agent(encode_dna("plant", **traits), 5, 5), grazer)
        self.assertEqual(thorns(weapons=4, strength=0), thorns(weapons=4, strength=7))
        self.assertGreater(thorns(weapons=7, size=0), 3 * thorns(weapons=0, size=7))
        self.assertAlmostEqual(thorns(weapons=7, size=7), 15)

    def test_predators_are_one_kind_within_a_quarter_and_hunt_others_only_when_hungry(self):
        dna = encode_dna("predator", size=3)
        hunter = self.simulation._add_agent(dna, 1, 1)
        near = self.simulation._add_agent(dna ^ (0xFF << 56), 2, 2)  # cyan byte inverted: 25% apart
        far = self.simulation._add_agent(dna ^ (0xFFFF << 48), 3, 3)  # cyan and magenta inverted: 50% apart
        self.assertTrue(self.simulation._same_kind(hunter, near))
        self.assertFalse(self.simulation._same_kind(hunter, far))
        self.assertFalse(self.simulation._is_prey(hunter, far))  # not hungry: no other predator is prey
        hunter.hunger = far.hunger = 95
        self.assertTrue(self.simulation._is_prey(hunter, far))
        self.assertTrue(self.simulation._is_prey(far, hunter))  # and so each hunts, and flees, the other
        self.simulation._index_cells()
        self.assertIn(hunter, self.simulation._look_around(far, 5)[:2])  # as prey, and as a threat

    def test_cannibalism_waits_on_hunger_past_empathy_tolerance_and_patience(self):
        gentle = self.simulation._add_agent(encode_dna("predator", empathy=7, tolerance=7, patience=7), 1, 1)
        ruthless = self.simulation._add_agent(encode_dna("predator", empathy=0, tolerance=0, patience=0), 2, 2)
        middling = self.simulation._add_agent(encode_dna("predator", empathy=7, tolerance=0, patience=0), 3, 3)
        kin = self.simulation._add_agent(gentle.dna ^ (0xFFFF << 48), 4, 4)  # another kind: its own is never prey
        for predator in (gentle, ruthless, middling):
            predator.hunger = 50
        self.assertFalse(self.simulation._is_prey(gentle, kin))
        self.assertTrue(self.simulation._is_prey(ruthless, kin))
        self.assertTrue(self.simulation._is_prey(middling, kin))  # reluctant only to a third
        middling.hunger = 30
        self.assertFalse(self.simulation._is_prey(middling, kin))
        gentle.hunger = 99
        self.assertFalse(self.simulation._is_prey(gentle, kin))  # never, short of starving to death

    def test_killing_its_own_kind_pains_an_empathetic_predator_most(self):
        dna = encode_dna("predator", empathy=7, aggression=0, strength=7, size=7)
        hunter = self.simulation._add_agent(dna, 5, 5)
        kin = self.simulation._add_agent(dna, 5, 6)
        stranger = self.simulation._add_agent(dna ^ (0xFF << 56), 6, 5)
        self.simulation._index_cells()
        for victim in (kin, stranger):
            hunter.reward = 0
            self.simulation._attack(hunter, victim)
            if victim is kin:
                kin_pain = -hunter.reward
        self.assertGreater(kin_pain, -hunter.reward)

    def test_grass_grows_twice_as_fast_on_and_around_corpses(self):
        rows = self.simulation._grass_rows  # grass grows only where it is medium
        self.assertTrue({7, 8, 9} <= set(rows))
        corpse = self.simulation._add_agent(encode_dna("grazer"), 0, 8)
        corpse.health = 0
        self.simulation._die(corpse, "wounded")
        self.simulation.grass.clear()
        self.simulation._sow(20000)
        self.assertTrue(all(y in rows for _, y in self.simulation.grass))
        around = [((dx % 12), 8 + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]  # wrapping round the edge
        fertile = sum(self.simulation.grass.get(cell, 0) for cell in around) / len(around)
        elsewhere = (sum(self.simulation.grass.values()) - fertile * len(around)) / (12 * len(rows) - len(around))
        self.assertAlmostEqual(fertile / elsewhere, 2, delta=0.35)

    @patch("tools.Simulation.PACK_RIVALRY", 1.0)  # rivalry measured among predators counting fully
    def test_a_predators_territory_grows_rivalrous_past_a_few_other_predators(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        predator = simulation._add_agent(encode_dna("predator", empathy=0, sight=1), 15, 15)  # tolerates just one other, within five cells
        for count, x in enumerate((10, 11, 12, 18), start=1):
            simulation._add_agent(encode_dna("predator"), x, 15)
            simulation._add_agent(encode_dna("grazer"), x, 16)  # other animals don't count
            simulation._index_cells()
            self.assertAlmostEqual(simulation._territory(predator)[0], max(0, count - 1) / 3)
        simulation._add_agent(encode_dna("predator"), 15, 25)  # beyond its territory
        simulation._index_cells()
        self.assertEqual(simulation._territory(predator)[0], 1)
        self.assertEqual(simulation._sense(predator)[0][SENSES.index("rivalry")], 1)

    @patch("tools.Simulation.PACK_RIVALRY", 1.0)  # rivalry measured among predators counting fully
    def test_the_more_empathetic_a_predator_the_more_rivals_it_tolerates(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        callous = simulation._add_agent(encode_dna("predator", empathy=0, sight=1), 15, 15)  # territories of five cells
        caring = simulation._add_agent(encode_dna("predator", empathy=7, sight=1), 15, 16)
        for x in (12, 13, 17, 18):
            simulation._add_agent(encode_dna("predator"), x, 15)
        simulation._index_cells()
        # each sees the other and four more: five rivals
        self.assertEqual(simulation._territory(callous)[0], 1)    # tolerates one: four too many
        self.assertEqual(simulation._territory(caring)[0], 0)     # tolerates five
        caring.mind["empathy"] = 3.5                         # learned callousness: tolerates three
        self.assertAlmostEqual(simulation._territory(caring)[0], 2 / 3)

    @patch("tools.Simulation.PACK_RIVALRY", 1.0)  # rivalry measured among predators counting fully
    def test_predators_count_only_predators_as_rivals_for_their_territory(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        predator = simulation._add_agent(encode_dna("predator", empathy=0, sight=1), 15, 15)  # tolerates one rival, within five cells
        for x in (12, 13, 17):
            simulation._add_agent(encode_dna("predator"), x, 15)
        simulation._add_agent(encode_dna("omnivore"), 16, 15)  # omnivores and grazers are prey, not rivals
        simulation._add_agent(encode_dna("grazer"), 18, 15)
        simulation._index_cells()
        self.assertAlmostEqual(simulation._territory(predator)[0], 2 / 3)

    def test_omnivores_are_territorial_at_half_strength_and_more_by_empathy(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        callous = simulation._add_agent(encode_dna("omnivore", empathy=0, sight=1), 15, 15)   # tolerates two, within five cells
        caring = simulation._add_agent(encode_dna("omnivore", empathy=7, sight=1), 15, 16)    # tolerates ten
        for x in (10, 11, 12, 18, 19, 20):
            simulation._add_agent(encode_dna("omnivore"), x, 15)
        simulation._index_cells()
        self.assertEqual(simulation._territory(callous)[0], 0.5)  # seven rivals: five too many, at half strength
        self.assertEqual(simulation._territory(caring)[0], 0)

    def test_omnivores_fight_their_own_only_in_an_overcrowded_territory(self):
        ruthless = self.simulation._add_agent(encode_dna("omnivore", empathy=0, tolerance=0, patience=0), 1, 1)
        other = self.simulation._add_agent(encode_dna("omnivore"), 2, 1)
        ruthless.hunger = 50
        self.assertFalse(self.simulation._is_prey(ruthless, other))
        ruthless.own_rivalry = 0.5
        self.assertFalse(self.simulation._is_prey(ruthless, other))  # well fed: no hostility to its own (see HOSTILITY_IN_WANT)
        ruthless.in_want = True
        self.assertTrue(self.simulation._is_prey(ruthless, other))
        gentle = self.simulation._add_agent(encode_dna("omnivore", empathy=7, tolerance=7, patience=7), 3, 3)
        gentle.hunger, gentle.own_rivalry, gentle.in_want = 80, 0.5, True  # reluctance worn down by a quarter, to three quarters
        self.assertTrue(self.simulation._is_prey(gentle, other))
        gentle.hunger = 70
        self.assertFalse(self.simulation._is_prey(gentle, other))

    def test_omnivores_around_a_predator_are_prey_not_rivals_and_dont_turn_it_on_its_kin(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        predator = simulation._add_agent(encode_dna("predator", empathy=0), 15, 15)
        for x in (11, 12, 13, 17, 18, 19):
            simulation._add_agent(encode_dna("omnivore"), x, 15)
        simulation._index_cells()
        self.assertEqual(simulation._territory(predator), (0.0, 0.0))  # not crowded by another species
        gentle = simulation._add_agent(encode_dna("predator", empathy=7, tolerance=7, patience=7), 20, 20)
        gentle.rivalry, gentle.hunger = 1.0, 30
        self.assertFalse(simulation._is_prey(gentle, simulation._add_agent(gentle.dna, 20, 21)))

    def test_omnivores_count_only_omnivores_as_rivals(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        omnivore = simulation._add_agent(encode_dna("omnivore", empathy=0), 15, 15)  # tolerates two
        for x in (11, 12, 13, 17, 18):
            simulation._add_agent(encode_dna("predator"), x, 15)
        simulation._index_cells()
        self.assertEqual(simulation._territory(omnivore), (0.0, 0.0))  # predators are prey, not rivals
        self.assertTrue(simulation._is_prey(omnivore, simulation.agents[1]))
        for x in (14, 16, 15):
            simulation._add_agent(encode_dna("omnivore"), x, 14)
        simulation._index_cells()
        rivals, own = simulation._territory(omnivore)  # three omnivores: one more than it tolerates, at half strength
        self.assertAlmostEqual(rivals, 1 / 6)
        self.assertAlmostEqual(own, 1 / 6)

    def test_an_overcrowded_territory_wears_down_reluctance_to_hunt_other_kinds_but_never_its_own(self):
        gentle = self.simulation._add_agent(encode_dna("predator", empathy=7, tolerance=7, patience=7), 1, 1)
        kin = self.simulation._add_agent(gentle.dna, 2, 1)
        stranger = self.simulation._add_agent(gentle.dna ^ (0xFFFF << 48), 3, 1)  # 50% apart: another kind
        gentle.hunger, gentle.own_rivalry, gentle.in_want = 70, 0.8, True  # reluctance worn down by RIVALRY_WEAR of 0.8, to 0.6
        self.assertTrue(self.simulation._is_prey(gentle, stranger))
        gentle.in_want = False  # well fed: crowding wears nothing down
        self.assertFalse(self.simulation._is_prey(gentle, stranger))
        gentle.in_want = True
        gentle.hunger = 50
        self.assertFalse(self.simulation._is_prey(gentle, stranger))
        gentle.hunger = 99
        self.assertFalse(self.simulation._is_prey(gentle, kin))  # never its own kind

    def test_crowded_territory_is_uncomfortable_and_killing_a_rival_a_relief(self):
        hunter = self.simulation._add_agent(encode_dna("predator", strength=7, size=7, aggression=0, empathy=0),
                                            5, 5)
        situation = {"kin": 0, "others": 0, "threats": 0}
        calm = self.simulation._comfort(hunter, {**situation, "rivalry": 0.0})
        self.assertLess(self.simulation._comfort(hunter, {**situation, "rivalry": 1.0}), calm)

        rival = self.simulation._add_agent(encode_dna("predator") ^ (0xFF << 56), 5, 6)
        rival.health = 1
        self.simulation._index_cells()
        hunter.rivalry, hunter.reward = 1.0, 0.0
        self.simulation._attack(hunter, rival)
        self.assertGreater(hunter.reward, 0.4)  # all relief: it takes no joy in fighting itself

    def test_a_world_sets_its_own_mutation_chances(self):
        stable = Simulation(width=12, height=12, population=0, seed=3, mind_mutation=0, body_mutation=0)
        dna = encode_dna("grazer", fertility=7, fear=3, size=2)
        first, second = stable._add_agent(dna, 5, 5), stable._add_agent(dna, 5, 6)
        stable._index_cells()
        for _ in range(20):
            first.hunger = second.hunger = first.cooldown = second.cooldown = 0
            first.mind = dict(second.mind)  # alike, so the child's mind is exactly theirs
            before = dict(first.mind)  # breeding itself shifts the parents' minds
            deliver(stable, first, second)
            child = stable.agents.pop()
            self.assertEqual(child.mind, before)
            self.assertEqual(child.body, first.body)
        with self.assertRaises(ValueError):
            Simulation(width=12, height=12, population=0, mind_mutation=101)

    def test_herd_instinct_is_the_lower_of_empathy_and_patience(self):
        animal = self.simulation._add_agent(encode_dna("grazer", empathy=7, patience=2), 1, 1)
        self.assertAlmostEqual(animal.herd_instinct, 2 / 7)
        animal.mind["patience"] = 7.0
        self.assertEqual(animal.herd_instinct, 1)

    def test_herd_mates_are_its_species_and_kind_that_it_would_accept_as_mates(self):
        dna = encode_dna("grazer", empathy=7, patience=7)
        animal = self.simulation._add_agent(dna, 5, 5)
        mate = self.simulation._add_agent(dna, 5, 7)
        stranger = self.simulation._add_agent(dna ^ (0xFF << 56), 7, 5)  # ring 25% apart
        omnivore = self.simulation._add_agent(encode_dna("omnivore", empathy=7, patience=7), 3, 5)
        self.assertTrue(self.simulation._herd_mate(animal, mate))
        self.assertFalse(self.simulation._herd_mate(animal, stranger))
        self.assertFalse(self.simulation._herd_mate(animal, omnivore))
        animal.mind["tolerance"] = 7.0  # the tolerant herd with other kinds of their species
        self.assertTrue(self.simulation._herd_mate(animal, stranger))
        predator = self.simulation._add_agent(encode_dna("predator", tolerance=7), 9, 9)
        other_kind = self.simulation._add_agent(encode_dna("predator", tolerance=7) ^ (0xFFFF << 48), 9, 10)  # 50% apart
        self.assertFalse(self.simulation._herd_mate(predator, other_kind))  # packs keep to their kind

    def test_the_herd_action_moves_toward_the_middle_of_the_herd(self):
        dna = encode_dna("grazer", empathy=7, patience=7)
        animal = self.simulation._add_agent(encode_dna("grazer", empathy=7, patience=7, fear=7, sight=1), 2, 5)  # sees its herd four off
        for x, y in ((5, 4), (5, 6), (6, 5)):
            self.simulation._add_agent(dna, x, y)
        self.simulation._index_cells()
        senses, options, situation = self.simulation._sense(animal)
        self.assertIn(ACTIONS.index("herd"), options)
        self.assertEqual(situation["herd_middle"], (5, 5))
        self.simulation._act(animal, "herd", situation)
        self.assertEqual((animal.x, animal.y, animal.last_action), (4, 5, "herded"))  # two cells a step

    def test_the_fearful_keep_to_the_middle_of_the_herd_and_the_fearless_roam_its_edge(self):
        dna = encode_dna("grazer", empathy=7, patience=7)
        for x, y in ((6, 4), (6, 6), (7, 5)):
            self.simulation._add_agent(dna, x, y)
        fearful = self.simulation._add_agent(encode_dna("grazer", empathy=7, patience=7, fear=7, sight=1), 5, 5)
        fearless = self.simulation._add_agent(encode_dna("grazer", empathy=7, patience=7, fear=0, sight=1), 4, 5)
        self.simulation._index_cells()
        herd = ACTIONS.index("herd")
        self.assertIn(herd, self.simulation._sense(fearful)[1])       # one step from the middle is too far
        self.assertNotIn(herd, self.simulation._sense(fearless)[1])   # two steps out is near enough
        fearless.x = 1
        self.simulation._index_cells()
        self.assertIn(herd, self.simulation._sense(fearless)[1])      # but not five

    def test_the_fearful_feel_their_herd_most(self):
        fearful = self.simulation._add_agent(encode_dna("grazer", empathy=7, patience=7, fear=7), 1, 1)
        fearless = self.simulation._add_agent(encode_dna("grazer", empathy=7, patience=7, fear=0), 3, 3)
        among = {"kin": 0, "others": 0, "threats": 0, "herd": True, "herd_near": 3}
        self.assertAlmostEqual(self.simulation._comfort(fearful, among), 3 * self.simulation._comfort(fearless, among))

    def test_herd_animals_enjoy_their_herd_and_feel_its_absence(self):
        herder = self.simulation._add_agent(encode_dna("grazer", empathy=7, patience=7), 1, 1)
        loner = self.simulation._add_agent(encode_dna("grazer", empathy=0, patience=7), 3, 3)
        among = {"kin": 0, "others": 0, "threats": 0, "herd": True, "herd_near": 3}
        alone = {**among, "herd": False, "herd_near": 0}
        self.assertGreater(self.simulation._comfort(herder, among), self.simulation._comfort(herder, alone))
        self.assertLess(self.simulation._comfort(herder, alone), 0)
        self.assertEqual(self.simulation._comfort(loner, among), self.simulation._comfort(loner, alone))

    def test_a_herd_calms_fear_of_hunters(self):
        herder = self.simulation._add_agent(encode_dna("grazer", empathy=7, patience=7, fear=7), 1, 1)
        threatened = {"kin": 0, "others": 0, "threats": 2, "herd": True}
        self.assertGreater(self.simulation._comfort(herder, {**threatened, "herd_near": 3}),
                           self.simulation._comfort(herder, {**threatened, "herd_near": 0}))

    def test_a_herd_steadies_morale(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        dna = encode_dna("grazer", empathy=7, patience=7, fear=7)
        striker = simulation._add_agent(encode_dna("predator"), 20, 20)
        alone = simulation._add_agent(dna, 5, 5)
        herded = simulation._add_agent(dna, 15, 15)
        for x, y in ((14, 15), (16, 15), (15, 16)):
            simulation._add_agent(dna, x, y)
        simulation._index_cells()
        def breaks(victim):
            broke = 0
            for _ in range(2000):
                victim.panicked = False
                simulation._struck(victim, striker)
                broke += victim.panicked
                victim.mind["fear"] = 7.0
            return broke / 2000
        self.assertAlmostEqual(breaks(alone), 0.3, delta=0.04)
        self.assertAlmostEqual(breaks(herded), 0.3 * (1 - 0.6), delta=0.04)

    def test_striking_a_herd_mate_alarms_the_herd_and_rouses_those_beside_the_attacker_to_defend(self):
        dna = encode_dna("grazer", empathy=7, patience=7, sight=7, strength=7)  # strong enough to defend
        victim = self.simulation._add_agent(dna, 5, 5)
        beside = self.simulation._add_agent(dna, 6, 6)  # alongside the attacker, two cells from the victim
        near = self.simulation._add_agent(dna, 3, 5)
        far = self.simulation._add_agent(dna, 9, 9)
        predator = self.simulation._add_agent(encode_dna("predator", weapons=0), 6, 5)
        self.simulation._index_cells()
        self.simulation._attack(predator, victim)
        self.assertEqual((beside.alarm, near.alarm, far.alarm), (predator.identifier, predator.identifier, None))
        self.assertEqual((beside.herd_assailant, near.herd_assailant), (predator.identifier, None))

        senses, options, situation = self.simulation._sense(beside)
        self.assertEqual(senses[SENSES.index("alarm")], 1)
        self.assertIn(ACTIONS.index("defend"), options)
        beside.reward = 0
        self.simulation._act(beside, "defend", situation)
        self.assertGreater(beside.reward, 0.4)  # defending its herd pleases it
        senses, options, situation = self.simulation._sense(near)
        self.assertIn(ACTIONS.index("flee"), options)  # the alarm: flight from the attacker
        self.assertIs(situation["hunter"], predator)
        self.simulation._think(near)
        self.assertIsNone(near.alarm)

    def test_a_pack_strikes_harder_and_is_no_rival_to_its_own(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        dna = encode_dna("predator", empathy=7, patience=7, sight=1)  # its territory: five cells
        hunter = simulation._add_agent(dna, 10, 10)
        prey = simulation._add_agent(encode_dna("grazer", size=7), 10, 11)
        simulation._index_cells()
        alone = simulation._damage(hunter, prey)
        prey.health = prey.max_health
        simulation._attack(hunter, prey)
        self.assertAlmostEqual(prey.max_health - prey.health, alone)
        simulation._add_agent(dna, 11, 11)  # a pack-mate alongside the prey
        simulation._index_cells()
        prey.health = prey.max_health
        simulation._attack(hunter, prey)
        self.assertAlmostEqual(prey.max_health - prey.health, alone * 1.5)
        simulation._add_agent(dna, 9, 11)  # and a second: each adds
        simulation._index_cells()
        prey.health = prey.max_health
        simulation._attack(hunter, prey)
        self.assertAlmostEqual(prey.max_health - prey.health, alone * 2.0)
        for x, y in ((10, 12), (11, 12)):  # three count at most
            simulation._add_agent(dna, x, y)
        simulation._index_cells()
        prey.health = prey.max_health
        simulation._attack(hunter, prey)
        self.assertAlmostEqual(prey.max_health - prey.health, alone * 2.5)
        for x in range(4, 9):
            simulation._add_agent(dna, x, 10)
        simulation._index_cells()
        self.assertEqual(simulation._territory(hunter), (0.0, 0.0))  # however large, its pack is no rival
        for x, y in [(x, 10) for x in range(11, 17)] + [(x, 9) for x in range(12, 15)]:  # but another kind is
            simulation._add_agent(dna ^ (0xFFFF << 48), x, y)
        simulation._index_cells()
        self.assertGreater(simulation._territory(hunter)[0], 0)

    def test_each_species_weighs_the_food_it_eats_against_the_mouths_sharing_it(self):
        from tools.Simulation import PACK_MOUTHS, PREY_MEALS
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        simulation.grass.clear()
        simulation.grass.update({(15, 13): 4, (16, 15): 2})
        grazer = simulation._add_agent(encode_dna("grazer"), 15, 15)
        omnivore = simulation._add_agent(encode_dna("omnivore"), 14, 15)
        predator = simulation._add_agent(encode_dna("predator"), 17, 15)
        simulation._add_agent(encode_dna("plant", temperature=HOT), 15, 17)  # at home on the equator
        simulation._add_agent(encode_dna("grazer"), 15, 18)
        simulation._index_cells()
        simulation.grass_regrowth = 0  # judge the standing grass alone first
        # grazer: a quarter of 6 tufts and a plant (2 meals), at its specialist's 1.25, shared by
        # itself, another grazer, and an omnivore by half
        self.assertAlmostEqual(simulation._food_supply(grazer), 1.25 * (0.25 * 6 + 2) / (1 + 1 + 0.5))
        # omnivore: grass at half value, the plant at three quarters, two grazers as prey in full;
        # only the predator's half a mouth
        self.assertAlmostEqual(simulation._food_supply(omnivore), (0.5 * 0.25 * 6 + 0.75 * 2 + 2 * PREY_MEALS) / (1 + 0.5))
        # predator: no grass for it; two grazers and an omnivore as prey, and no rivals
        self.assertAlmostEqual(simulation._food_supply(predator), 3 * PREY_MEALS)
        # another kind of predator, though it may be hunted, is a rival for the prey, not food
        simulation._add_agent(encode_dna("predator") ^ (0xFFFF << 48), 18, 16)
        simulation._index_cells()
        self.assertAlmostEqual(simulation._food_supply(predator), 3 * PREY_MEALS / 2)
        # a pack-mate shares its kills, so counts as only part of a mouth
        simulation._add_agent(predator.dna, 18, 14)
        simulation._index_cells()
        self.assertAlmostEqual(simulation._food_supply(predator), 3 * PREY_MEALS / (2 + PACK_MOUTHS))

    def test_grass_is_judged_by_what_will_regrow_as_well_as_what_stands(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        simulation.grass.clear()
        grazer = simulation._add_agent(encode_dna("grazer"), 15, 15)
        simulation._index_cells()
        # every cell within six steps where grass grows now, of all the cells it grows in
        cells = sum(simulation.temperature(15 + dy) == MEDIUM for _, dy in nearby_offsets(6))
        expected = 1.25 * (cells * simulation.grass_regrowth / (30 * simulation._grass_reach[-1]) * 150)
        self.assertAlmostEqual(simulation._food_supply(grazer), expected)
        corner = simulation._add_agent(encode_dna("grazer"), 0, 0)  # a corner sees less of the world
        simulation._index_cells()
        self.assertLess(simulation._food_supply(corner), expected / 2)

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)  # no limit from the energy given
    @patch("tools.Simulation.PREY_PER_PREDATOR", 1.5)
    def test_a_predators_breeding_follows_the_prey_in_its_home_band_which_it_senses(self):
        from tools.Simulation import PREY_PER_PREDATOR
        simulation = Simulation(width=30, height=30, population=0, seed=3)  # temperate bands: rows 6-11 and 18-23
        dna = encode_dna("predator", fertility=7, litter=7)  # at home in the temperate bands
        first = simulation._add_agent(dna, 15, 8)
        second = simulation._add_agent(dna, 15, 9)
        simulation._add_agent(encode_dna("grazer"), 3, 20)  # the southern temperate band: not its home band
        simulation._add_agent(encode_dna("plant"), 4, 7)  # no prey
        simulation._index_cells()
        simulation._population = 3
        breed, home_food = ACTIONS.index("breed"), SENSES.index("home_food")
        self.assertEqual(simulation._home_prey(first), 0.0)
        senses, options, _ = simulation._sense(first)
        self.assertNotIn(breed, options)  # no prey at home: a hunter, like a grazer, doesn't breed below its need
        self.assertEqual(senses[home_food], 0.0)
        for x in (2, 4, 6):  # three prey at home: a grazer and two omnivores, shared by two predators
            simulation._add_agent(encode_dna("grazer" if x == 2 else "omnivore"), x, 10)
        simulation._index_cells()
        self.assertEqual(simulation._home_prey(first), 1.5)
        senses, options, _ = simulation._sense(first)
        self.assertIn(breed, options)
        self.assertEqual(senses[home_food], 0.5)  # half of the twice it needs for a full litter
        omnivore = simulation.agents[5]
        self.assertEqual(simulation._sense(omnivore)[0][home_food], simulation._home_fed(omnivore))  # its own: both foods

        deliver(simulation, first, second, litter=None)

        self.assertEqual(len(simulation.agents) - 7, 3)  # six young, halved: half the prey of a full litter

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)  # no limit from the energy given
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.5)
    def test_the_grass_of_a_grazers_or_omnivores_home_band_counts_toward_its_plants(self):
        from tools.Simulation import GRAZING, PLANT_MEALS, STANDING_GRASS
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        simulation.grass.clear()
        grazer = simulation._add_agent(encode_dna("grazer"), 15, 8)
        omnivore = simulation._add_agent(encode_dna("omnivore"), 16, 8)
        simulation._index_cells()
        self.assertEqual(simulation._home_plants(grazer), 0.0)  # no plants, no grass
        for x in (2, 3, 4, 5):
            simulation.grass[(x, 7)] = 4  # sixteen tufts in its band
        simulation._index_cells()
        self.assertAlmostEqual(simulation._home_plants(grazer), GRAZING["grazer"] * STANDING_GRASS * 16 / PLANT_MEALS)
        self.assertGreater(simulation._home_fed(omnivore), 0.0)  # the grass as plants, less well digested

    def test_a_grazers_breeding_follows_the_plants_in_its_home_band(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)  # temperate bands: rows 6-11 and 18-23
        simulation.grass.clear()  # no grass: plants alone feed it here
        dna = encode_dna("grazer", fertility=7, litter=7)  # at home in the temperate bands; a litter of six
        first = simulation._add_agent(dna, 15, 8)
        second = simulation._add_agent(dna, 15, 9)
        simulation._add_agent(encode_dna("plant"), 3, 20)  # the southern temperate band: not its home band
        simulation._index_cells()
        simulation._population = 2
        breed = ACTIONS.index("breed")
        self.assertEqual(simulation._home_plants(first), 0.0)
        self.assertNotIn(breed, simulation._sense(first)[1])
        simulation._add_agent(encode_dna("plant"), 3, 7)
        simulation._index_cells()
        self.assertEqual(simulation._home_plants(first), 0.5)  # one plant shared by two grazers
        self.assertIn(breed, simulation._sense(first)[1])

        deliver(simulation, first, second, litter=None)

        self.assertEqual(len(simulation.agents) - 4, 3)  # six young, halved: half the plants of a full litter

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.FOOD_NEEDED", 3.0)  # food limiting breeding, as it may be set to
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)  # no limit from the energy given
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    def test_scarce_food_stops_breeding_and_plenty_allows_full_litters(self):
        dna = encode_dna("grazer", fertility=7, litter=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        breed = ACTIONS.index("breed")
        self.simulation.grass_regrowth = 0  # a barren world
        self.assertNotIn(breed, self.simulation._sense(first)[1])  # no grass: no young to feed them on
        lay_plenty_of_grass(self.simulation)
        self.assertIn(breed, self.simulation._sense(first)[1])
        deliver(self.simulation, first, second, litter=None)
        self.assertEqual(len(self.simulation.agents), 2 + 6)

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.FOOD_NEEDED", 3.0)  # food limiting breeding, as it may be set to
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)  # no limit from the energy given
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    def test_a_litter_shrinks_as_food_runs_short(self):
        dna = encode_dna("grazer", fertility=7, litter=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        with patch.object(Simulation, "_food_supply", return_value=4.5):  # three quarters of plenty
            deliver(self.simulation, first, second, litter=None)
        self.assertEqual(len(self.simulation.agents), 2 + 5)  # six young at three quarters: 4.5, rounded up

    def test_a_distant_hunter_is_watched_but_not_fled(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", sight=7), 5, 6)
        predator = self.simulation._add_agent(encode_dna("predator"), 5, 2)
        self.simulation._index_cells()
        senses, options, situation = self.simulation._sense(grazer)
        self.assertIs(situation["hunter"], predator)  # it is seen
        self.assertGreater(senses[SENSES.index("threat_closeness")], 0)
        self.assertNotIn(ACTIONS.index("flee"), options)  # but four steps off is no reason to run

    def test_a_herd_keeping_watch_flees_only_hunters_closer_still(self):
        dna = encode_dna("grazer", empathy=7, patience=7, sight=7)
        grazer = self.simulation._add_agent(dna, 5, 6)
        self.simulation._add_agent(encode_dna("predator"), 5, 3)  # three steps off
        self.simulation._index_cells()
        flee = ACTIONS.index("flee")
        self.assertIn(flee, self.simulation._sense(grazer)[1])
        for x, y in ((4, 6), (6, 6), (5, 7)):
            self.simulation._add_agent(dna, x, y)
        self.simulation._index_cells()
        self.assertEqual(self.simulation._flee_range(grazer, 3), 1.5)
        self.assertNotIn(flee, self.simulation._sense(grazer)[1])  # its herd watches with it

    @patch("tools.Simulation.KILL_MEAL", 25)  # a meal small enough to measure, short of filling it
    def test_grazers_are_the_plant_and_grass_specialists_and_omnivores_live_on_meat(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", size=7), 1, 1)
        omnivore = self.simulation._add_agent(encode_dna("omnivore", size=7), 3, 3)
        for animal in (grazer, omnivore):
            self.simulation.grass[(animal.x, animal.y)] = 1
            animal.hunger = 90
            self.simulation._act(animal, "eat", {})
        from tools.Simulation import GRASS_MEAL
        self.assertEqual((90 - grazer.hunger, 90 - omnivore.hunger), (1.25 * GRASS_MEAL / 2, GRASS_MEAL / 2 / 2))  # 1.25 and half

        plant = self.simulation._add_agent(encode_dna("plant", size=7), 8, 8)
        omnivore.x, omnivore.y, omnivore.hunger = 8, 9, 90
        self.simulation._index_cells()
        self.simulation._browse(omnivore, plant)
        self.assertEqual(omnivore.hunger, 90 - 0.75 * (PLANT_MEAL + PLANT_MEAL_FOR_SIZE) / 2)  # plants: three quarters

        prey = self.simulation._add_agent(encode_dna("grazer"), 9, 9)
        self.simulation._index_cells()
        omnivore.hunger, prey.health = 90, 1
        self.simulation._attack(omnivore, prey)
        effort = 0.2 * Simulation._damage(omnivore, prey) / omnivore.stomach
        self.assertAlmostEqual(90 - omnivore.hunger + effort, (5 + 25) / 2)  # meat: in full

    @patch("tools.Simulation.SWITCH_SHARE", 0.25)  # the switch measured at a quarter
    def test_hunters_switch_away_from_prey_that_is_scarce_nearby(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        simulation.grass.clear()
        omnivore = simulation._add_agent(encode_dna("omnivore", sight=7), 15, 15)
        grazer = simulation._add_agent(encode_dna("grazer"), 15, 16)
        for x in range(12, 16):  # four plants against one grazer: grazers are a fifth of its food
            simulation._add_agent(encode_dna("plant"), x, 13)
        simulation._index_cells()
        attack = ACTIONS.index("attack")
        self.assertNotIn(attack, simulation._sense(omnivore)[1])
        self.assertNotIn(ACTIONS.index("flee"), simulation._sense(grazer)[1])  # nothing to flee
        simulation._add_agent(encode_dna("grazer"), 16, 16)  # two in six: common enough
        simulation._index_cells()
        self.assertIn(attack, simulation._sense(omnivore)[1])

    def test_primal_fear_grows_with_the_disparity_and_spares_predators(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", size=0), 5, 5)
        brute = self.simulation._add_agent(encode_dna("predator", size=7, strength=7, weapons=7), 5, 8)
        weakling = self.simulation._add_agent(encode_dna("predator", size=0), 9, 9)
        self.assertGreater(Simulation.disparity(grazer, brute), 0.9)
        self.assertEqual(Simulation.disparity(brute, grazer), 0.0)  # the stronger feels none
        self.assertGreater(Simulation.disparity(grazer, brute), Simulation.disparity(grazer, weakling))
        with patch.object(self.simulation.random, "random", return_value=0.8):  # under the grazer's chance, over two thirds
            self.assertTrue(self.simulation._primal_fear(grazer, brute))
            small = self.simulation._add_agent(encode_dna("predator", size=0), 8, 1)
            self.assertFalse(self.simulation._primal_fear(small, brute))  # a predator is two thirds as susceptible
        self.assertTrue(self.simulation._primal_fear(grazer, brute))  # it lasts while a hunter is in sight
        self.assertFalse(self.simulation._primal_fear(grazer, None))  # and passes when none is
        self.assertFalse(grazer.primal_fear)

    def test_in_primal_fear_the_simple_freeze_and_the_clever_flee(self):
        dull = self.simulation._add_agent(encode_dna("grazer", size=0, intellect=0), 1, 1)
        bright = self.simulation._add_agent(encode_dna("grazer", size=0, intellect=7), 8, 6)
        self.simulation._add_agent(encode_dna("predator", size=7, strength=7, weapons=7), 1, 3)
        self.simulation._add_agent(encode_dna("predator", size=7, strength=7, weapons=7), 8, 8)
        self.simulation._index_cells()
        dull.primal_fear = bright.primal_fear = True
        before = (dull.x, dull.y, dull.hunger)
        with patch.object(self.simulation.random, "random", return_value=0.2):  # under the dull's freeze chance
            self.simulation._think_all([dull, bright])
        self.assertEqual(dull.last_action, "froze")
        self.assertEqual((dull.x, dull.y, dull.hunger), before)
        self.assertEqual(bright.last_action, "panicked")

    def test_predators_see_prey_further_than_anything_else(self):
        predator = self.simulation._add_agent(encode_dna("predator", sight=0), 1, 1)  # sees 2, prey 5
        omnivore = self.simulation._add_agent(encode_dna("omnivore", sight=0), 1, 8)
        grazer = self.simulation._add_agent(encode_dna("grazer"), 1, 5)
        self.simulation._index_cells()
        self.assertIs(self.simulation._sense(predator)[2]["quarry"], grazer)
        self.assertIsNone(self.simulation._sense(omnivore)[2]["quarry"])  # three away: beyond an omnivore's two

    def test_a_predators_young_are_predators(self):
        from tools.Simulation import predator_dna
        for species in ("plant", "grazer", "omnivore", "predator"):
            dna = encode_dna(species, size=5)
            made = predator_dna(dna)
            self.assertEqual(decode_body(made)["species"], "predator")
            self.assertEqual(decode_body(made)["size"], 5)
        self.assertEqual(predator_dna(encode_dna("predator")), encode_dna("predator"))

    def test_the_hunting_instinct_draws_a_hungry_predator_to_its_prey(self):
        predator = self.simulation._add_agent(encode_dna("predator", sight=7), 2, 2)
        self.simulation._add_agent(encode_dna("grazer", speed=0), 6, 2)  # along its own row: no further from home
        self.simulation._index_cells()
        predator.brain = Brain.random(random.Random(1))
        hunts = 0
        predator.hunger = 95  # very hungry, but alive
        for seed in range(40):
            self.simulation.random.seed(seed)
            predator.x, predator.y = 2, 2
            predator.stamina = FULL_STAMINA  # fresh each time, not worn out by the last
            self.simulation._index_cells()
            with patch.object(simulation_module, "HUNTING_INSTINCT", 5.0):
                self.simulation._think_all([predator])
            hunts += predator.last_action in ("hunted", "pounced")
        self.assertGreater(hunts, 30)  # an untrained brain, overwhelmingly drawn to the hunt

    def test_deaths_are_counted_by_species_and_cause(self):
        from tools.Insights import death_report_lines
        world = Simulation(width=30, height=30, population=60, seed=4)
        for _ in range(60):
            world.advance()
        counted = sum(sum(causes.values()) for causes in world.death_causes.values())
        self.assertEqual(counted, world.deaths)
        deaths = world.deaths_so_far()
        self.assertEqual(len(deaths), world.deaths)  # every death back to the start
        lines = death_report_lines(deaths)
        total = next(line for line in lines if line.startswith("ALL "))
        self.assertTrue(total.endswith(f"{world.deaths:>10}"))  # the total of totals
        for section in ("WHO KILLED WHOM", "WHAT THE KILLERS WERE DOING", "THE DEADLIEST KILLERS"):
            self.assertTrue(any(line.startswith(section) for line in lines))
        killings = sum(death.killer is not None for death in deaths)
        doing = lines[next(i for i, line in enumerate(lines) if line.startswith("WHAT THE KILLERS")) + 1:]
        self.assertEqual(sum(int(line.split()[-1]) for line in doing[1:doing.index("")]), killings)
        self.assertEqual(sum(sum(causes.values()) for causes in world.death_causes.values()), world.deaths)
        self.assertEqual(len(world.deaths_so_far()), world.deaths)
        self.assertEqual(death_report_lines(world.death_tally), lines)  # counted as they happened, the same as from them all

    def test_deaths_are_counted_by_age_at_death_in_bands_of_days_the_youngest_first(self):
        from tools.Insights import AGE_BAND_NAMES, DeathTally, death_report_lines
        tally = DeathTally()
        for days in (0, 5, 9, 45, 400, 2000, -1):
            tally.add(Death("starved", "grazer", 1, age_days=days))
        tally.add(Death("killed", "predator", 1, age_days=100))
        self.assertEqual([(name, sum(band.values())) for name, band in zip(AGE_BAND_NAMES, tally.ages) if band],
                         [("under a day", 1), ("1-9 days", 2), ("30-89 days", 1), ("90-179 days", 1), ("1-2 years", 1),
                          ("over 2 years", 1)])
        self.assertEqual(tally.ages[4], {"predator": 1})
        self.assertIn("AGE AT DEATH, by species", death_report_lines(tally))

    def test_deaths_are_kept_whole_only_for_the_latest_turns_and_the_tally_keeps_only_the_deadliest_killers_gone(self):
        from tools.Insights import DEADLIEST, DeathTally, death_report_lines
        from tools.Simulation import Death, RECENT_DEATH_TURNS
        tally = DeathTally()
        for killer in range(DEADLIEST + 5):
            for _ in range(killer + 1):
                tally.add(Death("killed", "grazer", 1, killer, "predator", "hunting"))
        tally.add(Death("starved", "grazer", 1))
        self.assertEqual((tally.killers, tally.whom["grazer"]["predator"]), (DEADLIEST + 5, (DEADLIEST + 5) * (DEADLIEST + 6) // 2))
        tally.let_go(lambda identifier: identifier == 0)  # the least deadly still alive
        self.assertEqual(len(tally.by_killer), DEADLIEST + 1)
        self.assertTrue(0 in tally.by_killer and 1 not in tally.by_killer and DEADLIEST + 4 in tally.by_killer)
        self.assertEqual(tally.killers, DEADLIEST + 5)  # still counted
        with patch.multiple("tools.Simulation", CLIMATE_DAMAGE=0, STARVING_DAMAGE=0, BIOME_GROUPS=0):  # a world that lasts, small
            world = Simulation(width=20, height=20, population=40, seed=3)
            for _ in range(RECENT_DEATH_TURNS + 50):
                world.advance()
        self.assertGreater(world.turn, RECENT_DEATH_TURNS)
        self.assertTrue(all(death.turn >= world.turn - RECENT_DEATH_TURNS for death in world.deaths_so_far()))
        total = next(line for line in death_report_lines(world.death_tally) if line.startswith("ALL "))
        self.assertTrue(total.endswith(f"{world.deaths:>10}"))  # yet every death counted

    def test_a_brain_matrix_shows_each_situation_its_species_meets(self):
        from tools.Insights import SCENARIOS, brain_matrix, brain_matrix_lines
        grazer = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        rows = brain_matrix(grazer)
        self.assertEqual(len(rows), sum("grazer" in species for *_, species in SCENARIOS))
        for _, chances in rows:
            self.assertAlmostEqual(sum(chances.values()), 1.0)
        lines = brain_matrix_lines(grazer)
        self.assertEqual(len(lines), len(rows) + 1)
        self.assertNotIn("hunt", lines[0].split())  # a grazer never meets a chance to hunt

    def test_predators_loom_larger_in_primal_fear_and_feel_half_their_fear(self):
        traits = dict(size=3, strength=3, weapons=0, armour=0)
        grazer = self.simulation._add_agent(encode_dna("grazer", **traits), 5, 5)
        omnivore = self.simulation._add_agent(encode_dna("omnivore", **traits), 6, 5)
        predator = self.simulation._add_agent(encode_dna("predator", **traits), 7, 5)
        self.assertEqual(Simulation.disparity(grazer, omnivore), 0.0)  # an even match
        self.assertGreater(Simulation.disparity(grazer, predator), 0.0)  # the same body, but a predator looms larger
        self.assertEqual(Simulation.disparity(predator, omnivore), 0.0)  # and sizes itself up as larger too
        bigger = self.simulation._add_agent(encode_dna("omnivore", size=5, strength=5, weapons=0, armour=0), 8, 5)
        self.assertAlmostEqual(Simulation.disparity(bigger, predator), 0.0)  # two steps up: the predator's match
        with patch.object(simulation_module, "PREDATOR_LOOMS", 0):
            self.assertEqual(Simulation.disparity(grazer, predator), 0.0)
        fearful = self.simulation._add_agent(encode_dna("predator", fear=7), 9, 9)
        self.assertAlmostEqual(fearful.fearfulness, 0.5)
        self.assertAlmostEqual(self.simulation._add_agent(encode_dna("grazer", fear=7), 9, 8).fearfulness, 1.0)

    def test_hunger_lets_a_predator_ignore_its_fear_until_none_is_left_as_it_starves(self):
        hunter = self.simulation._add_agent(encode_dna("predator", fear=7), 5, 5)
        grazer = self.simulation._add_agent(encode_dna("grazer", fear=7), 6, 5)
        for agent in (hunter, grazer):
            agent.hunger = 0.0
        self.assertAlmostEqual(hunter.fearfulness, 0.5)
        hunter.hunger, grazer.hunger = 60.0, 60.0
        self.assertAlmostEqual(hunter.fearfulness, 0.5 * 0.4)
        self.assertAlmostEqual(grazer.fearfulness, 1.0)  # only predators
        hunter.hunger = 100.0
        self.assertEqual(hunter.fearfulness, 0.0)
        self.assertEqual(hunter.unafraid, 0.0)  # nor will primal fear seize it

    def test_predators_think_twice_as_well_hard_won_experiences_sharpen_and_hardship_dulls(self):
        from tools.Simulation import thinking_intellect
        predator = self.simulation._add_agent(encode_dna("predator", intellect=3), 5, 5)
        grazer = self.simulation._add_agent(encode_dna("grazer", intellect=3), 6, 5)
        self.assertAlmostEqual(predator.intelligence, 6 / 7)
        self.assertAlmostEqual(grazer.intelligence, 3 / 7)
        self.assertEqual(self.simulation._add_agent(encode_dna("predator", intellect=5), 7, 7).intelligence, 1.0)  # capped
        self.assertEqual((thinking_intellect(3, "predator"), thinking_intellect(5, "predator"), thinking_intellect(3, "grazer")),
                         (6, 7, 3))
        self.assertEqual((predator.brain.depth, predator.brain.width), (4, 48))  # its doubled intellect, 6
        before = grazer.mind["intellect"]
        self.simulation._experience(grazer, "discovery")
        self.assertGreater(grazer.mind["intellect"], before)
        before = grazer.mind["intellect"]
        for everyday in ("lesson", "foraged_meal"):  # no longer sharpen the mind
            self.simulation._experience(grazer, everyday)
        self.assertEqual(grazer.mind["intellect"], before)
        for hardship in ("starving", "wounded", "panicked"):
            self.simulation._experience(grazer, hardship)
            self.assertLess(grazer.mind["intellect"], before)
            before = grazer.mind["intellect"]

    def test_a_cleverer_brain_burns_more_food_a_predators_half_as_much_more_and_a_plants_none(self):
        from tools.Simulation import BRAIN_COST, PREDATOR_BRAIN_COST
        def burn(species, intellect):
            return self.simulation._add_agent(encode_dna(species, intellect=intellect), 5, 5).burn
        self.assertAlmostEqual(burn("grazer", 7) / burn("grazer", 0), 1 + BRAIN_COST)
        self.assertAlmostEqual(burn("omnivore", 7) / burn("omnivore", 0), 1 + BRAIN_COST)
        self.assertAlmostEqual(burn("predator", 7) / burn("predator", 0), 1 + BRAIN_COST * PREDATOR_BRAIN_COST)
        self.assertEqual(burn("plant", 7), burn("plant", 0))
        self.assertEqual((BRAIN_COST, PREDATOR_BRAIN_COST), (0.05, 0.5))

    @patch("tools.Simulation.FEEBLE_YOUTH", 1 / 30)  # this module turns infancy off
    def test_an_infants_brain_cost_grows_in_over_its_infancy(self):
        from tools.Simulation import BRAIN_COST
        bright = self.simulation._add_agent(encode_dna("grazer", intellect=7), 5, 5)
        bright.age = 0
        self.assertAlmostEqual(bright.burn_now(), bright.burn / (1 + BRAIN_COST))
        bright.age = bright.infancy / 2
        self.assertAlmostEqual(bright.burn_now(), bright.burn * (1 + BRAIN_COST / 2) / (1 + BRAIN_COST))
        bright.age = bright.infancy + 1
        self.assertEqual(bright.burn_now(), bright.burn)

    def test_a_word_given_and_broken_is_judged_by_one_who_held_it(self):
        import tools.Simulation as sim
        from tools.Brain import SENSES, WORD_KEPT_SENSE, WISH_BUILD, WISH_NEAR
        self.assertEqual(SENSES[-17:], ("word_kept", "fights_won", "gaze_danger", "gaze_food", "gaze_company", "gaze_things", "gazed_at",
                                        "cache_watched", "startle", "startle_east", "startle_south", "surge",
                                        "own_focus_danger", "own_focus_food", "own_focus_company", "own_focus_things", "focus_held"))
        self.assertEqual(WORD_KEPT_SENSE, len(SENSES) - 17)  # then gaze's five, cache_watched, the startle's three, the surge and its own focus's five
        self.assertTrue(sim.own_to_do(WISH_BUILD))
        self.assertFalse(sim.own_to_do(WISH_NEAR))  # asking another to come is no word of its own
        speaker = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        hearer = self.simulation._add_agent(encode_dna("grazer"), 6, 5)
        speaker.promise_wish, speaker.promise_turn = WISH_BUILD, self.simulation.turn - sim.PROMISE_TURNS  # never built: broken
        hearer.heard_promise_from, hearer.heard_promise_turn = speaker.identifier, speaker.promise_turn
        self.simulation._settle_promises()
        self.assertEqual(speaker.promise_state, 2)
        self.assertLess(speaker.word_kept, 0.5)
        self.assertEqual(hearer.heard_promise_from, -1)
        self.assertLess(sim.trust_in(hearer, speaker.identifier), 0.5)
        self.assertEqual(self.simulation.promise_tally[speaker.species], {"kept": 0, "broken": 1, "judged": 1})

    def test_the_raw_gear_test_claims_any_possession_and_senses_bare_facts(self):
        import tools.Simulation as sim
        from tools.Brain import GEAR_SENSES, SENSES
        self.assertEqual(SENSES[GEAR_SENSES:GEAR_SENSES + 5], ("my_weapon", "my_armour", "their_weapon", "their_armour", "their_hide"))
        owner = self.simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        owner.weapon = sim.BONE_AXE
        self.assertEqual(sim.Simulation._best_possession(owner), sim.WEAPON_POSSESSION)
        self.assertEqual(sim.GEAR_SENSE, 0)

    def test_a_brains_size_costs_by_its_neurons(self):
        from tools.Simulation import brain_size_cost
        import tools.Genome as genome
        plain = encode_dna("grazer", intellect=0)
        self.assertAlmostEqual(brain_size_cost(genome.with_brain_genes(plain, 1, 0)), 0.05 * 38 / 174)  # a layer at BRAIN_LAYER_COST
        self.assertAlmostEqual(brain_size_cost(genome.with_brain_genes(plain, 0, 1)), 5 / 174)

    def test_weak_grazers_cannot_strike_back(self):
        weak = self.simulation._add_agent(encode_dna("grazer", strength=5), 5, 5)
        strong = self.simulation._add_agent(encode_dna("grazer", strength=6), 9, 9)
        self.simulation._add_agent(encode_dna("predator"), 5, 6)
        self.simulation._add_agent(encode_dna("predator"), 9, 10)
        self.simulation._index_cells()
        weak.assailant, strong.assailant = self.simulation.agents[2].identifier, self.simulation.agents[3].identifier
        self.assertNotIn(ACTIONS.index("defend"), self.simulation._sense(weak)[1])
        self.assertIn(ACTIONS.index("defend"), self.simulation._sense(strong)[1])

    def test_a_predators_weapons_count_three_times_and_the_best_armed_kill_the_largest_grazer_in_three(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", size=7, armour=7), 5, 5)
        hunter = self.simulation._add_agent(encode_dna("predator", size=7, strength=7, weapons=7), 5, 6)
        omnivore = self.simulation._add_agent(encode_dna("omnivore", size=7, strength=7, weapons=7), 6, 5)
        self.assertGreater(self.simulation._damage(hunter, grazer), self.simulation._damage(omnivore, grazer))
        self.assertGreaterEqual(3 * self.simulation._damage(hunter, grazer), grazer.max_health)
        self.assertLess(2 * self.simulation._damage(hunter, grazer), grazer.max_health)

    def test_in_defence_grazers_bring_half_their_weapons_omnivores_three_quarters_and_predators_all(self):
        from tools.Simulation import GRAZER_FORCE, STRIKE_FORCE
        target = self.simulation._add_agent(encode_dna("grazer"), 1, 1)
        for i, (species, share) in enumerate((("grazer", 0.5), ("omnivore", 0.75), ("predator", 1.0))):
            animal = self.simulation._add_agent(encode_dna(species, weapons=7), 3 + i, 3)
            force = STRIKE_FORCE * (2 + 9 * animal.might) * (1 - 0.6 * target.toughness)
            armed = self.simulation._armed(animal)
            weak = GRAZER_FORCE if species == "grazer" else 1.0  # a grazer attacks at less than its full force
            self.assertAlmostEqual(self.simulation._damage(animal, target), weak * force * (1 + 0.75 * armed))
            self.assertAlmostEqual(self.simulation._damage(animal, target, defending=True), force * (1 + 0.75 * armed * share))

    def test_omnivore_weapons_count_three_quarters_and_grazer_weapons_half_a_predators(self):
        from tools.Simulation import PREDATOR_WEAPONS
        armed = {species: self.simulation._armed(self.simulation._add_agent(encode_dna(species, weapons=7), 5, 5 + i))
                 for i, species in enumerate(("predator", "omnivore", "grazer"))}
        self.assertAlmostEqual(armed["predator"], PREDATOR_WEAPONS)
        self.assertAlmostEqual(armed["omnivore"], 0.75 * PREDATOR_WEAPONS)
        self.assertAlmostEqual(armed["grazer"], 0.5 * PREDATOR_WEAPONS)

    def test_outside_foresight_learns_how_near_it_will_next_sense_a_hunter_prey_and_meat(self):
        from tools.Brain import OUTPUTS, OUTSIDE, OUTSIDE_SENSES, later_sound
        self.assertEqual(OUTPUTS[OUTSIDE:OUTSIDE + 3], ("foresee_threat", "foresee_prey", "foresee_carrion"))
        self.assertEqual(len(OUTPUTS[OUTSIDE:]), 21 + 12 + 21 + 2 + 2 + 18 + 10 + 3 + 7 + 1 + 7 + 4 + 4 + 4 + 2)  # then the twelve wishes, pointing, attention, pointing at one, volume and the self-model
        self.assertFalse(later_sound(OUTSIDE))
        self.assertTrue(later_sound(OUTSIDE - 1))
        grazer = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        self.simulation._index_cells()
        grazer.mind["intellect"] = 7.0
        grazer.last_senses = list(self.simulation._sense(grazer)[0])
        grazer.last_choice, grazer.last_call = ACTIONS.index("rest"), -1
        seen = self.simulation.turn % len(OUTSIDE_SENSES)
        now = list(grazer.last_senses)
        now[OUTSIDE_SENSES[seen]] = 1.0  # and now it senses one beside it
        before = grazer.brain.values(grazer.last_senses)[OUTSIDE + seen]
        self.simulation._foresee(grazer, [0.0] * 4, now)
        self.assertGreater(grazer.brain.values(grazer.last_senses)[OUTSIDE + seen], before)

    def test_echo_makes_the_sound_heard_before_a_surprise_readier_keeping_the_odds_of_silence_and_of_calling(self):
        import math
        from tools.Brain import ALERT_CALL, CALL_COUNT, FIRST_CALL, SILENT, call_output
        with patch.multiple("tools.Simulation", ECHO=1.0, CALL_TEMPERATURE=0.5):
            odds = {call_output(SILENT): 0.4, call_output(ALERT_CALL): 0.1,
                    **{call_output(FIRST_CALL + sound): 0.1 for sound in range(CALL_COUNT)}}
            echoed = simulation_module.echo_odds(odds, call_output(FIRST_CALL + 2), call_output(FIRST_CALL), call_output(FIRST_CALL + CALL_COUNT - 1))
        self.assertAlmostEqual(echoed[call_output(SILENT)], 0.4)
        self.assertAlmostEqual(echoed[call_output(ALERT_CALL)], 0.1)
        self.assertAlmostEqual(sum(echoed[call_output(FIRST_CALL + sound)] for sound in range(CALL_COUNT)), 0.5)
        self.assertAlmostEqual(echoed[call_output(FIRST_CALL + 2)] / echoed[call_output(FIRST_CALL)], math.exp(2.0))
        with patch.multiple("tools.Simulation", NAMING=1.0, ECHO=2.0):  # echo on, as it is off by default
            for index in range(12):
                self.simulation._add_agent(encode_dna("grazer", intellect=7, sight=7), 2 + index % 4, 2 + index // 4)
            self.simulation._add_agent(encode_dna("predator"), 6, 6)
            kept = False
            for _ in range(40):
                self.simulation._take_turn()
                kept = kept or any(row[0] > 0 for agent in self.simulation.living for row in agent.echo_of)
                if kept:
                    break
        self.assertTrue(kept)

    def test_intent_a_hearers_deeds_are_read_as_its_callers_wishes_name_them_and_callers_come_to_want_things(self):
        from tools.Brain import OUTPUTS, WISH, WISHES
        caller = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        hearer = self.simulation._add_agent(encode_dna("grazer"), 8, 5)
        for action, wish in (("go_west", "wish_near"), ("walk_east", "wish_away"), ("flee", "wish_flee"),
                             ("browse", "wish_eat"), ("offer", "wish_trade")):
            hearer.last_choice = ACTIONS.index(action)
            breed = 1 << WISHES.index("wish_breed") if action == "go_west" and hearer.can_breed else 0  # coming near a caller who would breed
            self.assertEqual(self.simulation.deeds_of(hearer, caller), (1 << WISHES.index(wish)) | breed)
        hearer.last_choice = ACTIONS.index("go_north")  # neither nearer nor further
        self.assertEqual(self.simulation.deeds_of(hearer, caller), 0)
        self.assertEqual(OUTPUTS[WISH], "wish_near")
        self.assertEqual(OUTPUTS[WISH + len(WISHES) - 1], "wish_build")
        with patch.multiple("tools.Simulation", INTENT=1.0, WISH_LEARNING=1.0):
            for index in range(12):
                self.simulation._add_agent(encode_dna("grazer", intellect=7, sight=7), 2 + index % 4, 2 + index // 4)
            self.simulation._add_agent(encode_dna("predator"), 6, 6)
            intended = False
            for _ in range(40):
                self.simulation._take_turn()
                for agent in self.simulation.living:
                    self.assertLess(agent.intent, len(WISHES))
                    if agent.intent >= 0:
                        intended = True
                        self.assertGreaterEqual(agent.call, FIRST_CALL)
        self.assertTrue(intended)

    def test_pointing_a_caller_points_at_an_outside_thing_and_its_hearers_read_the_finger(self):
        from tools.Brain import OUTPUTS, OUTSIDE_SENSES, OWN_CHOICE, POINT, SENSES
        self.assertEqual(OUTPUTS[POINT], "point_threat")
        self.assertEqual(OUTPUTS[OWN_CHOICE - 36], "point_comfort")
        self.assertEqual(OUTPUTS[OWN_CHOICE - 35:OWN_CHOICE - 31], ("attend", "ignore", "point_one", "point_self"))  # and pointing at one animal, or itself
        self.assertEqual(OUTPUTS[OWN_CHOICE - 1 - 13], "sixth_call_5")  # then a second word's sounds
        self.assertEqual(OUTPUTS[OWN_CHOICE - 4], "unit_concept_word")  # then a message's units
        self.assertEqual(OUTPUTS[OWN_CHOICE - 3:OWN_CHOICE], ("volume_whisper", "volume_speak", "volume_shout"))  # then its volume (see VOLUME)
        self.assertEqual(OUTPUTS[OWN_CHOICE:], (*(f"own_choice_{bit}" for bit in range(1, 8)), "foresee_surprise", *(f"other_choice_{bit}" for bit in range(1, 8)), "focus_danger", "focus_food", "focus_company", "focus_things", "schema_danger", "schema_food", "schema_company", "schema_things", "other_focus_danger", "other_focus_food", "other_focus_company", "other_focus_things", "hold_focus", "let_focus_go"))  # then the self-model (see SELF_FORESIGHT)
        self.assertEqual(len(OUTPUTS), POINT + len(OUTSIDE_SENSES) + 4 + 18 + 10 + 3 + 27 + 2)
        self.assertEqual(SENSES[SENSES.index("pointed"):SENSES.index("pointed") + 6], ("pointed", "pointed_closeness", "attending", "sees_pointing", "watched", "addressed"))
        dull = self.simulation._add_agent(encode_dna("grazer", sociability=1, intellect=1), 1, 1)
        keen = self.simulation._add_agent(encode_dna("grazer", sociability=7, intellect=7), 8, 8)
        self.assertGreater(Simulation.willing_to_learn(keen), Simulation.willing_to_learn(dull))
        self.assertGreaterEqual(Simulation.willing_to_learn(dull), 0.25)
        caller = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        caller.point, caller.point_turn, caller.prior_point, caller.prior_point_turn = 4, 10, 2, 9
        self.assertEqual((caller.pointed_at(10), caller.pointed_at(9), caller.pointed_at(8)), (4, 2, -1))
        caller.point, caller.prior_point = -1, -1
        with patch.multiple("tools.Simulation", POINTING=1.0, UNDERSTOOD=4.0):
            for index in range(12):
                self.simulation._add_agent(encode_dna("grazer", intellect=7, sight=7), 2 + index % 4, 2 + index // 4)
            self.simulation._add_agent(encode_dna("predator"), 6, 6)
            pointed = read = attended = False
            for _ in range(60):
                self.simulation._take_turn()
                for agent in self.simulation.living:
                    attended = attended or agent.attend_turn >= 0
                    self.assertLessEqual(agent.point, len(OUTSIDE_SENSES) + 1)  # a thing, one animal, or itself
                    if agent.point >= 0:
                        pointed = True
                        self.assertLessEqual(agent.point_turn, agent.call_turn)  # only a call points
                    if agent.pointed_turn >= 0:
                        read = True
                        self.assertLessEqual(agent.pointed_off, 1.0)
        self.assertTrue(pointed)
        self.assertTrue(attended)
        self.assertTrue(read)

    def test_a_call_carries_a_tag_every_hearer_reads_the_callers_colours_pitch_harshness_and_urgency(self):
        from tools.Brain import FIRST_CALL, VOICE_SENSES
        from tools.Genome import body_word, color_from_word, decode_voice
        caller = self.simulation._add_agent(encode_dna("grazer", size=7, aggression=7), 5, 5)
        listener = self.simulation._add_agent(encode_dna("grazer", size=3), 6, 5)
        self.simulation._index_cells()
        caller.call, caller.call_turn, caller.call_urgency = FIRST_CALL + 1, self.simulation.turn - 1, 0.7
        caller.hunger, caller.health = 0.0, caller.max_health
        senses = self.simulation._sense(listener)[0]
        tag = simulation_module.call_tag(caller, listener)
        for name, value in zip(VOICE_SENSES, tag):
            self.assertAlmostEqual(senses[SENSES.index(name)], value)
        self.assertAlmostEqual(tag[VOICE_SENSES.index("voice_urgency")], 0.7)
        self.assertAlmostEqual(tag[VOICE_SENSES.index("voice_harshness")], 0.5 * caller.feeling("aggression"))
        self.assertAlmostEqual(tag[VOICE_SENSES.index("voice_pitch")], 0.25 * decode_voice(caller.dna) / 7)
        self.assertAlmostEqual(simulation_module.call_tag(caller, caller)[0], 1.0)
        self.assertAlmostEqual(tag[VOICE_SENSES.index("voice_ring_red")], color_from_word(body_word(caller.dna))[0] / 255)
        caller.call_turn = self.simulation.turn - 5  # no call heard: no tag
        senses = self.simulation._sense(listener)[0]
        self.assertEqual([senses[SENSES.index(name)] for name in VOICE_SENSES], [0.0] * len(VOICE_SENSES))

    def test_speak_as_heard_a_caller_hears_its_own_call_as_a_listener_would_and_is_taught_how_much_nearer_it_comes(self):
        from tools.Brain import CALL_COUNT, FIRST_CALL, OUTPUTS, OUTSIDE, utterance_sense
        caller = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        self.simulation._index_cells()
        caller.last_senses = list(self.simulation._sense(caller)[0])
        caller.last_call, caller.last_sounds = FIRST_CALL + 2, [4, -1]
        caller.last_senses[SENSES.index("threat_closeness")] = 0.8
        caller.last_senses[SENSES.index("heard_call_1")] = 0.5  # a call it heard itself, not its own
        heard = simulation_module.Simulation.hearing_itself(caller)
        self.assertEqual(len(heard), 1 + CALL_COUNT + 1)  # nothing, each sound alone, its own of two sounds
        quiet, called = heard[0], heard[-1]
        self.assertEqual((quiet[SENSES.index("threat_closeness")], quiet[SENSES.index("heard_call_1")], quiet[utterance_sense(0, 2)]), (0.0, 0.0, 0.0))
        self.assertEqual(heard[1 + 3][SENSES.index("heard_call_4")], 1.0)  # a sound alone
        self.assertEqual(heard[1 + 3][utterance_sense(1, 4)], 0.0)
        self.assertEqual([called[SENSES.index(name)] for name in ("heard_call_3", "heard_call_5", "heard_call_3_kin", "threat_closeness")], [1.0, 1.0, 1.0, 0.0])
        self.assertEqual((called[utterance_sense(0, 2)], called[utterance_sense(1, 4)]), (1.0, 1.0))
        values = [[0.0] * len(OUTPUTS) for _ in heard]
        values[-1][OUTSIDE] = 0.8  # hearing its own call, it foresees the hunter it saw; nothing else does
        self.assertAlmostEqual(simulation_module.Simulation.understood(caller, values), 0.8 / len(simulation_module.OUTSIDE_SENSES))
        self.assertAlmostEqual(simulation_module.Simulation.understood_silence(caller, values), 0.0)
        values[1][OUTSIDE] = 0.8  # one sound alone foretells it too: silence now below the mean, its own call still above
        self.assertAlmostEqual(simulation_module.Simulation.understood_silence(caller, values), -0.8 / len(simulation_module.OUTSIDE_SENSES) / (1 + CALL_COUNT))
        self.assertAlmostEqual(simulation_module.Simulation.understood(caller, values), 0.8 / len(simulation_module.OUTSIDE_SENSES) * CALL_COUNT / (1 + CALL_COUNT))
        caller.call_whole = caller.habit_pull = 0.0  # silence, taught beside the call, takes its own
        caller.call_understood = simulation_module.Simulation.understood(caller, values)
        caller.silence_understood = simulation_module.Simulation.understood_silence(caller, values)
        self.assertAlmostEqual(simulation_module.Simulation._silence_target(caller, 0.0),
                               simulation_module.limited_value(simulation_module.SPEAK_AS_HEARD * caller.silence_understood))
        for option in range(len(values) - 1):
            values[option][OUTSIDE] = 0.8
        self.assertAlmostEqual(simulation_module.Simulation.understood(caller, values), 0.0)  # no better than any sound
        values[-1][OUTSIDE] = 0.0
        self.assertLess(simulation_module.Simulation.understood(caller, values), 0)
        caller.last_sounds = [-1, -1]  # a call of one sound is weighed as that sound alone
        self.assertEqual(len(simulation_module.Simulation.hearing_itself(caller)), 1 + CALL_COUNT)
        single = [[0.0] * len(OUTPUTS) for _ in range(1 + CALL_COUNT)]
        single[1 + 2][OUTSIDE] = 0.8
        self.assertAlmostEqual(simulation_module.Simulation.understood(caller, single), 0.8 / len(simulation_module.OUTSIDE_SENSES) * CALL_COUNT / (1 + CALL_COUNT))
        for _ in range(10):  # in a world, each that called and learns from it is taught so
            self.simulation._take_turn()

    def test_with_no_alerts_a_grazer_seeing_a_hunter_has_only_silence_and_the_five_calls(self):
        with patch("tools.Simulation.ALERTS", 0):
            lookout = self.simulation._add_agent(encode_dna("grazer", sight=7, trust=7), 2, 2)
            self.simulation._add_agent(lookout.dna, 4, 2)
            self.simulation._add_agent(encode_dna("predator", sight=7, trust=7), 2, 6)
            self.simulation._index_cells()
            situation = self.simulation._sense(lookout)[2]
            self.assertNotIn(ALERT_CALL, situation["calls"])

    @patch.multiple("tools.Simulation", NAMING=0.0)
    def test_without_naming_no_animal_itches_or_names_anything(self):
        for index in range(6):
            self.simulation._add_agent(encode_dna("grazer"), 2 + index, 2)
        self.simulation._add_agent(encode_dna("predator"), 5, 5)
        for _ in range(10):
            self.simulation._take_turn()
            for agent in self.simulation.living:
                self.assertEqual((agent.itch, agent.named), (0.0, -1))

    @patch.multiple("tools.Simulation", NAMING=1.0)
    def test_with_naming_a_herd_itches_to_tell_and_the_itch_is_kept_and_passes_when_relieved(self):
        from tools.WorldFile import world_bytes, world_from_bytes
        for index in range(8):
            self.simulation._add_agent(encode_dna("grazer", intellect=7, sight=7), 2 + index % 4, 2 + index // 4)
        self.simulation._add_agent(encode_dna("predator"), 5, 6)
        most = 0.0
        for _ in range(30):  # long enough for some to be calm in their herd, neither panicked nor resting spent
            self.simulation._take_turn()
            for agent in self.simulation.living:
                self.assertTrue(0.0 <= agent.itch <= 1.0)
                if agent.named >= 0:
                    self.assertLess(agent.named, len(simulation_module.OUTSIDE_SENSES))  # the thing that most surprised it
                self.assertTrue(0.0 <= agent.outside_surprise <= 1.0)
                if agent.species == "grazer":
                    most = max(most, agent.itch)
        self.assertGreater(most, 0.0)
        agent = self.simulation.living[0]
        agent.itch, agent.named, agent.named_turn = 0.75, 1, 42
        again = world_from_bytes(world_bytes(self.simulation)).find_agent(agent.identifier)
        self.assertEqual((again.itch, again.named, again.named_turn), (0.75, 1, 42))
        agent.relieved = True
        self.simulation._settled_call(agent)
        self.assertEqual((agent.itch, agent.relieved), (0.0, False))
    def test_without_cues_an_animals_calls_are_its_brains_alone(self):
        for index in range(6):
            self.simulation._add_agent(encode_dna("grazer"), 2 + index, 2)
        for _ in range(10):
            self.simulation._take_turn()
        for agent in self.simulation.living:
            self.assertEqual(agent.call_kind, 0)

    @patch.multiple("tools.Simulation", CUES=1, CUE_URGE=1.0, CUE_COPY=0.0)
    def test_with_cues_the_dullest_voice_their_cue_by_instinct_and_the_struck_cry_out(self):
        for index in range(6):
            self.simulation._add_agent(encode_dna("grazer", intellect=0), 2 + index, 2)
        instinct = cries = 0
        for turn in range(10):
            if turn == 5:
                self.simulation.living[0].struck_turn = self.simulation.turn
            self.simulation._take_turn()
            for agent in self.simulation.living:
                if agent.call_kind == 2:
                    instinct += 1
                    self.assertEqual(agent.call, simulation_module.agent_cue(agent, agent.last_choice))
                elif agent.call_kind == 1:
                    cries += 1
                    self.assertEqual(agent.call, simulation_module.cue_cry(agent))
                self.assertNotEqual(agent.call_kind, 3)  # none chooses
        self.assertGreater(instinct, 0)
        self.assertGreater(cries, 0)
        with patch("tools.Simulation.CUE_URGE", 0.0):  # by instinct, with no urge, silent
            self.simulation._take_turn()
            for agent in self.simulation.living:
                if agent.call_kind == 2:
                    self.assertEqual(agent.call, SILENT)

    @patch.multiple("tools.Simulation", CUES=1, CUE_COPY=1.0)
    def test_with_cues_cues_are_taken_on_from_others_and_kept_with_the_world(self):
        from tools.WorldFile import world_bytes, world_from_bytes
        for index in range(8):
            self.simulation._add_agent(encode_dna("grazer", intellect=7, sight=7), 2 + index % 4, 2 + index // 4)
        taken = False
        for _ in range(30):
            self.simulation._take_turn()
            taken = taken or any(cue >= 0 for agent in self.simulation.living for cue in agent.cues)
            if taken:
                break
        self.assertTrue(taken)
        agent = self.simulation.living[0]
        agent.cues[ACTIONS.index("eat")], agent.cry = FIRST_CALL + 2, FIRST_CALL + 3
        again = world_from_bytes(world_bytes(self.simulation)).find_agent(agent.identifier)
        self.assertEqual((again.cues, again.cry), (agent.cues, FIRST_CALL + 3))
        self.assertEqual(simulation_module.agent_cue(again, ACTIONS.index("eat")), FIRST_CALL + 2)

    @patch("tools.Simulation.ALERTS", 1)
    def test_a_grazer_alerts_its_herd_to_a_hunter_and_a_hunter_its_pack_to_a_kill(self):
        lookout = self.simulation._add_agent(encode_dna("grazer", sight=7, trust=7), 2, 2)
        herd_mate = self.simulation._add_agent(lookout.dna, 4, 2)
        hunter = self.simulation._add_agent(encode_dna("predator", sight=7, trust=7), 2, 6)
        pack_mate = self.simulation._add_agent(hunter.dna, 4, 6)
        self.simulation._index_cells()
        options, situation = self.simulation._sense(lookout)[1:]
        self.assertNotIn("alert", ACTIONS)  # a call now, made alongside an action
        self.assertIn(ALERT_CALL, situation["calls"])
        lookout.call, lookout.call_turn = ALERT_CALL, self.simulation.turn
        self.simulation._act(lookout, "rest", situation)
        self.assertEqual((lookout.last_action, herd_mate.alarm), ("rested", hunter.identifier))
        self.assertIn(ACTIONS.index("flee"), self.simulation._sense(herd_mate)[1])  # alarmed, it may flee from afar

        kill = self.simulation._add_agent(encode_dna("grazer"), 0, 9)
        kill.health = 0
        self.simulation._die(kill, "killed")
        self.simulation._index_cells()
        options, situation = self.simulation._sense(hunter)[1:]
        self.assertIn(ALERT_CALL, situation["calls"])
        hunter.call, hunter.call_turn = ALERT_CALL, self.simulation.turn
        self.simulation._act(hunter, "rest", situation)
        self.assertEqual(pack_mate.kill_alert, (0, 9))
        senses, options, situation = self.simulation._sense(pack_mate)
        self.assertIn(ACTIONS.index("feast"), options)
        self.assertIs(situation["kill"], kill)
        self.assertEqual(senses[SENSES.index("kill_alert")], 1.0)  # and it knows it was told
        self.assertEqual(self.simulation._sense(herd_mate)[0][SENSES.index("kill_alert")], 0.0)

    @patch("tools.Simulation.FOOD_NEEDED", 3.0)  # food limiting breeding, as it may be set to
    @patch("tools.Simulation.PREY_PER_PREDATOR", 0.0)  # the prey at home aside
    def test_predators_breed_whatever_the_food_about_them_but_grazers_need_it(self):
        for species in ("predator", "grazer"):
            simulation = Simulation(width=12, height=12, population=0, seed=3)
            simulation.grass.clear()
            simulation.grass_regrowth = 0  # no food of any kind about them
            first = simulation._add_agent(encode_dna(species), 4, 4)
            simulation._add_agent(first.dna, 4, 5)
            simulation._index_cells()
            offered = ACTIONS.index("breed") in simulation._sense(first)[1]
            self.assertEqual(offered, species == "predator", species)

    @patch("tools.Simulation.GRAZER_BREEDING_COST", 1.0)  # a grazer's full cost, as these figures assume
    def test_a_ready_predator_seeks_a_mate_beyond_its_sight_and_hunters_breed_cheaply(self):
        seeker = self.simulation._add_agent(encode_dna("predator", sight=0), 2, 2)  # sees two cells
        mate = self.simulation._add_agent(seeker.dna, 2, 6)  # four away: twice its sight
        grazer = self.simulation._add_agent(encode_dna("grazer", sight=0), 9, 2)
        self.simulation._add_agent(grazer.dna, 9, 6)
        self.simulation._index_cells()
        self.assertIs(self.simulation._sense(seeker)[2]["suitor"], mate)
        self.assertIsNone(self.simulation._sense(grazer)[2]["suitor"])  # only predators
        self.assertAlmostEqual(seeker.breeding_cost, 0.5 * (25 - 15 * seeker.physique("fertility")))
        self.assertAlmostEqual(grazer.breeding_cost, 25 - 15 * grazer.physique("fertility"))

    def test_each_death_records_its_cause_and_any_killer(self):
        from display.ColourGraph import death_text
        hunter = self.simulation._add_agent(encode_dna("predator", size=7, strength=7), 4, 4)
        prey = self.simulation._add_agent(encode_dna("grazer", weapons=0), 4, 5)
        starved = self.simulation._add_agent(encode_dna("grazer"), 9, 9)
        self.simulation._index_cells()
        prey.health = 0.1
        self.simulation._attack(hunter, prey, "hunting")
        self.assertEqual(self.simulation.death_records[prey.identifier],
                         Death("killed", "grazer", self.simulation.turn, hunter.identifier, "predator", "hunting", age_days=0))
        starved.hunger = 100.5
        self.simulation._die(starved, "starved")
        self.assertEqual(self.simulation.death_records[starved.identifier], Death("starved", "grazer", self.simulation.turn, age_days=starved.age // DAY_LENGTH))
        self.assertEqual(death_text(self.simulation, prey.identifier),
                         f"died: killed by #{hunter.identifier:03d} predator, hunting")
        self.assertEqual(death_text(self.simulation, starved.identifier), "died: starved")

        spiny = self.simulation._add_agent(encode_dna("grazer", weapons=7, size=7), 7, 2)
        reckless = self.simulation._add_agent(encode_dna("predator"), 7, 3)
        self.simulation._index_cells()
        reckless.health = 0.1
        self.simulation._attack(reckless, spiny)
        self.assertEqual(self.simulation.death_records[reckless.identifier][3:6], (spiny.identifier, "grazer", "spines"))

        defender = self.simulation._add_agent(encode_dna("grazer", weapons=7, size=7, strength=7), 2, 8)
        assailant = self.simulation._add_agent(encode_dna("omnivore"), 2, 9)
        plant = self.simulation._add_agent(encode_dna("plant", size=0), 9, 2)
        browser = self.simulation._add_agent(encode_dna("grazer"), 9, 3)
        self.simulation._index_cells()
        assailant.health = 0.1
        self.simulation._defend(defender, assailant)
        self.assertEqual(self.simulation.death_records[assailant.identifier].activity, "defending")
        plant.health = 0.1
        self.simulation._uproot(browser, plant)  # picking fruit kills no plant; uprooting may
        self.assertEqual(self.simulation.death_records[plant.identifier][3:6], (browser.identifier, "grazer", "uprooting"))

    def test_a_partner_two_cells_away_is_close_enough_to_breed_with(self):
        first = self.simulation._add_agent(encode_dna("predator"), 4, 4)
        second = self.simulation._add_agent(first.dna, 4, 6)
        far = self.simulation._add_agent(first.dna, 8, 8)
        self.simulation._index_cells()
        self.assertIs(self.simulation._sense(first)[2]["mate"], second)
        self.assertIsNone(self.simulation._sense(far)[2]["mate"])

    def test_a_hunter_senses_whether_its_prey_carries_young(self):
        hunter = self.simulation._add_agent(encode_dna("predator", sight=7), 2, 2)
        prey = self.simulation._add_agent(encode_dna("grazer"), 2, 5)
        self.simulation._index_cells()
        self.assertEqual(self.simulation._sense(hunter)[0][SENSES.index("prey_pregnant")], 0.0)
        prey.womb = [(prey.dna, None, None, 0.0, 1, -1)]  # carrying young
        self.assertEqual(self.simulation._sense(hunter)[0][SENSES.index("prey_pregnant")], 1.0)

    def test_a_predator_takes_an_omnivore_for_prey_only_if_it_would_win(self):
        weak = self.simulation._add_agent(encode_dna("predator", size=0, strength=0, weapons=0, armour=0), 5, 5)
        strong = self.simulation._add_agent(encode_dna("predator", size=7, strength=7, weapons=7, armour=7), 6, 5)
        omnivore = self.simulation._add_agent(encode_dna("omnivore", size=5, strength=5, weapons=5, armour=5), 5, 6)
        grazer = self.simulation._add_agent(encode_dna("grazer", size=7, strength=7, armour=7), 6, 6)
        for hunter in (weak, strong):
            hunter.hunts_grazers, hunter.hunts_omnivores = self.simulation._prey_switching(hunter)
        self.assertFalse(Simulation._is_prey(weak, omnivore))  # it would lose
        self.assertTrue(Simulation._is_prey(strong, omnivore))
        self.assertTrue(Simulation._is_prey(weak, grazer))  # grazers are always prey

    def test_predators_enjoy_feasting_and_blows_they_survive(self):
        hunter = self.simulation._add_agent(encode_dna("predator", aggression=0, empathy=0), 5, 6)
        prey = self.simulation._add_agent(encode_dna("grazer", weapons=0, size=7, armour=7), 5, 5)
        self.simulation._index_cells()
        hunter.reward = 0
        self.simulation._attack(hunter, prey)
        self.assertTrue(prey.alive)
        self.assertAlmostEqual(hunter.reward, ATTACK_JOY)  # no joy of fighting at no aggression: just the blow survived
        prey.health = 0
        self.simulation._die(prey, "killed")
        hunter.reward, hunter.hunger = 0, 50
        self.simulation._feast(hunter, prey)
        self.assertEqual(hunter.last_action, "feasted")
        from tools.Simulation import SATED_JOY
        self.assertAlmostEqual(hunter.reward, FEAST_JOY + SATED_JOY * 50 / 100)  # and its hunger, all eased

    def test_any_easing_of_hunger_pleases_by_how_much_is_eased(self):
        from tools.Simulation import SATED_JOY
        grazer = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        grazer.reward, grazer.hunger = 0, 30
        grazer.relieve(20)
        self.assertAlmostEqual(grazer.reward, SATED_JOY * 0.2)
        grazer.relieve(50)  # only the 10 left to ease
        self.assertEqual(grazer.hunger, 0)
        self.assertAlmostEqual(grazer.reward, SATED_JOY * 0.3)

    def test_predators_breed_with_their_kind(self):
        dna = encode_dna("predator", tolerance=0)
        first = self.simulation._add_agent(dna, 1, 1)
        kin = self.simulation._add_agent(dna ^ (0xFF << 56), 2, 2)  # 25% apart: still its kind
        stranger = self.simulation._add_agent(dna ^ (0xFFFF << 48), 3, 3)  # 50% apart
        self.assertTrue(Simulation._willing(first, kin))
        self.assertFalse(Simulation._willing(first, stranger))

    def test_predators_always_hunt_grazers_and_omnivores(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        simulation.grass.clear()
        predator = simulation._add_agent(encode_dna("predator"), 15, 15)
        for x in range(10, 15):  # all within six steps
            simulation._add_agent(encode_dna("omnivore"), x, 14)
        grazer = simulation._add_agent(encode_dna("grazer"), 16, 15)
        simulation._index_cells()
        self.assertEqual(simulation._prey_switching(predator), (True, True))  # however few grazers are near
        simulation._sense(predator)
        self.assertTrue(simulation._is_prey(predator, grazer))
        rival = simulation._add_agent(encode_dna("predator") ^ (0xFFFF << 48), 14, 15)
        self.assertFalse(simulation._is_prey(predator, rival))  # other kinds only when hungry
        predator.hunger = 95
        self.assertTrue(simulation._is_prey(predator, rival))

    def test_a_blow_that_exhausts_the_striker_leaves_it_starving_and_its_body_rots_once_it_dies(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", size=7, strength=7, weapons=7), 5, 5)
        predator = self.simulation._add_agent(encode_dna("predator", size=7), 5, 6)
        self.simulation._index_cells()
        grazer.hunger = 99.9
        self.simulation._defend(grazer, predator)
        self.assertTrue(grazer.alive)  # past full hunger, but alive: starving wears its health away
        grazer.health = 0.05 * grazer.max_health
        with patch.object(Simulation, "_think_all"), patch.object(Simulation, "_dies_of_age", return_value=False):
            self.simulation._take_turn()
        self.assertFalse(grazer.alive)
        self.assertEqual(grazer.died_turn, self.simulation.turn)
        self.assertIn(grazer.last_action, ("starved", "overheated", "froze"))  # starving, or out of its temperature too
        for _ in range(EIGHT_TURN_DAYS["CORPSE_TURNS"]):
            self.simulation._take_turn()
        self.assertNotIn(grazer, self.simulation.agents)  # it decayed and was cleared away

    @patch("tools.Simulation.BIOME_GROUPS", 0)  # the population alone: a world small enough to run quickly
    def test_no_body_is_left_without_a_recorded_death(self):
        # Every turn, and with rules that make moving, striking and seeding costly enough to starve.
        harsh = {"GO_EFFORT": 2.0, "STRIKE_EFFORT": 2.0, "SEED_COST": 100, "SEED_HUNGER": 100}
        for rules in ({}, harsh):
            with patch.dict(simulation_module.__dict__, rules):
                for seed in (1, 2):
                    simulation = Simulation(width=30, height=30, population=60, seed=seed)
                    for _ in range(60):
                        simulation.advance()
                        ghosts = [agent for agent in simulation.agents if not agent.alive and agent.died_turn is None]
                        self.assertEqual(ghosts, [], f"seed {seed}, turn {simulation.turn}, rules {rules}")
                        if simulation.ended:
                            break

    def test_a_move_leaves_a_trail_of_the_cells_it_passed_through_that_lasts_the_turn(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        grazer = simulation._add_agent(encode_dna("grazer", speed=7), 10, 10)  # six cells a step
        simulation._index_cells()
        simulation._move(grazer, 16, 10)
        self.assertEqual(grazer.trail, [(10, 10), (11, 10), (12, 10), (13, 10), (14, 10), (15, 10)])
        simulation._move(grazer, 17, 11)
        self.assertEqual(grazer.trail[-1], (16, 10))
        grazer.trail.clear()
        simulation._move(grazer, 1, 11)  # the short way round, east across the edge
        self.assertEqual(grazer.trail, [(x % 30, 11) for x in range(17, 31)])
        copied = grazer.copy()
        simulation.advance()  # a new turn forgets the last one's way
        self.assertNotIn((17, 11), grazer.trail)
        self.assertEqual(copied.trail[0], (17, 11))  # though a copy, as history holds, keeps its own

    def test_starving_is_recorded_and_its_body_handled_however_it_comes(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        grazer = simulation._add_agent(encode_dna("grazer", intellect=7, empathy=7), 10, 10)
        herd_mate = simulation._add_agent(grazer.dna, 11, 10)
        simulation._index_cells()
        simulation._think(grazer)  # a decision to learn from
        herd_mate.x, herd_mate.y = grazer.x + 1, grazer.y  # still alongside, wherever that took it
        simulation._index_cells()
        grazer.hunger = 100.5  # starving, with a turn of health left
        grazer.health = 0.05 * grazer.max_health
        before = grazer.brain.copy()
        deaths = simulation.deaths
        simulation.advance()
        self.assertEqual((grazer.last_action, grazer.died_turn, simulation.deaths), ("starved", 1, deaths + 1))
        self.assertEqual(grazer.meat, 0)  # a starved body leaves nothing to eat
        self.assertIsNone(grazer.brain)
        self.assertNotEqual(before, herd_mate.brain)
        self.assertGreater(herd_mate.seen_failure, 0)  # a slow death, but a famine: its herd learns from it (Famine lesson)

        plant = simulation._add_agent(encode_dna("plant", fertility=7), 20, 20)
        plant.hunger = 30
        simulation._index_cells()
        with patch("tools.Simulation.SEED_COST", 100), patch.object(simulation.random, "random", return_value=0.0):
            simulation._seed(plant)
        self.assertEqual((plant.last_action, plant.died_turn), ("seeded", None))  # starving, not dead

    def test_striking_burns_food_by_the_damage_dealt(self):
        target = self.simulation._add_agent(encode_dna("grazer", size=7), 5, 5)
        weak = self.simulation._add_agent(encode_dna("predator"), 5, 6)
        brute = self.simulation._add_agent(encode_dna("predator", strength=7, weapons=7), 6, 5)
        for attacker in (weak, brute):
            attacker.hunger = 50
            damage = self.simulation._damage(attacker, target)
            self.simulation._attack(attacker, target)
            self.assertAlmostEqual(attacker.hunger, max(0, 50 - 5 / 0.5) + 0.2 * damage / 0.5)
        self.assertGreater(brute.hunger, weak.hunger)

    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)  # the full litter, whatever energy is given
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    def test_the_mother_carries_her_young_for_a_gestation_set_by_her_size_then_gives_birth(self):
        self.assertEqual([gestation(size) for size in (0, 1, 4, 7)], [10, 16, 33, 50])
        with patch("tools.Simulation.CLIMATE_DAMAGE", 0):
            simulation = Simulation(width=30, height=30, population=0, seed=3, body_mutation=0)  # the young the size of their parents
            lay_plenty_of_grass(simulation)
            dna = encode_dna("grazer", fertility=7, litter=7)  # the smallest: ten turns, and twelve young
            first, second = simulation._add_agent(dna, 15, 15), simulation._add_agent(dna, 15, 16)
            simulation._index_cells()
            simulation._breed(first, second)
            self.assertEqual((len(first.womb), first.due_turn, len(simulation.agents)), (12, 10, 2))
            self.assertEqual(second.womb, [])  # the parent that chose to breed carries them
            self.assertFalse(first.can_breed)
            with patch.object(Simulation, "_think_all"):
                for _ in range(9):
                    first.hunger = second.hunger = 0
                    simulation._take_turn()
                self.assertEqual(len(simulation.agents), 2)
                simulation._take_turn()
            young = simulation.agents[2:]
            self.assertEqual((len(young), first.womb, first.due_turn), (12, [], None))
            self.assertEqual({child.generation for child in young}, {1})
            reach = [max(abs(child.x - first.x), abs(child.y - first.y)) for child in young]
            self.assertTrue(all(cells <= BIRTH_REACH for cells in reach))
            self.assertEqual(reach.count(0), 9)  # her own square first: nine more of the smallest fit beside her
            self.assertEqual(simulation._population, 14)

    def test_young_die_with_the_mother_carrying_them(self):
        dna = encode_dna("grazer", fertility=7, litter=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        self.simulation._breed(first, second)
        self.assertTrue(first.womb)
        self.simulation._die(first, "killed")
        self.assertEqual((first.womb, first.due_turn), ([], None))
        self.assertEqual(len(self.simulation.agents), 2)

    @patch("tools.Simulation.BIRTH_REACH", 1)
    @patch("tools.Simulation.CELL_SPACE", 1)  # a square holds one of the smallest
    def test_a_mother_hemmed_in_bears_only_the_young_there_is_room_for(self):
        dna = encode_dna("grazer", fertility=7, litter=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        for x, y in ((4, 5), (6, 5), (4, 4), (6, 4), (4, 6), (6, 6)):
            self.simulation._add_agent(encode_dna("plant"), x, y)
        self.simulation._index_cells()

        deliver(self.simulation, first, second, litter=None)

        self.assertEqual([(agent.x, agent.y) for agent in self.simulation.agents[8:]], [(5, 4)])
        self.assertEqual(first.womb, [])  # the rest are lost

    def test_large_bodies_outlive_small_ones_plant_or_animal(self):
        large = self.simulation._add_agent(encode_dna("grazer", size=7), 2, 2)
        small = self.simulation._add_agent(encode_dna("predator", size=0), 3, 3)
        plants = [self.simulation._add_agent(encode_dna("plant", size=size), 1, 1) for size in (0, 7)]

        self.assertEqual([plant.lifespan for plant in plants], [small.lifespan, large.lifespan])
        self.assertGreater(large.lifespan, small.lifespan)
        self.assertEqual((large.lifespan, small.lifespan), (30 * 360, 3 * 360))  # thirty years and three
        # five years halfway between the smallest and largest bodies, rising steadily either side
        below, above = (self.simulation._add_agent(encode_dna("grazer", size=size), 2, 2) for size in (3, 4))
        self.assertAlmostEqual(below.lifespan, (3 + 12 * 6 / 7) * 360)
        self.assertAlmostEqual(above.lifespan, (15 + 15 * 1 / 7) * 360)

    def test_small_bodies_run_fast_and_short_lives_large_ones_slow_and_long(self):
        small = self.simulation._add_agent(encode_dna("grazer", size=0), 1, 1)
        large = self.simulation._add_agent(encode_dna("grazer", size=7), 2, 2)

        self.assertAlmostEqual(small.metabolism, 1.6)
        self.assertAlmostEqual(large.metabolism, 0.6)
        self.assertGreater(small.burn / small.metabolism, 0)
        from tools.Simulation import SIZE_HUNGER
        self.assertAlmostEqual(small.burn / large.burn, 1.6 / (0.6 * (1 + SIZE_HUNGER)))  # same build: the faster metabolism, against the larger body's hunger
        self.assertLess(small.lifespan, large.lifespan)

    def test_food_needs_grow_with_size_offset_by_metabolism(self):
        small = self.simulation._add_agent(encode_dna("grazer", size=0), 1, 1)
        large = self.simulation._add_agent(encode_dna("grazer", size=7), 2, 2)
        for animal in (small, large):
            animal.hunger = 80
            animal.nourish(20)

        self.assertEqual((small.hunger, large.hunger), (40, 70))  # a meal fills a small stomach more
        food_per_turn = [animal.burn * animal.stomach for animal in (small, large)]
        self.assertGreater(food_per_turn[1], food_per_turn[0])  # but a large body eats more each turn
        self.assertLess(food_per_turn[1], 4 * food_per_turn[0])  # if less than its size alone would ask

    def test_faster_metabolisms_heal_faster(self):
        small = self.simulation._add_agent(encode_dna("grazer", size=0), 1, 1)
        large = self.simulation._add_agent(encode_dna("grazer", size=7), 2, 2)
        for animal in (small, large):
            animal.health = animal.max_health / 2
            animal.heal(0.1)

        self.assertAlmostEqual(small.health - small.max_health / 2, small.max_health * 0.16)
        self.assertAlmostEqual(large.health - large.max_health / 2, large.max_health * 0.06)

    def test_size_strongly_raises_strength_and_armour(self):
        target = self.simulation._add_agent(encode_dna("grazer"), 1, 1)
        small_brute = self.simulation._add_agent(encode_dna("predator", strength=7), 2, 2)
        large_weakling = self.simulation._add_agent(encode_dna("predator", size=7), 3, 3)
        small_shell = self.simulation._add_agent(encode_dna("grazer", armour=7), 4, 4)
        large_bare = self.simulation._add_agent(encode_dna("grazer", size=7), 5, 5)

        self.assertEqual(self.simulation._damage(large_weakling, target),
                         self.simulation._damage(small_brute, target))
        self.assertEqual(self.simulation._damage(target, large_bare), self.simulation._damage(target, small_shell))
        self.assertLess(self.simulation._damage(target, large_bare), self.simulation._damage(target, target))

    def test_young_are_fed_in_absolute_energy_shared_by_stomach_size(self):
        large = [self.simulation._add_agent(encode_dna("grazer", size=7), 5, y) for y in (5, 6)]
        small = [self.simulation._add_agent(encode_dna("grazer", size=0), 1, y) for y in (1, 2)]
        mixed = [self.simulation._add_agent(encode_dna("grazer", size=7, sight=1), 9, 9),
                 self.simulation._add_agent(encode_dna("grazer", size=0, sight=1), 9, 10)]
        for animal in large + small + mixed:
            animal.hunger = 0
        self.simulation._index_cells()

        young = []
        for parents in (large, small, mixed):
            deliver(self.simulation, *parents)
            young.append(self.simulation.agents[-1])

        cost = large[0].breeding_cost
        # each parent gives a share of its own stomach, refilling the young's stomach (which may
        # differ, as genes mutate): a large parent gives four times what a small one does
        for child, parents in zip(young, (large, small, mixed)):
            given = cost * sum(parent.stomach for parent in parents)
            self.assertAlmostEqual(child.hunger, max(0.0, 100 - given / child.stomach))
        self.assertAlmostEqual(large[0].stomach, 4 * small[0].stomach)

    def test_old_age_comes_only_late_in_life(self):
        animal = self.simulation._add_agent(encode_dna("grazer", size=0), 1, 1)

        with patch.object(self.simulation.random, "random", return_value=0.0):
            animal.age = int(0.7 * animal.lifespan)
            self.assertFalse(self.simulation._dies_of_age(animal))
            animal.age += 1
            self.assertTrue(self.simulation._dies_of_age(animal))
        with patch.object(self.simulation.random, "random", return_value=0.01):  # the chance each turn rises with age
            animal.age = int(animal.lifespan)
            self.assertFalse(self.simulation._dies_of_age(animal))
            animal.age = int(1.6 * animal.lifespan)
            self.assertTrue(self.simulation._dies_of_age(animal))

    def test_about_half_live_to_their_lifespan(self):
        simulation = Simulation(width=12, height=12, population=0, seed=8)
        animal = simulation._add_agent(encode_dna("grazer", size=0), 1, 1)
        survivors = 0
        for _ in range(400):
            alive = True
            for age in range(int(0.7 * animal.lifespan), int(animal.lifespan)):
                animal.age = age
                if simulation._dies_of_age(animal):
                    alive = False
                    break
            survivors += alive

        self.assertAlmostEqual(survivors / 400, 0.5, delta=0.08)

    def test_a_very_old_bitzkey_dies_of_old_age(self):
        animal = self.simulation._add_agent(encode_dna("grazer", size=0), 5, 5)
        animal.age = 100 * int(animal.lifespan)  # certain death

        self.simulation._take_turn()
        self.assertEqual((animal.alive, animal.last_action, animal.brain), (False, "old age", None))

        self.simulation._take_turn()  # and it stays dead
        self.assertEqual(animal.last_action, "old age")

    def test_grazers_dont_scavenge(self):
        corpse = self.simulation._add_agent(encode_dna("grazer", size=7), 5, 5)
        corpse.health = 0
        self.simulation._die(corpse, "wounded")
        corpse.died_turn = -2
        grazer = self.simulation._add_agent(encode_dna("grazer", carrion=7, sight=4), 5, 6)
        self.simulation._index_cells()
        senses, options, _ = self.simulation._sense(grazer)
        self.assertNotIn(ACTIONS.index("scavenge"), options)
        self.assertEqual(senses[SENSES.index("carrion_closeness")], 0.0)

    def test_a_body_is_a_fresh_kill_through_its_death_turn_and_three_more_then_carrion(self):
        corpse = self.simulation._add_agent(encode_dna("grazer", size=7), 5, 5)
        corpse.health = 0
        corpse.hunger = 50
        self.simulation._die(corpse, "wounded")
        predator = self.simulation._add_agent(encode_dna("predator", sight=4), 5, 8)
        self.simulation._index_cells()
        self.assertEqual((self.simulation._nearest_kill(predator, 7), self.simulation._nearest_carrion(predator, 7)),
                         (corpse, None))
        self.simulation.turn = 3
        self.simulation._index_cells()
        self.assertIs(self.simulation._nearest_kill(predator, 7), corpse)
        self.simulation.turn = 4
        self.simulation._index_cells()
        self.assertEqual((self.simulation._nearest_kill(predator, 7), self.simulation._nearest_carrion(predator, 7)),
                         (None, corpse))

    @patch("tools.Simulation.KILL_MEAL", 25)  # a meal small enough to measure, short of filling it
    def test_a_hunter_eats_a_fresh_kill_whole_for_three_times_the_kill_meal(self):
        corpse = self.simulation._add_agent(encode_dna("grazer", size=0), 5, 5)
        corpse.health = 0
        self.simulation._die(corpse, "killed")
        predator = self.simulation._add_agent(encode_dna("predator", size=7, sight=4), 5, 8)
        predator.hunger = 90
        self.simulation._index_cells()
        senses, options, situation = self.simulation._sense(predator)
        self.assertIn(ACTIONS.index("feast"), options)
        self.assertGreater(senses[SENSES.index("kill_closeness")], 0)
        while predator.last_action != "feasted":
            self.simulation._act(predator, "feast", situation)
        self.assertAlmostEqual(predator.hunger, 90 - 3 * 25 / predator.stomach)  # the kill meal of the smallest prey
        self.assertEqual((corpse.meat, self.simulation._nearest_kill(predator, 7)), (0.0, None))
        self.simulation._take_turn()
        self.assertNotIn(corpse, self.simulation.agents)  # the body is gone

    def test_only_hunters_feast_and_only_on_what_they_live_on(self):
        for species, eaten in (("grazer", "grazer"), ("omnivore", "predator"), ("predator", "plant")):
            simulation = Simulation(width=12, height=12, population=0, seed=3)
            corpse = simulation._add_agent(encode_dna(eaten), 5, 5)
            corpse.health = 0
            simulation._die(corpse, "killed")
            eater = simulation._add_agent(encode_dna(species, sight=4), 5, 6)
            simulation._index_cells()
            senses, options, _ = simulation._sense(eater)
            self.assertNotIn(ACTIONS.index("feast"), options, f"{species} eating a {eaten}")
            self.assertEqual(senses[SENSES.index("kill_closeness")], 0.0)

    def test_the_top_and_bottom_of_the_map_are_barriers_but_east_and_west_wrap(self):
        simulation = Simulation(width=20, height=20, population=0, seed=2)
        top = simulation._add_agent(encode_dna("grazer", speed=7), 0, 0)
        bottom = simulation._add_agent(encode_dna("predator", speed=7), 19, 19)
        simulation._index_cells()
        for heading in ("go_north", "go_west", "go_south", "go_east") * 50:
            simulation._act(top, heading, {})
            simulation._act(bottom, heading, {})
            self.assertTrue(0 <= top.y < 20 and 0 <= bottom.y < 20 and 0 <= top.x < 20 and 0 <= bottom.x < 20)
        top.x, top.y, bottom.x, bottom.y = 0, 0, 19, 19
        simulation._index_cells()
        self.assertEqual(simulation._within(-1), 0)
        self.assertEqual(simulation._within(20), 19)
        slow = simulation._add_agent(encode_dna("predator", speed=0), 0, 0)  # a cell a step
        hunter = simulation._add_agent(encode_dna("predator"), 1, 1)
        simulation._move_away(slow, hunter)  # it flees up and west: stopped at the top, it wraps round the west
        self.assertEqual((slow.x, slow.y), (19, 0))
        self.assertTrue(all(0 <= y < 20 for _, y in simulation._free_cells_near(bottom)))
        self.assertIn((0, 19), simulation._free_cells_near(bottom))  # east wraps round to the west

    def test_seeds_and_fertile_ground_dont_cross_the_top_or_bottom(self):
        simulation = Simulation(width=20, height=20, population=0, seed=2)
        plant = simulation._add_agent(encode_dna("plant", fertility=7), 10, 0)
        simulation._index_cells()
        offsets = [index for index, (dx, dy) in enumerate(SIGHT_OFFSETS[:SEED_OFFSETS]) if dy < 0]
        with patch.object(simulation.random, "random", return_value=0.0),                 patch.object(simulation.random, "randrange", return_value=offsets[0]):
            simulation._seed(plant)  # northward, off the map
        self.assertEqual((len(simulation.agents), simulation.seeds, plant.children), (1, [], 0))
        corpse = simulation._add_agent(encode_dna("grazer"), 5, 0)
        corpse.health = 0
        simulation._die(corpse, "wounded")
        simulation.grass.clear()
        simulation._grass_rows = list(range(20))  # grass may grow anywhere, to see where it grows faster
        simulation._grass_reach = [float(rows) for rows in range(1, 21)]
        with patch.object(simulation.random, "randrange", return_value=5), \
                patch.object(simulation.random, "random", side_effect=[0.975, 0.0]):  # rows 19 and 0
            simulation._sow(2)
        self.assertEqual((simulation.grass[(5, 19)], simulation.grass[(5, 0)]), (1, 2))

    def test_grass_dies_back_a_tuft_at_a_time_where_it_isnt_medium(self):
        simulation = Simulation(width=20, height=20, population=0, seed=1)
        simulation.grass = {(x, y): 3 for x in range(20) for y in (1, 5)}  # arctic, then temperate
        simulation.turn = 240  # mid-year, mild: the arctic cold, the temperate zone medium
        simulation._update_climate()
        for _ in range(EIGHT_TURN_DAYS["GRASS_DIEBACK"]):
            simulation.turn += 1
            simulation._wither_grass()
        self.assertEqual(sum(simulation.grass.get((x, 1), 0) for x in range(20)), 20 * 2)  # a tuft each
        self.assertEqual(sum(simulation.grass.get((x, 5), 0) for x in range(20)), 20 * 3)

    def test_corpses_hold_the_energy_their_body_had_left_and_rot(self):
        small = self.simulation._add_agent(encode_dna("grazer", size=0), 2, 2)
        large = self.simulation._add_agent(encode_dna("grazer", size=7), 8, 8)
        starved = self.simulation._add_agent(encode_dna("grazer", size=7), 2, 8)
        small.health = large.health = 0
        large.hunger = 50
        starved.hunger = 100
        self.simulation._die(small, "killed")
        self.simulation._die(large, "wounded")
        self.simulation._die(starved, "starved")

        self.assertEqual((small.meat, large.meat, starved.meat), (15.0, 40.0, 0.0))  # a kill leaves half
        for _ in range(3):  # fresh through these turns, it starts to rot at the third's end
            self.simulation._take_turn()
        self.assertAlmostEqual(large.meat, 40.0 - 40.0 / 27)

    def test_scavengers_eat_carrion_and_their_gut_decides_how_much_it_feeds_them(self):
        corpse = self.simulation._add_agent(encode_dna("grazer", size=7), 5, 5)
        corpse.health = 0
        self.simulation._die(corpse, "wounded")
        corpse.died_turn = -5  # no longer a fresh kill
        picky = self.simulation._add_agent(encode_dna("omnivore", carrion=0, sight=4), 5, 9)
        scavenger = self.simulation._add_agent(encode_dna("predator", carrion=7, sight=4), 5, 1)
        for animal in (picky, scavenger):
            animal.hunger = 60
        self.simulation._index_cells()

        for animal in (picky, scavenger):
            senses, options, situation = self.simulation._sense(animal)
            self.assertIn(ACTIONS.index("scavenge"), options)
            while animal.last_action != "scavenged":
                self.simulation._act(animal, "scavenge", situation)

        # the largest body: eight portions of its 80 meat, each a portion of what is left (ten each, as
        # they come); both are small, with half-size stomachs, so each bite fills them twice as much
        self.assertAlmostEqual(picky.hunger, 60 - 10 * 0.2 / 0.5)
        self.assertAlmostEqual(scavenger.hunger, 60 - 10 * 1.0 / 0.5)
        self.assertAlmostEqual(corpse.meat, 80 - 20)
        self.assertEqual(corpse.portions, 6)

    def test_a_body_is_eaten_a_portion_at_a_time_and_gone_with_the_last(self):
        corpse = self.simulation._add_agent(encode_dna("grazer", size=1), 5, 5)  # two portions
        corpse.health = 0
        self.simulation._die(corpse, "killed")
        self.assertEqual(corpse.portions, 2)
        first = self.simulation._add_agent(encode_dna("predator", size=7), 5, 6)  # a big stomach: not filled
        second = self.simulation._add_agent(encode_dna("predator", size=7), 4, 5)
        self.simulation._index_cells()
        first.hunger = second.hunger = 80
        self.simulation._feast(first, corpse)
        meal = FRESH_KILL_MEALS * (KILL_MEAL + KILL_MEAL_FOR_SIZE * corpse.physique("size"))
        self.assertAlmostEqual(first.hunger, max(0.0, 80 - meal / first.stomach))  # a whole feast: one portion of two
        self.assertEqual(corpse.portions, 1)
        self.assertIsNotNone(corpse.died_turn)
        self.assertEqual(corpse.died_turn, self.simulation.turn)  # still there for the next
        self.simulation._feast(second, corpse)
        self.assertEqual((corpse.portions, corpse.meat), (0, 0.0))
        self.simulation._feast(first, corpse)
        self.assertEqual(first.last_action, "sought a kill")  # nothing left
        self.assertLessEqual(corpse.died_turn, self.simulation.turn - EIGHT_TURN_DAYS["CORPSE_TURNS"])  # gone at the turn's end

    def test_species_evolve_along_the_chain_and_plants_stay_plants(self):
        from tools.Simulation import evolved
        expected = {  # (before, the species bit flipped): after
            ("plant", 0): "plant", ("plant", 1): "plant",
            ("grazer", 0): "omnivore", ("grazer", 1): "predator",
            ("omnivore", 0): "predator", ("omnivore", 1): "grazer",
            ("predator", 0): "predator", ("predator", 1): "omnivore",
        }
        for (before, bit), after in expected.items():
            parent = encode_dna(before, size=3)
            child = evolved(parent, parent ^ (1 << (32 + bit)))
            self.assertEqual(decode_body(child)["species"], after, f"{before}, bit {bit}")
            self.assertEqual(decode_body(child)["size"], 3)
        self.assertEqual(evolved(encode_dna("grazer"), encode_dna("grazer")), encode_dna("grazer"))

    def test_a_predator_born_of_grazers_brings_their_eating_to_hunting(self):
        dna = encode_dna("grazer", fertility=7)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        with patch.object(simulation_module, "cross", lambda a, b, *rest, **named: encode_dna("predator")):
            self.simulation._breed(first, second)
        young = first.womb[0][2]
        eat, uproot, hunt, feast = (ACTIONS.index(name) for name in ("eat", "uproot", "hunt", "feast"))
        self.assertEqual(list(young.output_weights[hunt]), list(young.output_weights[eat]))
        self.assertEqual(young.output_biases[hunt], young.output_biases[eat])
        self.assertEqual(list(young.output_weights[feast]), list(young.output_weights[uproot]))

    def test_grazers_and_omnivores_browse_plants_for_far_more_than_grass(self):
        plant = self.simulation._add_agent(encode_dna("plant", size=7, temperature=HOT), 5, 5)  # at home on the equator
        grazer = self.simulation._add_agent(encode_dna("grazer", size=7, sight=7), 5, 9)
        predator = self.simulation._add_agent(encode_dna("predator", sight=7), 9, 5)
        grazer.hunger = 90
        self.simulation._index_cells()

        self.assertNotIn(ACTIONS.index("browse"), self.simulation._sense(predator)[1])
        senses, options, situation = self.simulation._sense(grazer)
        self.assertIn(ACTIONS.index("browse"), options)
        with patch("tools.Simulation.GO_EFFORT", 0):  # the meal alone, not the walk to it
            while grazer.last_action != "browsed":
                self.simulation._act(grazer, "browse", situation)

        self.assertEqual(grazer.hunger, 90 - 1.25 * (PLANT_MEAL + PLANT_MEAL_FOR_SIZE) / 2)  # the largest plant, a quarter more
        # to a grazer, into a double stomach
        self.assertEqual(plant.health, plant.max_health)  # a fruit picked, the plant unhurt
        self.assertEqual(Simulation.fruit_left(plant), Simulation.fruit_capacity(plant) - 1)

    def test_a_plant_picked_bare_is_left_alone_and_picking_never_kills_it(self):
        plant = self.simulation._add_agent(encode_dna("plant", size=0), 5, 5)  # 60 health: four fruit
        grazer = self.simulation._add_agent(encode_dna("grazer", sight=7), 5, 6)
        self.simulation._index_cells()
        for _ in range(Simulation.fruit_capacity(plant)):
            self.simulation._browse(grazer, plant)
        self.assertTrue(plant.alive)
        self.assertEqual((plant.health, Simulation.fruit_left(plant)), (plant.max_health, 0))
        self.assertNotIn(ACTIONS.index("browse"), self.simulation._sense(grazer)[1])
        self.simulation._browse(grazer, plant)  # arriving at a bare plant gets nothing
        self.assertEqual(grazer.last_action, "sought plants")

    def test_well_fed_plants_seed_their_own_kind_nearby(self):
        plant = self.simulation._add_agent(encode_dna("plant", fertility=7, size=3, temperature=HOT), 5, 5)
        self.simulation._index_cells()

        with patch.object(self.simulation.random, "random", return_value=0.0):
            self.simulation._seed(plant)  # onto the equator, where it is at home
        self.assertEqual((len(self.simulation.agents), len(self.simulation.seeds)), (1, 1))  # in the ground
        self.simulation.turn += EIGHT_TURN_DAYS["PLANT_GESTATION"] - 1
        self.simulation._germinate()
        self.assertEqual(len(self.simulation.agents), 1)  # not yet
        self.simulation.turn += 1
        self.simulation._germinate()

        seedling = self.simulation.agents[-1]
        self.assertIsNot(seedling, plant)
        self.assertEqual(seedling.species, "plant")
        self.assertLessEqual(abs(seedling.x - 5) + abs(seedling.y - 5), 5)
        self.assertEqual((seedling.hunger, seedling.generation, plant.hunger, plant.last_action),
                         (50, 1, 20, "seeded"))

    def test_plants_do_not_seed_when_hungry_or_crowded(self):
        plant = self.simulation._add_agent(encode_dna("plant", fertility=7), 5, 5)
        self.simulation._index_cells()
        with patch.object(self.simulation.random, "random", return_value=0.0):
            plant.hunger = 41
            self.simulation._seed(plant)
            plant.hunger = 0
            for x in range(12):  # a dense checkerboard of plants over the whole world
                for y in range(12):
                    if (x, y) != (5, 5) and (x + y) % 2:
                        self.simulation._add_agent(encode_dna("plant"), x, y)
            self.simulation._index_cells()
            before = len(self.simulation.agents)
            for _ in range(20):
                self.simulation._seed(plant)

        self.assertEqual(len(self.simulation.agents), before)  # no seedlings

    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    def test_plants_do_not_take_up_the_animals_population_cap(self):
        lay_plenty_of_grass(self.simulation)
        dna = encode_dna("grazer")
        agent = self.simulation._add_agent(dna, 5, 5)
        mate = self.simulation._add_agent(dna, 5, 6)
        for x in range(0, 12, 3):
            self.simulation._add_agent(encode_dna("plant"), x, 0)
        self.simulation.population_cap = 3
        agent.cooldown = mate.cooldown = 50  # no breeding during the recount turn
        self.simulation._take_turn()  # recounts: 2 animals, 4 plants
        self.assertEqual((self.simulation._population, self.simulation._plants), (2, 4))
        for animal, y in ((agent, 5), (mate, 6)):  # side by side again, ready to breed
            animal.x, animal.y, animal.cooldown, animal.hunger = 5, y, 0, 0
        self.simulation._index_cells()
        self.assertIn(ACTIONS.index("breed"), self.simulation._sense(agent)[1])

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.FOOD_NEEDED", 3.0)  # food limiting breeding, as it may be set to
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)  # no limit from the energy given
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)  # no plants about: breeding left to the rest
    def test_crowding_shrinks_litters_and_at_its_limit_stops_breeding(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        dna = encode_dna("grazer", fertility=7, litter=7, sight=1)  # a litter of six where there is room; sees five cells
        first = simulation._add_agent(dna, 15, 15)
        second = simulation._add_agent(dna, 15, 16)
        neighbours = [simulation._add_agent(dna, 15 + dx, 12) for dx in (-2, -1, 0, 1, 2)]
        simulation._index_cells()
        simulation._population = len(simulation.agents)

        deliver(simulation, first, second, litter=None)
        self.assertEqual(len(simulation.agents) - 7, 3)  # six young, cut by the five of its kind within its sight

        first.cooldown = second.cooldown = 0
        first.hunger = second.hunger = 0
        for dx in range(-3, 4):  # a crowd of another species neither shrinks litters nor stops breeding
            simulation._add_agent(encode_dna("predator"), 15 + dx, 13)
        simulation._index_cells()
        self.assertGreaterEqual(simulation._crowding(first, second), 10)
        self.assertIn(ACTIONS.index("breed"), simulation._sense(first)[1])
        for dx in range(-3, 4):  # its own kind does
            for y in (17, 18):
                simulation._add_agent(dna, 15 + dx, y)
        simulation._index_cells()
        self.assertGreaterEqual(simulation._crowding(first, second, own_kind=True), 10)
        first.generation = 1
        self.assertNotIn(ACTIONS.index("breed"), simulation._sense(first)[1])
        first.generation = 0  # a world's first breed however crowded
        self.assertIn(ACTIONS.index("breed"), simulation._sense(first)[1])

    def test_tolerant_animals_are_at_ease_among_other_species(self):
        tolerant = self.simulation._add_agent(encode_dna("grazer", tolerance=7, sociability=7, fear=7), 1, 1)
        intolerant = self.simulation._add_agent(encode_dna("grazer", tolerance=0, sociability=7, fear=7), 9, 9)
        crowd = {"kin": 0, "others": 3, "threats": 1}

        self.assertGreater(Simulation._comfort(tolerant, crowd), 0)
        self.assertLess(Simulation._comfort(intolerant, crowd), Simulation._comfort(tolerant, crowd))
        alone = {"kin": 0, "others": 0, "threats": 0}
        self.assertEqual(Simulation._comfort(tolerant, alone), Simulation._comfort(intolerant, alone))

    def test_empathy_makes_watching_and_making_a_kill_painful(self):
        hunter = self.simulation._add_agent(encode_dna("predator", strength=7, aggression=7, empathy=7), 5, 5)
        callous = self.simulation._add_agent(encode_dna("predator", strength=7, aggression=7, empathy=0), 1, 1)
        victims = [self.simulation._add_agent(encode_dna("grazer"), x, y) for x, y in ((5, 6), (1, 2))]
        kin_witness = self.simulation._add_agent(encode_dna("grazer", empathy=7), 6, 6)
        cold_witness = self.simulation._add_agent(encode_dna("grazer", empathy=0), 4, 6)
        for victim in victims:
            victim.health = 1
        self.simulation._index_cells()

        self.simulation._attack(hunter, victims[0])
        self.simulation._attack(callous, victims[1])

        self.assertLess(hunter.reward, callous.reward)
        self.assertLess(kin_witness.reward, 0)
        self.assertEqual(cold_witness.reward, 0)



class SocialBackgroundTests(unittest.TestCase):
    """The social background's traits, and the mind's memory, resilience and moodiness."""

    def setUp(self):
        self.simulation = Simulation(width=12, height=12, population=0, seed=3)
        self.simulation.grass.clear()

    def test_loyalty_draws_an_animal_to_its_herd(self):
        loner = self.simulation._add_agent(encode_dna("grazer", sight=1), 2, 2)
        self.simulation._add_agent(loner.dna, 6, 2)  # four cells off: far enough from its herd to herd
        self.simulation._index_cells()
        odds = []
        for loyalty in (0.0, 7.0):
            loner.mind["loyalty"] = loyalty
            with patch.object(Simulation, "_act"):
                self.simulation._think(loner)
            loner.last_senses = None  # nothing learnt between the two
            loner.last_tried = {}  # nor anything tried, which would raise the hope for the rest
            odds.append(loner.odds["herd"])
        self.assertGreater(odds[1], odds[0])

    def test_the_most_dominant_willing_partner_is_chosen_and_crowding_troubles_the_dominant_less(self):
        lay_plenty_of_grass(self.simulation)
        suitor = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        first = self.simulation._add_agent(suitor.dna, 5, 6)
        second = self.simulation._add_agent(suitor.dna, 6, 5)
        self.simulation._index_cells()
        for dominant in (first, second):
            first.mind["dominance"], second.mind["dominance"] = 0.0, 0.0
            dominant.mind["dominance"] = 7.0
            self.assertIs(self.simulation._sense(suitor)[2]["mate"], dominant)

        crowded = {"kin": 0, "others": 0, "threats": 0, "rivalry": 1.0}
        comfort = []
        for dominance in (0.0, 7.0):
            suitor.mind["dominance"] = dominance
            comfort.append(Simulation._comfort(suitor, crowded))
        self.assertAlmostEqual(comfort[0], 3 * comfort[1])  # 1.5 times the unease, against half

    def test_trust_sets_how_far_off_an_alert_is_heeded_and_how_much_is_taken_in(self):
        lookout = self.simulation._add_agent(encode_dna("grazer", sight=7), 2, 2)
        near = self.simulation._add_agent(lookout.dna, 3, 2)
        far = self.simulation._add_agent(lookout.dna, 2, 9)  # seven cells off
        hunter = self.simulation._add_agent(encode_dna("predator"), 9, 9)
        near.mind["trust"], far.mind["trust"] = 1.0, 1.0  # heeds herd-mates up to twice its sight times 1/7 off: 6.6 cells
        self.simulation._index_cells()
        self.simulation._alert(lookout, hunter)
        self.assertEqual((near.alarm, far.alarm), (hunter.identifier, None))

        bright = encode_dna("grazer", empathy=7, intellect=7, sight=1, trust=7)
        actor = self.simulation._add_agent(bright, 8, 2)
        actor.last_senses, actor.last_choice = [0.0] * len(SENSES), 0
        watcher = self.simulation._add_agent(bright, 8, 4)
        self.simulation._index_cells()
        self.simulation._witness(actor, -1.0)
        self.assertAlmostEqual(watcher.reward, -simulation_module.SOCIAL_MOOD * 1.5)  # half as much again

    def test_kinship_shuns_herd_mates_and_partners_of_another_social_background(self):
        clannish = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        stranger = self.simulation._add_agent(clannish.dna ^ (0xFE000000 << 64), 5, 6)  # its social background a quarter apart
        clannish.mind["kinship"] = 7.0
        self.assertFalse(Simulation._willing(clannish, stranger))
        self.assertFalse(self.simulation._herd_mate(clannish, stranger))
        clannish.mind["tolerance"] = 7.0  # tolerance widens it
        self.assertTrue(Simulation._willing(clannish, stranger))
        clannish.mind["tolerance"], clannish.mind["kinship"] = 0.0, 0.0
        self.assertTrue(Simulation._willing(clannish, stranger))

    def test_memory_brings_an_animal_back_to_where_it_fed_and_warns_it_where_it_was_struck(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", memory=7), 5, 5)
        self.simulation.grass[(5, 5)] = 1
        self.simulation._index_cells()
        self.simulation._act(grazer, "eat", {})
        self.assertEqual(grazer.food_memory, (5, 5, self.simulation.turn))
        self.simulation._move(grazer, 5, 9)
        self.simulation.turn += 10
        senses, options, situation = self.simulation._sense(grazer)
        self.assertAlmostEqual(senses[SENSES.index("food_remembered")], 1 - 10 / simulation_module.MEMORY_TURNS)
        self.assertIn(ACTIONS.index("revisit"), options)
        self.simulation._act(grazer, "revisit", situation)
        self.assertEqual((grazer.x, grazer.y, grazer.last_action), (5, 7, "revisited"))
        grazer.mind["memory"] = 0.0  # no memory: nothing to go back to
        senses, options, _ = self.simulation._sense(grazer)
        self.assertEqual(senses[SENSES.index("food_remembered")], 0.0)
        self.assertNotIn(ACTIONS.index("revisit"), options)

        grazer.mind["memory"] = 7.0
        striker = self.simulation._add_agent(encode_dna("predator"), 5, 8)
        self.simulation._index_cells()
        self.simulation._struck(grazer, striker)
        self.assertEqual(self.simulation._sense(grazer)[0][SENSES.index("danger_remembered")], 1.0)

    def test_resilience_eases_fright_and_loss_and_moodiness_sets_how_far_experience_moves_the_mind(self):
        fragile = self.simulation._add_agent(encode_dna("grazer", resilience=0), 3, 3)
        hardy = self.simulation._add_agent(encode_dna("grazer", resilience=7), 8, 8)
        for animal in (fragile, hardy):
            self.simulation._experience(animal, "wounded")
            animal.seen_failure = 1.0
        self.assertAlmostEqual(fragile.mind["fear"], 3 * hardy.mind["fear"])  # 1.5 times the fright, against half
        with patch.object(Simulation, "_think_all"), patch.object(Simulation, "_dies_of_age", return_value=False):
            self.simulation._take_turn()
        memory = simulation_module.SOCIAL_MEMORY
        self.assertAlmostEqual(fragile.seen_failure, memory ** 0.5)
        self.assertAlmostEqual(hardy.seen_failure, memory ** 1.5)

        steady = self.simulation._add_agent(encode_dna("predator", moodiness=0), 3, 8)
        moody = self.simulation._add_agent(encode_dna("predator", moodiness=7), 8, 3)
        for animal in (steady, moody):
            self.simulation._experience(animal, "kill")
        self.assertAlmostEqual(moody.mind["aggression"], 3 * steady.mind["aggression"])



class RestAndRemorseTests(unittest.TestCase):
    def test_grazers_rest_after_breeding_and_a_hunter_regrets_killing_a_mother_carrying_young(self):
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        simulation.grass.clear()
        dna = encode_dna("grazer", fertility=0)
        first, second = simulation._add_agent(dna, 5, 5), simulation._add_agent(dna, 5, 6)
        simulation._index_cells()
        simulation._breed(first, second)
        self.assertEqual((first.cooldown, second.cooldown), (round(60 * BREED_COOLDOWN), round(60 * BREED_COOLDOWN)))
        self.assertFalse(first.can_breed)
        hunter = simulation._add_agent(encode_dna("predator"), 6, 5)
        hunter.reward = 0.0
        self.assertTrue(first.womb)
        restraint, simulation_module.HUNTER_RESTRAINT = simulation_module.HUNTER_RESTRAINT, 0.0  # remorse alone here
        self.addCleanup(setattr, simulation_module, "HUNTER_RESTRAINT", restraint)
        simulation._die(first, "killed", hunter, "hunting")
        self.assertAlmostEqual(hunter.reward, -PREGNANT_REMORSE * (0.5 + hunter.feeling("empathy")))
        hunter.reward = 0.0
        simulation._die(second, "killed", hunter, "hunting")  # the father carried none
        self.assertEqual(hunter.reward, 0.0)


class SquareTests(unittest.TestCase):
    """Squares hold CELL_SPACE spaces, each Bitzkey taking 1 + its size; meat lasts; full hunger wastes."""

    def setUp(self):
        self.simulation = Simulation(width=12, height=12, population=0, seed=3)
        self.simulation.grass.clear()

    def test_a_square_holds_ten_spaces_and_a_full_one_stops_steps_spawning_and_births(self):
        from tools.Simulation import CELL_SPACE
        walker = self.simulation._add_agent(encode_dna("grazer", size=3), 5, 5)  # four spaces
        self.assertEqual((CELL_SPACE, walker.space), (10, 4))
        self.simulation._add_agent(encode_dna("plant", size=7), 6, 5)  # eight of the next square's ten
        self.simulation._index_cells()
        self.assertEqual(self.simulation._room_in((6, 5)), 2)
        self.simulation._move_toward(walker, 8, 5, steps=3)
        self.assertEqual((walker.x, walker.y), (5, 5))  # stopped short of the full square
        self.simulation._act(walker, "walk_east", {})
        self.assertEqual((walker.x, walker.y, walker.last_action), (5, 5, "walked east"))  # it stayed
        small = self.simulation._add_agent(encode_dna("grazer", size=0), 7, 7)
        self.simulation._index_cells()
        self.simulation._move_toward(small, 6, 5, steps=3)
        self.assertEqual((small.x, small.y), (6, 5))  # one space: room enough, sharing the plant's square
        self.assertEqual(self.simulation._spot_near((6, 5), 4), (6, 4))  # the nearest square with room
        self.simulation._spawn_group(encode_dna("grazer", size=7), 3, rows=[1])
        for square in {(agent.x, agent.y) for agent in self.simulation.living}:
            self.assertGreaterEqual(self.simulation._room_in(square), 0)  # none overfilled

    @patch("tools.Simulation.FEEBLE_YOUTH", 0.1)  # young are infants for a tenth of their lives, as in a world
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)
    def test_a_parent_is_glad_of_its_infants_close_by_grieves_for_one_that_dies_and_its_young_know_their_parents(self):
        dna = encode_dna("grazer", fertility=7, litter=7, sight=2)
        mother = self.simulation._add_agent(dna, 5, 5)
        father = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        self.assertEqual(self.simulation._sense(mother)[0][SENSES.index("young_near")], 0.0)
        deliver(self.simulation, mother, father, litter=3)
        infant, grown = self.simulation.agents[2], self.simulation.agents[3]
        self.assertEqual((infant.mother, infant.father, infant.infant), (mother.identifier, father.identifier, True))
        self.assertIs(self.simulation.find_agent(infant.identifier), infant)
        self.assertIsNone(self.simulation.find_agent(9999))

        self.simulation._index_cells()
        senses, _, situation = self.simulation._sense(mother)
        young = min(3, situation["young_near"])
        self.assertGreaterEqual(young, 1)
        self.assertAlmostEqual(senses[SENSES.index("young_near")], young / 3)
        without = dict(situation, young_near=0)
        self.assertAlmostEqual(self.simulation._comfort(mother, situation) - self.simulation._comfort(mother, without),
                               PARENT_JOY * (0.5 + mother.feeling("empathy")) * young / 3)

        mother.reward = father.reward = 0.0
        self.simulation._die(infant, "killed")
        self.assertAlmostEqual(mother.reward, -PARENT_GRIEF * (0.5 + mother.feeling("empathy")))
        self.assertAlmostEqual(father.reward, -PARENT_GRIEF * (0.5 + father.feeling("empathy")))
        grown.age = int(grown.lifespan / 2)  # no longer an infant
        mother.reward = 0.0
        self.simulation._die(grown, "killed")
        self.assertEqual(mother.reward, 0.0)  # a parent grieves for its infants only

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)
    def test_several_young_are_born_into_one_square_while_it_has_room(self):
        self.simulation.body_mutation = 0  # the young as large as their parents
        dna = encode_dna("grazer", fertility=7, litter=7, size=1)  # two spaces each: six young
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        deliver(self.simulation, first, second, litter=None)
        young = self.simulation.agents[2:]
        self.assertEqual(len(young), 6)
        self.assertEqual(sum((child.x, child.y) == (5, 5) for child in young), 4)  # 2 + 4 x 2 fills her square
        self.assertEqual(sum((child.x, child.y) == (5, 4) for child in young), 2)  # the rest in the next square, north of her
        self.assertEqual(self.simulation._room_in((5, 5)), 0)

    def test_meat_lasts_twice_as_long_as_plant_food(self):
        from tools.Simulation import MEAT_DIGESTION
        hunter, grazer = (self.simulation._add_agent(encode_dna(kind), x, 5) for kind, x in (("predator", 3), ("grazer", 8)))
        for animal in (hunter, grazer):
            animal.hunger = 50
        hunter.nourish(40 * hunter.stomach, meat=True)
        grazer.nourish(40 * grazer.stomach)
        self.assertEqual((hunter.hunger, hunter.meat_fill, grazer.meat_fill), (10, 40, 0))
        self.assertAlmostEqual(hunter.digest(10), 10 * (1 - 40 / 90 * (1 - MEAT_DIGESTION)))  # its meat share at a seventh the rate
        self.assertAlmostEqual(grazer.digest(10), 10)
        self.assertAlmostEqual(MEAT_DIGESTION, 1 / 7)
        hunter.meat_fill, hunter.hunger = 90, 10  # all its fullness meat: a seventh of the hunger a turn, so meat lasts seven times as long
        self.assertAlmostEqual(hunter.digest(10), 10 / 7)

    def test_full_hunger_wears_a_tenth_of_its_health_away_each_turn(self):
        from tools.Simulation import STARVING_DAMAGE
        grazer = self.simulation._add_agent(encode_dna("grazer", temperature=1), 5, 3)  # medium: at home here
        self.simulation._add_agent(encode_dna("predator"), 10, 10)
        grazer.hunger = 150
        with patch.object(Simulation, "_think_all"), patch.object(Simulation, "_dies_of_age", return_value=False):
            self.simulation._take_turn()
            self.assertTrue(grazer.alive)
            self.assertEqual(grazer.hunger, 100)
            self.assertAlmostEqual(grazer.health, (1 - STARVING_DAMAGE) * grazer.max_health)
            for _ in range(9):
                self.simulation._take_turn()
        self.assertEqual((grazer.alive, grazer.last_action), (False, "starved"))  # ten turns at full hunger



class SizeCostTests(unittest.TestCase):
    def test_a_large_body_is_hungrier_matures_later_and_cant_hide_from_a_hunter(self):
        from tools.Simulation import TRAIT_MAX
        small_dna, large_dna = encode_dna("grazer", size=0), encode_dna("grazer", size=7)
        with patch("tools.Simulation.SIZE_HUNGER", 0.0):
            small_plain, large_plain = Bitzkey(1, small_dna, 0, 0).burn, Bitzkey(2, large_dna, 0, 0).burn
        with patch("tools.Simulation.SIZE_HUNGER", 1.0):
            self.assertAlmostEqual(Bitzkey(3, small_dna, 0, 0).burn, small_plain)  # size 0: no more than it was
            self.assertAlmostEqual(Bitzkey(4, large_dna, 0, 0).burn, 2 * large_plain)  # size 7: twice as hungry
        with patch("tools.Simulation.FEEBLE_YOUTH", 0.1), patch("tools.Simulation.SMALL_MATURITY", 0.5):
            young_small, young_large = Bitzkey(5, small_dna, 0, 0), Bitzkey(6, large_dna, 0, 0)
            self.assertAlmostEqual(young_small.infancy, 0.1 * 0.5 * young_small.lifespan)
            self.assertAlmostEqual(young_large.infancy, 0.1 * young_large.lifespan)
        with patch("tools.Simulation.SMALL_HIDING", 1.0):  # at the smallest a blow always misses; at the largest, never
            simulation = Simulation(width=12, height=12, population=0, seed=3)
            hunter = simulation._add_agent(encode_dna("predator", strength=7, weapons=7), 5, 5)
            tiny, huge = simulation._add_agent(small_dna, 5, 6), simulation._add_agent(large_dna, 6, 5)
            simulation._index_cells()
            tiny_health, huge_health = tiny.health, huge.health
            simulation._attack(hunter, tiny)
            self.assertEqual((tiny.health, hunter.last_action), (tiny_health, "missed"))
            simulation._attack(hunter, huge)
            self.assertLess(huge.health, huge_health)


if __name__ == "__main__":
    unittest.main()


@patch("tools.Simulation.FEEBLE_YOUTH", 0.1)
class FeebleTests(unittest.TestCase):
    """An animal is feeble in its infancy, the first 10% of its lifespan, and its old age, past AGEING of it:
    every body trait, and its health, at half its own."""

    def setUp(self):
        self.simulation = Simulation(width=12, height=12, population=0, seed=3)
        self.simulation.grass.clear()

    def test_an_infant_has_half_its_body_and_health_and_grows_out_of_it(self):
        from tools.Genome import share
        infant = self.simulation._add_agent(encode_dna("predator", size=7, strength=7, speed=6, sight=5), 5, 5)
        lifespan = infant.lifespan
        self.assertTrue(infant.feeble)
        self.assertEqual([infant.trait(name) for name in ("size", "strength", "speed", "sight")], [3, 3, 3, 2])
        self.assertEqual((infant.space, infant.body["size"]), (4, 7))  # its genes are as they were
        self.assertAlmostEqual(infant.max_health, (60 + 90 * share(3)) * 0.5)
        self.assertEqual(infant.health, infant.max_health)  # born with the health of an infant
        infant.age = round(0.1 * lifespan)
        self.assertFalse(infant.feeble)
        self.assertEqual((infant.trait("size"), infant.space, infant.lifespan), (7, 8, lifespan))  # lifespan by its genes
        self.assertAlmostEqual(infant.max_health, 150.0)

    def test_a_new_worlds_grazers_start_apart_from_its_hunters(self):
        near = []
        for setting in (15, 0):
            with patch("tools.Simulation.HUNTERS_APART", setting), patch("tools.Simulation.GRAZER_SPAWN_GROUP", 30):
                world = Simulation(width=120, height=80, population=200, seed=5)
            hunters = [a for a in world.agents if a.species in ("omnivore", "predator")]
            near.append(sum(1 for grazer in world.agents if grazer.species == "grazer" and any(
                min(abs(grazer.x - h.x), 120 - abs(grazer.x - h.x)) + abs(grazer.y - h.y) <= 8 for h in hunters)))
        self.assertLess(near[0] * 10, near[1])  # a hunter within eight squares of far fewer grazers

    def test_a_grazers_infancy_and_gestation_are_half_as_long_as_other_animals(self):
        from tools.Simulation import gestation
        with patch.multiple("tools.Simulation", GRAZER_INFANCY=0.5, OMNIVORE_INFANCY=1.0, GRAZER_GESTATION=0.5, FEEBLE_YOUTH=0.1):
            simulation = Simulation(width=30, height=30, population=0, seed=3)
            grazer = simulation._add_agent(encode_dna("grazer", size=7), 5, 5)
            omnivore = simulation._add_agent(encode_dna("omnivore", size=7), 6, 5)
            self.assertAlmostEqual(grazer.infancy / grazer.lifespan, 0.5 * omnivore.infancy / omnivore.lifespan)
            mate = simulation._add_agent(encode_dna("grazer", size=7), 5, 6)
            for parent in (grazer, mate):
                parent.age = round(parent.lifespan / 2)  # grown, its size its own
            simulation._index_cells()
            simulation._breed(grazer, mate)
            self.assertEqual(grazer.due_turn, int(gestation(7) * 0.5 + 0.5))

    def test_a_new_worlds_plants_grow_alone_first_uncounted_then_its_animals_spawn(self):
        bare = Simulation(width=60, height=60, population=40, seed=7)
        grown = Simulation(width=60, height=60, population=40, seed=7, pregrowth=200)
        plants = lambda world: sum(1 for agent in world.agents if agent.species == "plant")
        self.assertGreater(plants(grown), plants(bare))  # they spread meanwhile
        self.assertEqual((grown.turn, grown.deaths), (0, 0))  # none of it counted
        self.assertIn("grazer", {agent.species for agent in grown.agents})

    def test_what_a_brain_values_beyond_the_value_limit_is_taught_back_toward_it(self):
        grazer = self.simulation._add_agent(encode_dna("grazer", intellect=7), 5, 5)
        self.simulation._index_cells()
        senses = self.simulation._sense(grazer)[0]
        eat = ACTIONS.index("eat")
        for _ in range(200):
            grazer.brain.learn(senses, eat, 90.0, 0.5)  # taught far past the limit
        before = grazer.brain.values(senses)[eat]
        self.assertGreater(before, 60.0)
        with patch("tools.Simulation.VALUE_LIMIT", 50.0):
            for _ in range(20):
                self.simulation._rein_in(grazer, senses, list(grazer.brain.values(senses)))
        self.assertLess(grazer.brain.values(senses)[eat], before)  # pulled back toward the limit

    def test_an_omnivore_is_an_infant_half_as_long_and_an_infant_feels_a_quarter_of_a_plants_thorns(self):
        with patch("tools.Simulation.FEEBLE_YOUTH", 0.1):
            omnivore = self.simulation._add_agent(encode_dna("omnivore", size=7), 5, 5)
            half, share = omnivore.infancy, simulation_module.OMNIVORE_INFANCY
            with patch("tools.Simulation.OMNIVORE_INFANCY", 1.0):
                self.assertAlmostEqual(half, share * omnivore.infancy)
            plant = self.simulation._add_agent(encode_dna("plant", weapons=7), 6, 5)
            omnivore.age = 0
            self.assertTrue(omnivore.infant)
            as_infant = Simulation._damage(plant, omnivore, True)
            omnivore.age = int(0.5 * omnivore.lifespan)
            self.assertLess(as_infant, Simulation._damage(plant, omnivore, True))  # a quarter, and an infant's toughness besides

    def test_the_first_bitzkeys_of_a_world_start_grown(self):
        world = Simulation(width=30, height=30, population=40, seed=3)
        animals = [agent for agent in world.agents if agent.species != "plant"]
        self.assertTrue(animals)
        for agent in animals:
            self.assertFalse(agent.feeble)
            self.assertAlmostEqual(agent.health, agent.max_health)

    def test_no_frail_bitzkey_breeds_neither_an_infant_nor_the_old(self):
        from tools.Simulation import AGEING
        grazer = self.simulation._add_agent(encode_dna("grazer", size=7), 5, 5)
        grazer.age = 0
        self.assertTrue(grazer.feeble)
        self.assertFalse(grazer.can_breed)  # an infant
        grazer.age = int(0.5 * grazer.lifespan)
        self.assertFalse(grazer.feeble)
        self.assertTrue(grazer.can_breed)  # grown
        grazer.age = int(AGEING * grazer.lifespan) + 1
        self.assertTrue(grazer.feeble)
        self.assertFalse(grazer.can_breed)  # old

    def test_old_age_brings_feebleness_and_its_health_shrinks_to_match(self):
        from tools.Simulation import AGEING
        old = self.simulation._add_agent(encode_dna("grazer", size=7, armour=5), 5, 5)
        old.age = int(AGEING * old.lifespan) - 1
        old.health = old.max_health
        self.assertFalse(old.feeble)
        with patch.object(Simulation, "_think_all"), patch.object(Simulation, "_dies_of_age", return_value=False):
            self.simulation._take_turn()
            self.simulation._take_turn()
        self.assertTrue(old.feeble)
        self.assertEqual(old.trait("armour"), 2)
        self.assertLessEqual(old.health, old.max_health)
        self.assertAlmostEqual(old.max_health, (60 + 90 * 3 / 7) * 0.5)

    def test_plants_are_never_feeble(self):
        seedling = self.simulation._add_agent(encode_dna("plant", size=6, weapons=6), 5, 5)
        self.assertFalse(seedling.feeble)
        self.assertEqual(seedling.trait("weapons"), 6)


class RewardAuditTests(unittest.TestCase):
    """Every reward earned by what came of a choice, not by trying it."""

    def setUp(self):
        self.simulation = Simulation(width=12, height=12, population=0, seed=3)
        self.simulation.grass.clear()

    def test_a_heading_pleases_the_curious_only_if_it_moved(self):
        from tools.Simulation import CURIOSITY_JOY
        walker = self.simulation._add_agent(encode_dna("grazer", curiosity=7), 5, 0)
        self.simulation._index_cells()
        self.simulation._act(walker, "walk_north", {})  # the map's edge
        self.assertEqual((walker.y, walker.reward), (0, 0.0))
        self.simulation._act(walker, "walk_south", {})
        self.assertEqual(walker.y, 1)
        self.assertAlmostEqual(walker.reward, CURIOSITY_JOY)

    def test_an_alert_pleases_only_when_a_herd_mate_takes_it_in(self):
        from tools.Simulation import ALERT_JOY
        dna = encode_dna("grazer", trust=7, empathy=7, patience=7, sight=3)
        lookout = self.simulation._add_agent(dna, 5, 5)
        hunter = self.simulation._add_agent(encode_dna("predator"), 9, 9)
        self.simulation._index_cells()
        self.simulation._alert(lookout, hunter)  # no one to tell
        self.assertEqual(lookout.reward, 0.0)
        mate = self.simulation._add_agent(dna, 5, 6)
        self.simulation._index_cells()
        self.simulation._alert(lookout, hunter)
        self.assertEqual((lookout.reward, mate.alarm), (ALERT_JOY, hunter.identifier))

    def test_learning_weights_make_success_memorable_not_failure(self):
        from tools.Simulation import KILL_FOOD_LEARNING, PLANT_FOOD_LEARNING, lesson_weight
        hunt, eat, rest = (ACTIONS.index(action) for action in ("hunt", "eat", "rest"))
        self.assertEqual((lesson_weight(hunt, 0.3), lesson_weight(hunt, -0.3)), (KILL_FOOD_LEARNING, 1.0))
        self.assertEqual((lesson_weight(eat, 0.3), lesson_weight(eat, -0.3)), (PLANT_FOOD_LEARNING, 1.0))
        self.assertEqual(lesson_weight(rest, 0.3), 1.0)

    def test_a_slow_death_is_not_seen_by_the_herd_and_the_dying_brain_learns_nothing(self):
        dna = encode_dna("grazer", intellect=7, empathy=7)
        for cause, blamed in (("starved", True), ("froze", False), ("old age", False), ("exhausted", True)):
            dying = self.simulation._add_agent(dna, 5, 5)
            self.simulation._index_cells()
            self.simulation._think(dying)
            with patch.object(Simulation, "_learn") as learns, patch.object(Simulation, "_witness") as witnessed:
                self.simulation._die(dying, cause)
            self.assertFalse(learns.called)  # its brain goes with it
            self.assertEqual(witnessed.called, blamed)
            if blamed:  # a starving, by its famine lesson
                self.assertEqual(witnessed.call_args.args[1], -DEATH_PENALTY * (simulation_module.FAMINE_LESSON if cause == "starved" else 1.0))

    def test_growing_out_of_infancy_or_into_old_age_is_no_lesson(self):
        from tools.Simulation import AGEING
        with patch("tools.Simulation.FEEBLE_YOUTH", 0.1):
            for start in ("infant", "grown"):
                animal = self.simulation._add_agent(encode_dna("grazer", size=7), 5, 5)
                self.simulation._index_cells()
                animal.age = round(0.1 * animal.lifespan) - 1 if start == "infant" else int(AGEING * animal.lifespan)
                animal.health = 0.8 * animal.max_health
                animal.last_wellbeing = self.simulation._wellbeing(animal)
                feeble = animal.feeble
                with patch.object(Simulation, "_think_all"), patch.object(Simulation, "_dies_of_age", return_value=False):
                    self.simulation._take_turn()
                self.assertNotEqual(animal.feeble, feeble)
                # Only the turn's own hunger and healing move its wellbeing; its health's share jumping with its full
                # health does not.
                self.assertLess(abs(self.simulation._wellbeing(animal) - animal.last_wellbeing), 0.05)
                animal.health = 0  # out of the way of the next
                self.simulation._die(animal, "old age")

    def test_every_way_of_moving_pays_for_the_distance(self):
        from tools.Simulation import GO_EFFORT
        hunter = self.simulation._add_agent(encode_dna("predator", speed=7), 1, 5)
        prey = self.simulation._add_agent(encode_dna("grazer"), 9, 5)
        self.simulation._index_cells()
        hunter.hunger = 10
        self.simulation._act(hunter, "herd", {"herd_middle": (prey.x, prey.y)})  # four cells, at its speed
        self.assertEqual(hunter.x, 5)
        self.assertAlmostEqual(hunter.hunger, 10 + hunter.burn * GO_EFFORT * 3)  # every cell past the first
        prey.hunger = 10
        self.simulation._act(prey, "flee", {"hunter": hunter})
        self.assertAlmostEqual(prey.hunger, 10 + prey.burn * GO_EFFORT * max(0, prey.steps - 1))

    def test_defending_is_damped_by_tolerance_as_attacking_is(self):
        joys = []
        for tolerance in (0, 7):
            defender = self.simulation._add_agent(encode_dna("omnivore", aggression=7, tolerance=tolerance, size=7), 2, 2 + 3 * tolerance // 7)
            assailant = self.simulation._add_agent(encode_dna("grazer", size=7), 3, 2 + 3 * tolerance // 7)
            self.simulation._index_cells()
            self.simulation._defend(defender, assailant)
            joys.append(defender.reward)
        self.assertAlmostEqual(joys[1], joys[0] * 0.25)


class SolitaryOmnivoreTests(unittest.TestCase):
    def test_omnivores_live_alone_in_neither_herd_nor_pack_and_miss_none(self):
        from tools.Simulation import HERD_LONELINESS
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        dna = encode_dna("omnivore", empathy=7, patience=7)
        first = simulation._add_agent(dna, 5, 5)
        second = simulation._add_agent(dna, 6, 5)
        grazers = [simulation._add_agent(encode_dna("grazer", empathy=7, patience=7), x, 9) for x in (2, 3)]
        simulation._index_cells()
        self.assertFalse(simulation._herd_mate(first, second))
        self.assertFalse(simulation._society(first, second))
        self.assertEqual(simulation._herd(first), (False, 0, None))
        self.assertTrue(simulation._herd_mate(*grazers))  # grazers still herd
        _, _, situation = simulation._sense(first)
        lonely = dict(situation, herd=False, herd_near=0)
        with patch("tools.Simulation.HERD_LONELINESS", 1.0):
            alone = simulation._comfort(first, lonely)
            with patch("tools.Simulation.SOLITARY_OMNIVORES", 0):
                self.assertTrue(simulation._herd_mate(first, second))  # the rule off: they herd again
                self.assertLess(simulation._comfort(first, lonely), alone)  # and miss their herd


class CourtingTests(unittest.TestCase):
    def test_courting_is_open_and_pays_only_when_breeding_could_follow(self):
        from tools.Simulation import COURT_JOY
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        simulation.grass.clear()  # no grass: plants alone feed it here
        dna = encode_dna("grazer", fertility=7, sight=2)
        agent = simulation._add_agent(dna, 2, 5)
        partner = simulation._add_agent(dna, 6, 5)
        agent.generation = partner.generation = 1  # born in the world: crowding limits them
        simulation._index_cells()
        simulation._population = 2
        court = ACTIONS.index("court")
        with patch("tools.Simulation.PLANTS_PER_GRAZER", 1.0):  # no plants at home: breeding couldn't follow
            self.assertNotIn(court, simulation._sense(agent)[1])
        with patch("tools.Simulation.PLANTS_PER_GRAZER", 0):
            _, options, situation = simulation._sense(agent)
            self.assertIn(court, options)
            simulation._act(agent, "court", situation)
            self.assertGreater(agent.reward, 0.5 * COURT_JOY)  # courted into reach, to breed
            agent.reward = 0.0
            agent.x = 2
            simulation._index_cells()
            _, _, situation = simulation._sense(agent)
            with patch("tools.Simulation.CROWDING_LIMIT", 1), patch.object(Simulation, "_crowding", return_value=1):
                simulation._act(agent, "court", situation)  # into reach, but too crowded to breed there
            self.assertEqual(agent.reward, 0.0)


class PackClimateTests(unittest.TestCase):
    @patch("tools.Simulation.PREY_PER_PREDATOR", 0.0)  # the prey at home aside
    def test_a_pack_courts_and_hunts_only_toward_its_home_temperature_as_a_herd_herds(self):
        from tools.Simulation import HOT
        simulation = Simulation(width=100, height=100, population=0, seed=3)  # cold rows 0-19, medium 20-39, hot 40-59
        dna = encode_dna("predator", temperature=HOT, sight=7, fertility=7)
        predator = simulation._add_agent(dna, 50, 30)  # a step from home
        prey = simulation._add_agent(encode_dna("grazer"), 50, 42)
        partner = simulation._add_agent(dna, 52, 42)
        simulation._index_cells()
        simulation._population = 3
        hunt, court = ACTIONS.index("hunt"), ACTIONS.index("court")
        _, options, situation = simulation._sense(predator)
        self.assertEqual((situation["quarry"], situation["suitor"]), (prey, partner))
        self.assertIn(hunt, options)  # toward home: open
        self.assertIn(court, options)
        prey.y = partner.y = 18  # off toward the cold: closed
        simulation._index_cells()
        _, options, situation = simulation._sense(predator)
        self.assertEqual((situation["quarry"], situation["suitor"]), (prey, partner))
        self.assertNotIn(hunt, options)
        self.assertNotIn(court, options)


class CowardTests(unittest.TestCase):
    def test_an_omnivore_struck_always_breaks_and_a_predator_is_never_overcome(self):
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        bold = simulation._add_agent(encode_dna("omnivore", fear=0), 5, 5)  # fearless, and unhurt
        striker = simulation._add_agent(encode_dna("predator"), 5, 6)
        grazer = simulation._add_agent(encode_dna("grazer", fear=0), 8, 8)
        simulation._index_cells()
        simulation._struck(bold, striker)
        simulation._struck(grazer, striker)
        self.assertTrue(bold.panicked)  # a coward, whatever its fear
        self.assertFalse(grazer.panicked)  # the fearless otherwise never break
        with patch("tools.Simulation.COWARDLY_OMNIVORES", 0):
            bold.panicked = False
            simulation._struck(bold, striker)
            self.assertFalse(bold.panicked)
        small = simulation._add_agent(encode_dna("predator", size=0), 2, 2)
        brute = simulation._add_agent(encode_dna("predator", size=7, strength=7, weapons=7), 2, 4)
        self.assertGreater(Simulation.disparity(small, brute), 0.5)
        with patch.object(simulation.random, "random", return_value=0.0):  # the surest roll
            self.assertFalse(simulation._primal_fear(small, brute))  # a predator is never overcome


class OmnivoreFoodTests(unittest.TestCase):
    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.NEWBORN_FOOD", 0.0)
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 1.0)
    @patch("tools.Simulation.PREY_PER_PREDATOR", 1.0)
    def test_an_omnivores_litters_follow_plants_and_prey_at_home_half_each(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)  # temperate bands: rows 6-11 and 18-23
        simulation.grass.clear()  # no grass: plants alone feed it here
        dna = encode_dna("omnivore", fertility=7, litter=7)  # at home in the temperate bands
        first = simulation._add_agent(dna, 15, 8)
        second = simulation._add_agent(dna, 15, 9)
        simulation._index_cells()
        self.assertEqual(simulation._home_fed(first), 0.0)  # nothing to eat at home
        for x in (2, 4, 6, 8):  # two plants each, twice what a grazer needs: half a full litter from plants alone
            simulation._add_agent(encode_dna("plant"), x, 7)
        simulation._index_cells()
        self.assertEqual(simulation._home_fed(first), 0.5)
        for x in (10, 12, 14, 16):  # and as much prey: grazers and a predator
            simulation._add_agent(encode_dna("predator" if x == 16 else "grazer"), x, 11)
        simulation._index_cells()
        self.assertEqual(simulation._home_fed(first), 1.0)
        for plant in [agent for agent in simulation.agents if agent.species == "plant"]:
            plant.health = 0
        simulation._index_cells()
        simulation._population = 2
        self.assertEqual(simulation._home_fed(first), 0.5)  # prey alone: half
        deliver(simulation, first, second, litter=None)
        self.assertEqual(sum(agent.generation == 1 for agent in simulation.agents), 3)  # six by their traits, halved


class SpineTests(unittest.TestCase):
    def test_an_omnivore_has_no_spines_but_an_armed_grazer_does(self):
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        omnivore = simulation._add_agent(encode_dna("omnivore", weapons=7, size=7), 2, 2)
        grazer = simulation._add_agent(encode_dna("grazer", weapons=7, size=7, strength=7), 8, 8)
        first = simulation._add_agent(encode_dna("predator"), 2, 3)
        second = simulation._add_agent(encode_dna("predator"), 8, 9)
        simulation._index_cells()
        simulation._attack(first, omnivore)
        simulation._attack(second, grazer)
        self.assertEqual(first.health, first.max_health)  # struck an omnivore: unstung
        self.assertLess(second.health, second.max_health)  # struck a well-armed grazer: stung


class CorpsePlantTests(unittest.TestCase):
    @patch("tools.Simulation.CORPSE_PLANT", 1.0)  # every body that rots away
    def test_a_body_rotted_away_leaves_the_seed_of_a_plant_at_home_where_it_lay(self):
        from tools.Genome import decode_climate
        from tools.Simulation import CORPSE_TURNS, zone_temperature
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        rotted = simulation._add_agent(encode_dna("grazer"), 5, 8)
        eaten = simulation._add_agent(encode_dna("grazer"), 9, 8)
        simulation._add_agent(encode_dna("predator"), 25, 25)
        simulation._index_cells()
        simulation._die(rotted, "starved")
        simulation._die(eaten, "killed")
        rotted.died_turn = eaten.died_turn = simulation.turn + 1 - EIGHT_TURN_DAYS["CORPSE_TURNS"]  # both gone by the coming turn's end
        eaten.portions = 0  # eaten to the last portion: nothing left to rot
        with patch.object(Simulation, "_think_all"):
            simulation._take_turn()
        seeds = [seed for seed in simulation.seeds if (seed[0], seed[1]) in ((5, 8), (9, 8))]
        self.assertEqual([(seed[0], seed[1]) for seed in seeds], [(5, 8)])
        self.assertEqual(decode_body(seeds[0][2])["species"], "plant")
        self.assertEqual(decode_climate(seeds[0][2])[0], zone_temperature(8, 30))  # at home where it lay
        self.assertNotIn(rotted, simulation.agents)


class BreedingCostTests(unittest.TestCase):
    def test_grazers_breed_at_half_the_cost_and_predators_take_spines_half_as_hard(self):
        from tools.Simulation import GRAZER_BREEDING_COST, HUNTER_BREEDING_COST, PREDATOR_STING
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        grazer = simulation._add_agent(encode_dna("grazer", fertility=0), 2, 2)
        self.assertEqual((GRAZER_BREEDING_COST, PREDATOR_STING), (0.5, 0.5))
        self.assertEqual(grazer.breeding_cost, 25 * GRAZER_BREEDING_COST)
        self.assertEqual(simulation._add_agent(encode_dna("predator", fertility=0), 4, 4).breeding_cost, 25 * HUNTER_BREEDING_COST)
        stung = []
        for share, x in ((1.0, 2), (PREDATOR_STING, 8)):  # the same blow, its spines taken in full, then half as hard
            spiny = simulation._add_agent(encode_dna("grazer", weapons=7, size=7, strength=7), x, 8)
            striker = simulation._add_agent(encode_dna("predator"), x, 9)
            simulation._index_cells()
            with patch("tools.Simulation.PREDATOR_STING", share):
                simulation._attack(striker, spiny)
            stung.append(striker.max_health - striker.health)
        self.assertGreater(stung[0], 0)
        self.assertAlmostEqual(stung[1], stung[0] * 0.5)


class ScavengerTests(unittest.TestCase):
    def test_a_carrion_eater_scales_into_a_coward_and_away_from_hunting(self):
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        scavenger = simulation._add_agent(encode_dna("grazer", carrion=7, fear=0), 2, 2)  # fearless, but a carrion-eater
        middling = simulation._add_agent(encode_dna("grazer", carrion=3, fear=0), 8, 8)
        striker = simulation._add_agent(encode_dna("predator"), 2, 3)
        simulation._index_cells()
        self.assertEqual((scavenger.scavenger, middling.scavenger), (1.0, 0.0))
        with patch.object(simulation.random, "random", return_value=0.99):  # the least likely roll
            simulation._struck(scavenger, striker)
            simulation._struck(middling, striker)
        self.assertTrue(scavenger.panicked)  # always breaks, like an omnivore
        self.assertFalse(middling.panicked)
        simulation._add_agent(encode_dna("grazer"), 5, 8)
        odds = []
        for aversion in (0.0, 1.0):  # a fresh hunter each time, as one thinking twice remembers the first
            hunter = simulation._add_agent(encode_dna("predator", carrion=7, sight=3), 5, 5)
            hunter.brain = Brain.random(random.Random(1))
            simulation._index_cells()
            simulation.random.seed(1)
            with patch("tools.Simulation.CARRION_AVERSION", aversion), patch.object(Simulation, "_act"):
                simulation._think_all([hunter])
            odds.append(hunter.odds["hunt"])
            simulation.agents.remove(hunter)
        self.assertLess(odds[1], odds[0])  # it naturally shies from hunting


class ScarcityTests(unittest.TestCase):
    @patch("tools.Simulation.RARE_BREEDING_COST", 1 / 3)
    @patch("tools.Simulation.GRAZER_RARE_BREEDING_COST", 1 / 9)
    def test_a_scarce_species_breeds_more_cheaply_down_to_a_third_when_rare_and_grazers_to_a_ninth(self):
        from tools.Simulation import scarcity_share
        self.assertEqual((scarcity_share(100), scarcity_share(250)), (1.0, 1.0))
        self.assertEqual((scarcity_share(10), scarcity_share(3)), (1 / 3, 1 / 3))
        self.assertAlmostEqual(scarcity_share(55), 2 / 3)  # halfway
        self.assertEqual((scarcity_share(300, "grazer"), scarcity_share(10, "grazer")), (1.0, 1 / 9))  # grazers' from 300
        self.assertAlmostEqual(scarcity_share(155, "grazer"), 1 / 9 + (8 / 9) * 145 / 290)
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        omnivore = simulation._add_agent(encode_dna("omnivore", fertility=0), 2, 2)
        grazer = simulation._add_agent(encode_dna("grazer", fertility=0), 8, 8)
        usual, usual_grazer = omnivore.breeding_cost, grazer.breeding_cost
        simulation._index_cells()  # one of each: rare
        self.assertAlmostEqual(omnivore.breeding_cost, usual / 3)
        self.assertAlmostEqual(grazer.breeding_cost, usual_grazer / 9)
        for x in range(10):
            for y in range(10):
                simulation._add_agent(encode_dna("omnivore"), x, y + 1) if (x, y + 1) != (2, 2) else None
        simulation._index_cells()  # a hundred omnivores: common again
        self.assertEqual(omnivore.breeding_cost, usual)


class PredatorInfancyTests(unittest.TestCase):
    @patch("tools.Simulation.FEEBLE_YOUTH", 0.1)
    def test_a_predator_is_an_infant_half_as_long(self):
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        predator = simulation._add_agent(encode_dna("predator", size=7), 2, 2)
        grazer = simulation._add_agent(encode_dna("grazer", size=7), 8, 8)
        for animal in (predator, grazer):
            animal.age = int(0.07 * animal.lifespan)  # past a predator's 5%, within the usual 10%
        self.assertFalse(predator.feeble)
        self.assertTrue(grazer.feeble)
        predator.age = int(0.04 * predator.lifespan)
        self.assertTrue(predator.feeble)


class SparseFoodTests(unittest.TestCase):
    @patch("tools.Simulation.FULL_LITTER_FOOD", 4.0)
    @patch("tools.Simulation.PREDATOR_FULL_LITTER_FOOD", 8.0)
    @patch("tools.Simulation.RARE_PREY", 200)
    @patch("tools.Simulation.PREY_PER_PREDATOR", 1.0)
    def test_hunters_need_their_food_full_litters_need_four_times_it_and_the_last_prey_are_spared(self):
        from tools.Simulation import Simulation as World
        simulation = World(width=30, height=30, population=0, seed=3)  # temperate bands: rows 6-11 and 18-23
        dna = encode_dna("predator", fertility=7, litter=7, sight=3)  # at home in the temperate bands
        first = simulation._add_agent(dna, 15, 8)
        second = simulation._add_agent(dna, 15, 9)
        breed = ACTIONS.index("breed")
        far = [simulation._add_agent(encode_dna("grazer"), x, 26) for x in range(12)]  # twelve prey alive, none at home
        simulation._index_cells()
        self.assertNotIn(breed, simulation._sense(first)[1])  # below its need at home: no breeding, as for a grazer
        for x in (2, 4):  # two prey at home for two predators: just its need
            simulation._add_agent(encode_dna("grazer"), x, 10)
        simulation._index_cells()
        self.assertEqual(simulation._home_fed(first), 0.125)  # an eighth of a predator's full litter at the need
        self.assertIn(breed, simulation._sense(first)[1])
        for grazer in far:  # the prey dying out: only the two at home left
            grazer.health = 0
        simulation._index_cells()
        self.assertEqual(first.population, 2)  # it knows its own numbers
        self.assertNotIn(breed, simulation._sense(first)[1])  # prey under twice its own numbers: it spares them


class PredatorGlutTests(unittest.TestCase):
    @patch("tools.Simulation.PREDATOR_GLUT", 3)  # a glut of three predators, for a small world
    def test_a_glut_of_predators_turns_them_on_other_kinds_then_their_own(self):
        simulation = Simulation(width=12, height=12, population=0, seed=3)
        hunter = simulation._add_agent(encode_dna("predator", empathy=7, tolerance=7, patience=7), 5, 5)  # loath to
        kin = simulation._add_agent(hunter.dna, 5, 6)
        other = simulation._add_agent(encode_dna("predator", size=7, strength=7, armour=7, weapons=7, speed=7, sight=7), 6, 5)  # another kind: its ring far apart
        self.assertFalse(Simulation._same_kind(hunter, other))
        hunter.hunger = 50
        for count, other_prey, kin_prey in ((3, False, False), (6, True, False), (8, True, True)):  # at it, twice it, past it
            for extra in [agent for agent in simulation.agents if agent.identifier > 2]:
                extra.health = 0
            for x in range(count - 3):
                simulation._add_agent(encode_dna("predator"), x, 10)
            simulation._index_cells()
            self.assertEqual((Simulation._is_prey(hunter, other), Simulation._is_prey(hunter, kin)), (other_prey, kin_prey), count)


class PredatorFamineTests(unittest.TestCase):
    @patch("tools.Simulation.RARE_PREY", 500)  # three predators: rare under 15 prey, famine from 30
    def test_predators_turn_on_other_kinds_then_their_own_as_their_prey_die_out(self):
        simulation = Simulation(width=30, height=30, population=0, seed=3)
        hunter = simulation._add_agent(encode_dna("predator", empathy=7, tolerance=7, patience=7), 5, 5)  # loath to
        kin = simulation._add_agent(hunter.dna, 5, 6)
        other = simulation._add_agent(encode_dna("predator", size=7, strength=7, armour=7, weapons=7, speed=7, sight=7), 6, 5)
        prey = [simulation._add_agent(encode_dna("grazer"), x % 25, 20 + x // 25) for x in range(30)]
        hunter.hunger = 50
        for alive, other_prey, kin_prey in ((30, False, False), (15, True, False), (0, True, True)):  # twice Rare prey, it, none
            for grazer in prey[alive:]:
                grazer.health = 0
            simulation._index_cells()
            self.assertEqual((Simulation._is_prey(hunter, other), Simulation._is_prey(hunter, kin)), (other_prey, kin_prey), alive)


@patch("tools.Simulation.FEEBLE_YOUTH", 0.1)
class NursingTests(unittest.TestCase):
    def setUp(self):
        self.simulation = Simulation(width=12, height=12, population=0, seed=3)

    @patch("tools.Simulation.SMALL_LITTERS", 1.0)
    @patch("tools.Simulation.PLANTS_PER_GRAZER", 0.0)
    def test_parents_pay_at_least_what_their_young_need(self):
        from tools.Simulation import NEWBORN_FOOD
        dna = encode_dna("grazer", fertility=7, litter=7, size=4)
        first = self.simulation._add_agent(dna, 5, 5)
        second = self.simulation._add_agent(dna, 5, 6)
        for parent in (first, second):
            parent.age = round(parent.lifespan / 2)  # grown
        self.simulation._index_cells()
        self.simulation._population = 2
        cheap = first.breeding_cost
        self.simulation._breed(first, second)
        litter = len(first.womb)
        self.assertGreater(litter * NEWBORN_FOOD / 2, cheap)  # a litter needs more than breeding costs them
        self.assertAlmostEqual(first.hunger, litter * NEWBORN_FOOD / 2)  # so each paid its half of the young's food
        for young in first.womb:  # and each young starts on NEWBORN_FOOD of a stomach of its parents'
            self.assertAlmostEqual(young[3] / first.stomach, NEWBORN_FOOD)

    def test_a_pile_spoils_once_left_long_enough(self):
        self.simulation._add_to_pile(self.simulation.fruit_piles, (3, 4), 2)
        self.simulation._spoil_piles()
        self.assertEqual(self.simulation.fruit_piles[(3, 4)], 2)
        with patch.object(simulation_module, "PILE_LASTS", 0):
            self.simulation._spoil_piles()
        self.assertNotIn((3, 4), self.simulation.fruit_piles)

    def test_an_animal_may_eat_what_it_carries(self):
        with patch.object(simulation_module, "ACTIVE_SHARE", 1.0):
            carrier = self.simulation._add_agent(encode_dna("omnivore"), 5, 5)
            carrier.carried_fruit = 1
            carrier.hunger = 0
            self.assertIn(ACTIONS.index("eat_carried"), self.simulation._sense(carrier)[1])
            carrier.hunger = 90
            _, options, situation = self.simulation._sense(carrier)
            self.assertIn(ACTIONS.index("eat_carried"), options)
            self.simulation._act(carrier, "eat_carried", situation)
            self.assertEqual(carrier.carried_fruit, 0)
            self.assertLess(carrier.hunger, 90)

    def test_food_is_carried_dropped_in_piles_and_taken_or_eaten_from_them(self):
        with patch.object(simulation_module, "ACTIVE_SHARE", 1.0):
            carrier = self.simulation._add_agent(encode_dna("omnivore", size=1), 5, 5)
            other = self.simulation._add_agent(encode_dna("grazer"), 7, 5)
            self.simulation.meat_piles[(5, 5)] = carrier.capacity + 1
            self.simulation.fruit_piles[(8, 5)] = 2
            self.simulation._index_cells()
            for _ in range(carrier.capacity):
                _, options, situation = self.simulation._sense(carrier)
                self.assertIn(ACTIONS.index("take_meat"), options)
                self.simulation._act(carrier, "take_meat", situation)
            self.assertEqual(self.simulation.meat_piles[(5, 5)], 1)
            _, options, situation = self.simulation._sense(carrier)
            self.assertNotIn(ACTIONS.index("take_meat"), options)  # no room for more
            self.simulation._act(carrier, "drop_meat", situation)
            self.assertEqual(self.simulation.meat_piles[(5, 5)], 2)
            other.hunger = 80
            _, _, situation = self.simulation._sense(other)
            self.simulation._act(other, "eat_pile", situation)
            self.assertEqual(self.simulation.meat_piles[(5, 5)], 1)  # the pile that fills it more
            self.assertEqual(self.simulation.fruit_piles[(8, 5)], 2)
            self.assertLess(other.hunger, 80)
            carried = carrier.carried_meat
            carrier.health = 0
            self.simulation._die(carrier, "killed")  # what it carried falls where it died
            self.assertEqual(self.simulation.meat_piles[(5, 5)], 1 + carried)
            self.assertEqual(carrier.carried_meat, 0)

    def test_an_elder_gives_a_willing_student_a_copy_of_its_brain_once(self):
        with patch.object(simulation_module, "ACTIVE_SHARE", 1.0), patch.object(simulation_module, "STUDENT_TRUST", 0.0):
            elder = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
            student = self.simulation._add_agent(encode_dna("grazer", intellect=4), 6, 5)
            dull = self.simulation._add_agent(encode_dna("grazer", intellect=3), 5, 6)
            elder.age, student.age, dull.age = int(simulation_module.AGEING * elder.lifespan) + 1, 10, 10
            shape = student.brain.depth, student.brain.width
            senses, options, situation = self.simulation._sense(elder)
            self.assertIn(ACTIONS.index("teach"), options)
            self.simulation._teach(elder, situation["student"])
            self.assertEqual(student.taught_by, elder.identifier)
            self.assertLess(dull.taught_by, 0)
            self.assertEqual((student.brain.depth, student.brain.width), shape)
            self.assertIsNot(student.brain, elder.brain)
            self.assertNotIn(ACTIONS.index("teach"), self.simulation._sense(elder)[1])

    def test_a_grown_animal_feeds_the_hungriest_infant_of_its_kind_close_by(self):
        from tools.Simulation import NURSING_LIMIT
        adult = self.simulation._add_agent(encode_dna("grazer", size=4), 5, 5)
        adult.age = round(adult.lifespan / 2)
        hungry = self.simulation._add_agent(encode_dna("grazer", size=4), 6, 5)
        fed = self.simulation._add_agent(encode_dna("grazer", size=4), 5, 6)
        stranger = self.simulation._add_agent(encode_dna("omnivore", size=4), 4, 5)  # another species: not its to feed
        far = self.simulation._add_agent(encode_dna("grazer", size=4), 10, 10)
        self.simulation._index_cells()
        self.assertTrue(all(young.infant for young in (hungry, fed, stranger, far)) and not adult.infant)
        hungry.hunger, fed.hunger, stranger.hunger, far.hunger = 60, 20, 90, 99
        adult.hunger = 10
        self.simulation._nurse(adult)
        self.assertAlmostEqual(hungry.hunger, 60 - hungry.burn)  # the hungriest close by, a turn's burn
        self.assertEqual((fed.hunger, stranger.hunger, far.hunger), (20, 90, 99))
        self.assertAlmostEqual(adult.hunger, 10 + hungry.burn * hungry.stomach / adult.stomach)  # from its own stomach
        adult.hunger = NURSING_LIMIT - 0.01  # too hungry itself
        self.simulation._nurse(adult)
        self.assertAlmostEqual(hungry.hunger, 60 - hungry.burn)
        self.simulation._nurse(hungry)  # an infant feeds no one
        self.assertEqual(fed.hunger, 20)

    def test_an_infant_keeps_close_to_its_kind_even_a_loners(self):
        dna = encode_dna("omnivore", empathy=7, patience=7, sight=3)
        infant = self.simulation._add_agent(dna, 2, 5)
        grown = [self.simulation._add_agent(dna, x, 5) for x in (4, 5)]
        for adult in grown:
            adult.age = round(adult.lifespan / 2)
        self.simulation._index_cells()
        self.assertTrue(self.simulation._herd_mate(infant, grown[0]))  # a solitary omnivore's infant herds with its kind
        self.assertFalse(self.simulation._herd_mate(grown[0], grown[1]))  # though grown omnivores still don't
        self.assertIn(ACTIONS.index("herd"), self.simulation._sense(infant)[1])  # two cells off their middle: it herds


@patch("tools.Simulation.FEEBLE_YOUTH", 0.1)
class OmnivoresLastResortTests(unittest.TestCase):
    def setUp(self):
        self.simulation = Simulation(width=20, height=20, population=0, seed=3)
        self.simulation.grass.clear()

    def test_an_omnivore_hunts_predators_only_with_no_other_food_near(self):
        hunter = self.simulation._add_agent(encode_dna("omnivore", size=7, strength=7, weapons=7), 10, 10)
        hunter.age = round(hunter.lifespan / 2)
        target = self.simulation._add_agent(encode_dna("predator", size=0), 11, 10)
        target.age = round(target.lifespan / 2)  # grown: no infant to guard
        self.simulation._index_cells()
        self.simulation._survey(hunter)
        self.assertTrue(Simulation._is_prey(hunter, target))  # nothing else to eat: a predator will do
        self.simulation.grass[(13, 10)] = 1  # a grassy cell near
        self.simulation._survey(hunter)
        self.assertFalse(Simulation._is_prey(hunter, target))
        del self.simulation.grass[(13, 10)]
        self.simulation._add_agent(encode_dna("plant"), 10, 14)  # or a plant
        self.simulation._index_cells()
        self.simulation._survey(hunter)
        self.assertFalse(Simulation._is_prey(hunter, target))

    def test_a_grown_predator_guards_the_infants_of_its_kind(self):
        hunter = self.simulation._add_agent(encode_dna("omnivore", size=7, strength=7, weapons=7), 10, 10)
        hunter.age = round(hunter.lifespan / 2)
        infant = self.simulation._add_agent(encode_dna("predator", size=0), 11, 10)
        self.simulation._index_cells()
        self.simulation._survey(hunter)
        self.assertTrue(infant.infant and not infant.guarded and Simulation._is_prey(hunter, infant))  # alone: prey
        parent = self.simulation._add_agent(infant.dna, 12, 11)
        parent.age = round(parent.lifespan / 2)
        self.simulation._index_cells()
        self.assertTrue(infant.guarded and not parent.guarded)
        self.assertFalse(Simulation._is_prey(hunter, infant))  # guarded: prey to no one


class TieTests(unittest.TestCase):
    def test_ties_between_targets_equally_near_favour_no_side(self):
        simulation = Simulation(12, 12, 0, 3)
        simulation.grass = {(4, 5): 1, (6, 5): 1}  # west and east, one step each
        grazers = [simulation._add_agent(encode_dna("grazer"), 5, 5) for _ in range(4)]
        self.assertEqual({simulation._nearest_grass(grazer, 3)[0] for grazer in grazers}, {4, 6})
        self.assertEqual(len({simulation.tie_side(grazer) for grazer in grazers}), 4)  # every pairing of the sides
        simulation.grass = {(5, 4): 1, (5, 6): 1}  # north and south
        self.assertEqual({simulation._nearest_grass(grazer, 3)[1] for grazer in grazers}, {4, 6})


class FeedingTests(unittest.TestCase):
    def test_a_parent_feeds_its_hungry_infants_within_its_sight_full_at_no_cost_and_is_glad_of_it(self):
        with patch("tools.Simulation.FEEBLE_YOUTH", 1 / 30):  # infants again
            world = Simulation(30, 30, population=0, seed=1)
            parent = world._add_agent(encode_dna("grazer"), 10, 10)
            hungry = world._add_agent(encode_dna("grazer"), 11, 10)
            peckish = world._add_agent(encode_dna("grazer"), 10, 11)
            stranger = world._add_agent(encode_dna("grazer"), 9, 10)
            parent.age, parent.children = int(parent.lifespan / 2), 2
            hungry.mother = peckish.mother = parent.identifier
            for young in (hungry, peckish, stranger):
                young.age = 0
            hungry.hunger, peckish.hunger, stranger.hunger, parent.hunger, parent.reward = 80, 10, 90, 40, 0.0
            world._index_cells()
            options, situation = world._sense(parent)[1:]
            self.assertIn(ACTIONS.index("feed_young"), options)
            world._act(parent, "feed_young", situation)
            self.assertEqual((hungry.hunger, peckish.hunger, stranger.hunger, parent.hunger), (0, 0, 90, 40))  # its own, at no cost
            self.assertAlmostEqual(parent.reward,
                                   simulation_module.FEEDING_JOY * (0.5 + parent.feeling("empathy")) * 0.9)
            self.assertEqual(parent.last_action, "fed its young")
            self.assertNotIn(ACTIONS.index("feed_young"), world._sense(parent)[1])  # none hungry now


class CallTests(unittest.TestCase):
    """Calls made alongside actions, and heard by those within their reach, as the C++ version's tests."""

    def test_addressing_goes_beside_one_it_knows_and_says_its_call_to_that_one_alone_heard_over_louder_calls(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        speaker = world._add_agent(encode_dna("grazer"), 10, 10)
        kin_stranger = world._add_agent(encode_dna("grazer"), 11, 10)  # nearer, but unknown
        friend = world._add_agent(encode_dna("grazer"), 10, 12)  # further, but known
        speaker.known.append(sm.Acquaintance(friend.identifier, sm.REGARD_STRONG, 0))
        world._index_cells()
        options, situation = world._sense(speaker)[1:]
        self.assertIn(ACTIONS.index("address"), options)
        self.assertIs(situation["addressee"], friend)  # one it knows before a nearer stranger
        world._act(speaker, "address", situation)
        self.assertEqual(abs(speaker.x - friend.x) + abs(speaker.y - friend.y), 1)  # beside it, no nearer
        self.assertEqual(speaker.address_to, friend.identifier)
        self.assertEqual(speaker.last_action, "spoke to one")
        # Its call, said that turn, heard the next: by the one addressed alone, over a louder call close by.
        shouter = world._add_agent(encode_dna("grazer", size=7), friend.x + 1, friend.y)
        bystander = world._add_agent(encode_dna("grazer"), speaker.x - 1, speaker.y)
        world._index_cells()
        speaker.call, speaker.sounds = FIRST_CALL + 1, [3, -1]
        speaker.call_turn = speaker.address_turn = world.turn - 1
        shouter.call, shouter.call_turn = FIRST_CALL + 4, world.turn - 1
        senses, _, heard_situation = world._sense(friend)
        heard = dict(zip(SENSES, senses))
        self.assertEqual(heard["addressed"], 1.0)
        self.assertAlmostEqual(heard["heard_call_2"], 0.5)
        self.assertAlmostEqual(heard["heard_call_4"], 0.5)  # its second sound
        self.assertEqual((heard["heard_first_2"], heard["heard_first_5"]), (1.0, 0.0))  # the whisper, not the shout
        self.assertIs(heard_situation["loudest_from"], speaker)
        self.assertIs(heard_situation["heard_from"], speaker)
        senses, _, overheard_situation = world._sense(bystander)  # right beside the speaker, yet it hears only the shout
        overheard = dict(zip(SENSES, senses))
        self.assertEqual((overheard["addressed"], overheard["heard_call_2"]), (0.0, 0.0))
        self.assertIs(overheard_situation["loudest_from"], shouter)
        speaker.address_to = -1  # had it not come beside its friend, none would hear it
        senses, _, missed = world._sense(friend)
        self.assertEqual(dict(zip(SENSES, senses))["addressed"], 0.0)
        self.assertIs(missed["loudest_from"], shouter)
        del kin_stranger

    def test_learning_a_word_spoken_to_alone_by_one_who_pointed_a_curious_one_may_say_it_back(self):
        world = Simulation(width=40, height=40, population=0, seed=3)
        speaker = world._add_agent(encode_dna("grazer"), 10, 10)
        learner = world._add_agent(encode_dna("grazer"), 12, 10)
        learner.mind["curiosity"] = 7  # curious to the full: always offered
        world._index_cells()
        speaker.call, speaker.sounds = FIRST_CALL + 2, [0, -1]
        speaker.call_turn = speaker.address_turn = world.turn - 1
        speaker.address_to = learner.identifier
        speaker.point, speaker.point_turn = 4, world.turn - 1
        options, situation = world._sense(learner)[1:]
        self.assertIn(ACTIONS.index("learn"), options)
        self.assertIs(situation["learn_by"], speaker)
        self.assertEqual(situation["learn_thing"], 4)
        world._act(learner, "learn", situation)
        self.assertEqual(learner.last_action, "said a word back")
        self.assertEqual(learner.address_to, speaker.identifier)  # said to the speaker alone
        self.assertEqual(abs(learner.x - speaker.x) + abs(learner.y - speaker.y), 1)
        speaker.point_turn = world.turn - 5  # a word with no finger to it: nothing to guess at
        self.assertNotIn(ACTIONS.index("learn"), world._sense(learner)[1])

    @patch.object(simulation_module, "CALL_PRICE", 0.0)  # the price of calling aside, so the gain shows alone
    def test_learning_a_word_a_right_guess_is_worth_the_learn_gain_to_both_a_wrong_one_nothing(self):
        from tools.Brain import POINT, call_output
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        speaker = world._add_agent(encode_dna("grazer"), 10, 10)
        learner = world._add_agent(encode_dna("grazer"), 11, 10)
        world._index_cells()
        learner.learn_turn, learner.learn_from, learner.learn_correct = world.turn - 1, speaker.identifier, True
        plans = [(agent, world._sense(agent)[0], None, None) for agent in (speaker, learner)]
        world._gauge_understanding(plans)
        minds = sm.minds_met(learner, speaker)  # each one's intellect, at least 1, multiplied
        self.assertAlmostEqual(learner.learn_gain, sm.LEARN_GAIN * sm.LEARN_MATCH * minds)  # it read no finger: the least a right guess counts
        self.assertAlmostEqual(speaker.learn_bonus, sm.LEARN_GAIN * sm.LEARN_MATCH * minds)
        learner.learn_correct = False
        world._gauge_understanding(plans)
        self.assertEqual(speaker.learn_bonus, 0.0)  # a wrong guess: nothing
        learner.learn_correct = True
        world._gauge_understanding(plans)
        speaker.mind["intellect"] = 7  # one that learns, whatever the tests' rules
        speaker.call_senses, speaker.call_outputs = plans[0][1], [call_output(FIRST_CALL + 2), -1, -1]
        speaker.held_call_target, speaker.held_point, speaker.held_learn = 0.0, 4, 0.0
        speaker.understood_sum, speaker.understood_count, speaker.call_held = 0.0, 1, True
        lessons = world._settled_call(speaker)
        by_output = {output: target for _, output, target, _ in lessons}
        gain = speaker.learn_bonus  # as worked out when the guess was judged, by both minds as they were then
        self.assertGreater(gain, 0.0)
        self.assertAlmostEqual(by_output[call_output(FIRST_CALL + 2)], sm.limited_value(gain))
        self.assertAlmostEqual(by_output[POINT + 4], sm.limited_value(gain))

    def test_trying_again_a_word_said_to_one_alone_and_not_answered_right_may_be_said_again_up_to_the_retries(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        speaker = world._add_agent(encode_dna("grazer"), 10, 10)
        listener = world._add_agent(encode_dna("grazer"), 11, 10)
        world._index_cells()
        speaker.word_turn = speaker.address_turn = world.turn - 2  # its word, said to the listener alone two turns ago
        speaker.address_to, speaker.word_call, speaker.word_sounds, speaker.word_point = listener.identifier, FIRST_CALL + 1, [2, -1], 5
        options, situation = world._sense(speaker)[1:]
        self.assertIs(situation["retry_to"], listener)
        self.assertIs(situation["addressee"], listener)  # whom it would address is the one it is teaching
        self.assertIn(ACTIONS.index("address"), options)
        listener.learn_turn, listener.learn_from, listener.learn_correct = world.turn - 1, speaker.identifier, True
        self.assertIsNone(world._sense(speaker)[2]["retry_to"])  # answered with a right guess
        listener.learn_correct = False
        self.assertIs(world._sense(speaker)[2]["retry_to"], listener)  # a wrong guess: it tries again
        speaker.word_tries = sm.ADDRESS_RETRIES
        self.assertIsNone(world._sense(speaker)[2]["retry_to"])  # tried as often as it may

    def test_the_lexicon_a_word_agreed_by_a_right_guess_goes_into_both_lexicons_and_those_of_its_kind_who_saw_it(self):
        world = Simulation(width=40, height=40, population=0, seed=3)
        speaker = world._add_agent(encode_dna("grazer"), 10, 10)
        learner = world._add_agent(encode_dna("grazer"), 11, 10)
        onlooker = world._add_agent(encode_dna("grazer"), 13, 10)
        far_off = world._add_agent(encode_dna("grazer"), 35, 35)
        world._index_cells()
        learner.learn_turn, learner.learn_from, learner.learn_correct = world.turn - 1, speaker.identifier, True
        learner.learn_call, learner.learn_sounds, learner.learn_thing = FIRST_CALL + 2, [1, -1], 5
        plans = [(agent, world._sense(agent)[0], None, None) for agent in (speaker, learner, onlooker, far_off)]
        world._gauge_understanding(plans)
        for one in (learner, speaker, onlooker):
            self.assertEqual(len(one.lexicon), 1)
            self.assertEqual(one.lexicon[0][:4], [FIRST_CALL + 2, 1, -1, 5])
        self.assertEqual(far_off.lexicon, [])  # out of sight: it saw nothing
        tally = world.lexicon_tally[speaker.species]
        self.assertEqual((tally["agreed"], tally["witnessed"]), (2, 1))
        world._gauge_understanding(plans)  # the same word for the same thing again: held the more surely
        self.assertEqual(len(learner.lexicon), 1)
        self.assertEqual(learner.lexicon[0][5], 1)

    def test_dialects_and_trust_another_lineage_is_felt_less_and_a_speaker_trusted_as_its_words_prove_true(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        hearer = world._add_agent(encode_dna("grazer"), 10, 10)
        kin = world._add_agent(encode_dna("grazer"), 11, 10)
        far = world._add_agent(encode_dna("grazer", size=7, speed=1), 12, 10)
        predator = world._add_agent(encode_dna("predator"), 13, 10)
        self.assertGreater(sm.ring_difference(hearer.dna, far.dna), sm.DIALECT_DIFFERENCE)
        self.assertFalse(sm.other_dialect(hearer, kin))
        self.assertTrue(sm.other_dialect(hearer, far))
        self.assertFalse(sm.other_dialect(hearer, predator))
        self.assertAlmostEqual(sm.word_weight(hearer, kin), 1.0)
        self.assertAlmostEqual(sm.word_weight(hearer, far), sm.DIALECT_HEED)
        for _ in range(20):
            sm.judge_speaker(hearer, kin.identifier, True)
            sm.judge_speaker(hearer, far.identifier, False)
        self.assertGreater(sm.trust_in(hearer, kin.identifier), 0.9)
        self.assertLess(sm.trust_in(hearer, far.identifier), 0.1)
        self.assertGreater(sm.word_weight(hearer, kin), 1.4)
        self.assertEqual(sm.trust_in(hearer, predator.identifier), 0.5)
        for other in range(100, 100 + 2 * sm.TRUST_SLOTS):
            sm.judge_speaker(hearer, other, True)
        self.assertIn(100 + 2 * sm.TRUST_SLOTS - 1, hearer.trust_who)

    def test_voices_the_same_sounds_from_another_species_are_another_word_held_in_its_voice(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        grazer = world._add_agent(encode_dna("grazer"), 10, 10)
        kin = world._add_agent(encode_dna("grazer"), 11, 10)
        predator = world._add_agent(encode_dna("predator"), 12, 10)
        world.accord(grazer, predator, FIRST_CALL + 2, [1, -1], 6)  # a predator's word, learnt in its growl
        self.assertEqual(len(grazer.lexicon), 1)
        self.assertEqual(sm.voice_of(grazer.lexicon[0]), 3)
        world.accord(grazer, kin, FIRST_CALL + 2, [1, -1], 9)  # the same sounds from its own kind: another word, no clash
        self.assertEqual(len(grazer.lexicon), 2)
        self.assertEqual(sm.voice_of(grazer.lexicon[1]), -1)
        key = sm.word_key(FIRST_CALL + 2, [1, -1])
        self.assertEqual(sm.heard_key(grazer, kin, key), key)
        self.assertEqual(sm.heard_key(grazer, predator, key), key + sm.WORD_KEYS * 3)
        self.assertEqual(sm.heard_key(grazer, predator, key) % sm.WORD_KEYS, key)  # said, it is in the grazer's own voice

    def test_the_lexicon_a_word_held_is_changed_only_by_a_friend_or_family_member_regarded_more_than_whoever_settled_it(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        learner = world._add_agent(encode_dna("grazer"), 10, 10)
        stranger = world._add_agent(encode_dna("grazer"), 11, 10)
        acquaintance = world._add_agent(encode_dna("grazer"), 12, 10)
        friend = world._add_agent(encode_dna("grazer"), 13, 10)
        learner.known.append(sm.Acquaintance(acquaintance.identifier, 0.2, 0))
        learner.known.append(sm.Acquaintance(friend.identifier, 0.9, 0))
        learner.lexicon.append([FIRST_CALL + 1, -1, -1, 6, 0.4, 3])  # settled with one it regarded at 0.4
        world.accord(learner, stranger, FIRST_CALL + 3, [-1, -1], 6)  # a stranger's word for the same thing: refused
        self.assertEqual(learner.lexicon[0][0], FIRST_CALL + 1)
        world.accord(learner, acquaintance, FIRST_CALL + 3, [-1, -1], 6)  # a friend, but regarded less
        self.assertEqual(learner.lexicon[0][0], FIRST_CALL + 1)
        world.accord(learner, acquaintance, FIRST_CALL + 1, [-1, -1], 9)  # the same word for another thing: refused too
        self.assertEqual([w[3] for w in learner.lexicon], [6])
        world.accord(learner, friend, FIRST_CALL + 3, [-1, -1], 6)  # a friend regarded more: it changes its mind
        self.assertEqual(len(learner.lexicon), 1)
        self.assertEqual(learner.lexicon[0][0], FIRST_CALL + 3)
        self.assertAlmostEqual(learner.lexicon[0][4], 0.9)
        tally = world.lexicon_tally[learner.species]
        self.assertEqual((tally["refused"], tally["overridden"]), (3, 1))
        world.accord(learner, stranger, FIRST_CALL + 4, [0, -1], 2)  # a new word for a new thing: any one may teach it
        self.assertEqual(len(learner.lexicon), 2)

    def test_the_lexicon_full_it_forgets_the_word_used_least_and_a_newborn_starts_with_a_share_of_its_parents_words(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        parent = world._add_agent(encode_dna("grazer"), 10, 10)
        teacher = world._add_agent(encode_dna("grazer"), 11, 10)
        child = world._add_agent(encode_dna("grazer"), 12, 10)
        parent.mind["intellect"] = 0.0  # room for LEXICON_SIZE words
        room = Simulation.lexicon_capacity(parent)
        self.assertEqual(room, sm.LEXICON_SIZE)
        for thing in range(room):
            world.accord(parent, teacher, FIRST_CALL + thing % 5, [thing // 5, -1], thing)
        self.assertEqual(len(parent.lexicon), room)
        for word in parent.lexicon:
            word[5] = 10 + word[3]
        parent.lexicon[1][5] = 0  # the least used
        world.accord(parent, teacher, FIRST_CALL, [4, 4], 15)
        self.assertEqual(len(parent.lexicon), room)
        self.assertNotIn(1, [w[3] for w in parent.lexicon])
        child.mother = parent.identifier
        world.inherit_words(child, parent)
        self.assertEqual(len(child.lexicon), int(sm.LEXICON_INHERIT * room + 0.5))
        self.assertEqual(child.lexicon[0][3], room - 1)  # the most used first
        self.assertAlmostEqual(child.lexicon[0][4], sm.LEXICON_FAMILY)

    def test_deed_words_hearing_one_it_holds_it_senses_the_deed_and_doing_it_is_doing_as_said(self):
        from tools.Brain import ACTIONS, MEANT_DEED_SENSE, POINT_SELF_THING
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        caller = world._add_agent(encode_dna("grazer"), 10, 10)
        hearer = world._add_agent(encode_dna("grazer"), 12, 10)
        world._index_cells()
        flee, rest = ACTIONS.index("flee"), ACTIONS.index("rest")
        hearer.deeds.append([FIRST_CALL + 4, 1, 1, flee, 0.5, 0])
        caller.call, caller.sounds, caller.call_turn, caller.last_choice = FIRST_CALL + 4, [1, 1], world.turn - 1, rest
        senses, _, _ = world._sense(hearer)
        self.assertEqual(senses[MEANT_DEED_SENSE + flee], 1.0)
        self.assertEqual(senses[MEANT_DEED_SENSE + rest], 0.0)
        self.assertEqual(hearer.meant_deed, flee)
        self.assertTrue(hearer.meant_by_deed)
        hearer.close_turn = hearer.meant_turn = world.turn - 1
        hearer.last_choice, hearer.meant_liked = flee, False
        _, _, situation = world._sense(hearer)
        self.assertTrue(hearer.judged_by_deed and hearer.acted_same and not hearer.heeded)
        self.assertAlmostEqual(situation["word_reward"], sm.LEXICON_ACT)
        world.accord(hearer, caller, FIRST_CALL + 1, [-1, -1], POINT_SELF_THING, False, rest)
        self.assertEqual(len(hearer.deeds), 2)
        self.assertEqual(hearer.lexicon, [])

    def test_deed_words_one_addressed_choosing_to_speak_says_the_word_back_as_it_acts(self):
        from tools.Brain import ACTIONS, CALLS, POINT_SELF_THING, call_output
        world = Simulation(width=40, height=40, population=0, seed=3)
        speaker = world._add_agent(encode_dna("grazer"), 10, 10)
        learner = world._add_agent(encode_dna("grazer"), 11, 10)
        world._index_cells()
        rest = ACTIONS.index("rest")
        echoes = right = 0
        for _ in range(40):
            if learner.deeds:
                break
            speaker.call, speaker.sounds = FIRST_CALL + 2, [0, -1]
            speaker.call_turn = speaker.address_turn = world.turn
            speaker.address_to = learner.identifier
            speaker.point, speaker.point_one, speaker.point_turn = POINT_SELF_THING, rest, world.turn
            for action in range(len(ACTIONS)):
                learner.brain.output_biases[action] = 50.0 if action == rest else -50.0
            for call in range(len(CALLS)):
                learner.brain.output_biases[call_output(call)] = 50.0 if call >= FIRST_CALL else -50.0
            world.advance()
            if not learner.alive or not speaker.alive:
                break
            if learner.echo_turn == world.turn:
                echoes += 1
                self.assertEqual(learner.last_call, FIRST_CALL + 2)  # the word, said back
                right += learner.learn_correct
        self.assertGreater(echoes, 0)
        self.assertGreater(right, 0)
        self.assertTrue(learner.deeds and learner.deeds[0][3] == rest)
        self.assertTrue(any(word[3] == rest for word in speaker.deeds))

    def test_two_words_a_second_word_is_heard_and_a_name_with_a_deed_word_is_an_order_for_the_one_named(self):
        from tools.Brain import ACTIONS, MEANT_DEED_SENSE, NAMED_SENSE, utterance2_sense, word2_output
        world = Simulation(width=40, height=40, population=0, seed=3)
        caller = world._add_agent(encode_dna("grazer"), 10, 10)
        hearer = world._add_agent(encode_dna("grazer"), 12, 10)
        other = world._add_agent(encode_dna("grazer"), 13, 11)
        world._index_cells()
        flee = ACTIONS.index("flee")
        hearer.deeds.append([FIRST_CALL + 4, 1, -1, flee, 0.5, 0])
        hearer.names.append([FIRST_CALL + 2, -1, -1, other.identifier, 0.5, 0])
        hearer.own_call, hearer.own_sounds = FIRST_CALL + 3, [0, 0]
        caller.call_turn = world.turn - 1
        caller.call, caller.sounds, caller.call2, caller.sounds2 = FIRST_CALL, [-1, -1], FIRST_CALL + 4, [1, -1]
        senses, _, _ = world._sense(hearer)
        self.assertEqual(senses[utterance2_sense(0, 4)], 1.0)
        self.assertEqual(senses[utterance2_sense(1, 1)], 1.0)
        self.assertEqual(senses[MEANT_DEED_SENSE + flee], 1.0)
        self.assertFalse(hearer.meant_for_other)
        caller.call = FIRST_CALL + 2
        senses, _, _ = world._sense(hearer)
        self.assertEqual(senses[NAMED_SENSE], 1.0)
        self.assertTrue(hearer.meant_for_other and not hearer.meant_for_me)
        caller.call, caller.sounds = FIRST_CALL + 3, [0, 0]
        senses, _, _ = world._sense(hearer)
        self.assertEqual(senses[NAMED_SENSE + 3], 1.0)
        self.assertTrue(hearer.meant_for_me and not hearer.meant_for_other)
        caller.last_call, caller.last_sounds, caller.last_call2 = FIRST_CALL + 1, [-1, -1], -1
        self.assertEqual(Simulation._utterance2_outputs(caller), [word2_output(0, -1), -1, -1])
        caller.last_call2, caller.last_sounds2 = FIRST_CALL + 2, [3, -1]
        self.assertEqual(Simulation._utterance2_outputs(caller), [word2_output(0, 2), word2_output(1, 3), word2_output(2, -1)])

    def test_names_a_mother_names_her_newborn_with_her_last_call_and_family_in_sight_learn_it(self):
        world = Simulation(width=40, height=40, population=0, seed=3)
        mother = world._add_agent(encode_dna("grazer"), 10, 10)
        sister = world._add_agent(encode_dna("grazer"), 12, 10)
        child = world._add_agent(encode_dna("grazer"), 11, 10)
        twin = world._add_agent(encode_dna("grazer"), 11, 11)
        sister.mother = child.mother = twin.mother = mother.identifier
        world._index_cells()
        mother.last_call, mother.last_sounds = FIRST_CALL + 3, [1, -1]
        world.name_at_birth(child, mother)
        self.assertEqual((child.own_call, child.own_sounds), (FIRST_CALL + 3, [1, -1]))
        self.assertEqual([name[3] for name in mother.names], [child.identifier])
        self.assertEqual([name[3] for name in sister.names], [child.identifier])
        world.name_at_birth(twin, mother)  # taken: another
        self.assertNotEqual((twin.own_call, twin.own_sounds), (child.own_call, child.own_sounds))
        self.assertEqual(len(mother.names), 2)

    def test_names_hearing_a_name_it_holds_it_senses_that_one_and_its_own_name(self):
        from tools.Brain import NAMED_SENSE
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        caller = world._add_agent(encode_dna("grazer"), 10, 10)
        hearer = world._add_agent(encode_dna("grazer"), 12, 10)
        named = world._add_agent(encode_dna("grazer"), 14, 10)
        world._index_cells()
        hearer.names.append([FIRST_CALL + 1, 2, -1, named.identifier, 0.5, 0])
        caller.call, caller.sounds, caller.call_turn = FIRST_CALL + 1, [2, -1], world.turn - 1
        senses, _, _ = world._sense(hearer)
        self.assertEqual(senses[NAMED_SENSE], 1.0)
        self.assertGreater(senses[NAMED_SENSE + 1], 0.0)
        self.assertEqual(senses[NAMED_SENSE + 3], 0.0)
        self.assertEqual(hearer.called_one, named.identifier)
        hearer.own_call, hearer.own_sounds = FIRST_CALL + 1, [2, -1]
        senses, _, _ = world._sense(hearer)
        self.assertEqual(senses[NAMED_SENSE + 3], 1.0)
        hearer.close_turn = hearer.called_turn = world.turn - 1
        hearer.called_close, hearer.meant_turn = 0.0, -1
        _, _, situation = world._sense(hearer)
        self.assertTrue(hearer.name_heeded)
        self.assertAlmostEqual(situation["word_reward"], sm.LEXICON_HEED)

    def test_gossip_a_name_heard_from_one_trusted_shares_the_callers_regard_for_that_one_alone(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        caller = world._add_agent(encode_dna("grazer"), 10, 10)
        hearer = world._add_agent(encode_dna("grazer"), 12, 10)
        named = world._add_agent(encode_dna("grazer"), 14, 10)
        world._index_cells()
        hearer.names.append([FIRST_CALL + 1, 2, -1, named.identifier, 0.5, 0])
        hearer.mind["sociability"] = sm.TRAIT_MAX
        hearer.known.append(sm.Acquaintance(caller.identifier, 1.0, 0))
        caller.known.append(sm.Acquaintance(named.identifier, -0.8, 0))
        caller.call, caller.sounds, caller.call_turn, caller.call_urgency = FIRST_CALL + 1, [2, -1], world.turn - 1, 1.0
        world._think_all([hearer])
        self.assertEqual(hearer.called_one, named.identifier)
        found = next(one for one in hearer.known if one.identifier == named.identifier)
        self.assertLess(found.regard, 0.0)
        self.assertGreater(found.regard, -0.8)
        self.assertFalse(any(one.regard < 0 for one in hearer.factions))  # of that one alone: its colour not soured (it may mate as it acts)
        self.assertEqual(world.gossip_tally["grazer"]["heard"], 1)
        self.assertEqual(world.gossip_tally["grazer"]["ill"], 1)

    def test_names_full_the_dead_are_forgotten_first_and_the_one_pointed_at_is_in_sight(self):
        from tools.Brain import POINT_ONE_THING
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        holder = world._add_agent(encode_dna("grazer"), 10, 10)
        teacher = world._add_agent(encode_dna("grazer"), 11, 10)
        holder.mind["intellect"] = 0.0
        room = Simulation.names_capacity(holder)
        self.assertEqual(room, sm.NAMES_SIZE)
        others = [world._add_agent(encode_dna("grazer"), 13 + at, 12) for at in range(room)]
        world._index_cells()
        for at in range(room):
            world.accord(holder, teacher, FIRST_CALL + at, [-1, -1], POINT_ONE_THING, False, others[at].identifier)
        self.assertEqual(len(holder.names), room)
        for name in holder.names:
            name[5] = 5
        others[2].health = 0
        newcomer = world._add_agent(encode_dna("grazer"), 10, 12)
        world._index_cells()
        world.accord(holder, teacher, FIRST_CALL, [3, -1], POINT_ONE_THING, False, newcomer.identifier)
        self.assertEqual(len(holder.names), room)
        self.assertNotIn(others[2].identifier, [name[3] for name in holder.names])
        self.assertEqual(world.one_to_point_at(holder, -1), newcomer.identifier)
        self.assertEqual(world.one_to_point_at(holder, teacher.identifier), teacher.identifier)

    def test_the_lexicon_hearing_a_word_it_holds_it_senses_what_is_meant(self):
        from tools.Brain import OUTSIDE_SENSES
        world = Simulation(width=40, height=40, population=0, seed=3)
        caller = world._add_agent(encode_dna("grazer"), 10, 10)
        hearer = world._add_agent(encode_dna("grazer"), 12, 10)
        world._index_cells()
        hearer.lexicon.append([FIRST_CALL + 2, 0, -1, 4, 0.5, 0])
        caller.call, caller.sounds, caller.call_turn = FIRST_CALL + 2, [0, -1], world.turn - 1
        senses, _, situation = world._sense(hearer)
        heard = dict(zip(SENSES, senses))
        self.assertEqual(heard["meant"], 1.0)
        self.assertEqual(heard["meant_closeness"], senses[OUTSIDE_SENSES[4]])
        self.assertEqual(situation["meant"], 4)
        caller.sounds = [1, -1]  # another word: not one it holds
        senses, _, situation = world._sense(hearer)
        self.assertEqual(dict(zip(SENSES, senses))["meant"], 0.0)
        self.assertEqual(situation["meant"], -1)

    def test_heeding_a_word_nearer_next_turn_is_felt_and_more_for_going_the_way_its_life_found_good_and_doing_as_the_speaker_did(self):
        from tools.Brain import ACTIONS
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        caller = world._add_agent(encode_dna("grazer"), 10, 10)
        hearer = world._add_agent(encode_dna("grazer"), 12, 10)
        world._index_cells()
        hearer.lexicon.append([FIRST_CALL + 2, 0, -1, 7, 0.5, 0])  # its word for the herd
        rest, flee = ACTIONS.index("rest"), ACTIONS.index("flee")
        caller.call, caller.sounds, caller.call_turn, caller.prior_choice = FIRST_CALL + 2, [0, -1], world.turn - 1, rest
        _, _, situation = world._sense(hearer)
        self.assertEqual(situation["meant"], 7)
        self.assertEqual((hearer.meant_turn, hearer.meant_deed), (world.turn, rest))
        self.assertEqual(situation["word_reward"], 0.0)
        hearer.close_turn = hearer.meant_turn = world.turn - 1
        hearer.meant_close = hearer.was_close[7] - 0.2
        hearer.nearer_comfort[7], hearer.farther_comfort[7] = 1.0, 0.0
        hearer.last_choice = rest
        _, _, situation = world._sense(hearer)
        self.assertTrue(hearer.heeded and hearer.acted_good and hearer.acted_same)
        self.assertAlmostEqual(situation["word_reward"], sm.LEXICON_HEED + 2 * sm.LEXICON_ACT)
        hearer.close_turn = hearer.meant_turn = world.turn - 1
        hearer.meant_close = hearer.was_close[7] - 0.2
        hearer.nearer_comfort[7] = -1.0
        hearer.last_choice = flee
        _, _, situation = world._sense(hearer)
        self.assertAlmostEqual(situation["word_reward"], sm.LEXICON_HEED)
        hearer.close_turn = hearer.meant_turn = world.turn - 1
        hearer.meant_close = hearer.was_close[7] + 0.2
        _, _, situation = world._sense(hearer)
        self.assertAlmostEqual(situation["word_reward"], sm.LEXICON_ACT)

    def test_sense_of_duty_scales_with_bonds_falls_with_dominance_and_colours_doing_as_told(self):
        from tools.Brain import ACTIONS
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        hearer = world._add_agent(encode_dna("grazer"), 12, 10)
        hearer.mind["loyalty"] = hearer.mind["kinship"] = hearer.mind["sociability"] = 7.0
        hearer.mind["dominance"] = 0.0
        self.assertAlmostEqual(Simulation.duty(hearer), 7.0)
        hearer.mind["dominance"] = 7.0
        self.assertAlmostEqual(Simulation.duty(hearer), 0.0)
        hearer.mind["dominance"] = 0.0
        hearer.mind["loyalty"] = hearer.mind["kinship"] = hearer.mind["sociability"] = 1.0
        self.assertAlmostEqual(Simulation.duty(hearer), 1.0)
        hearer.mind["loyalty"] = hearer.mind["kinship"] = hearer.mind["sociability"] = 7.0
        world._index_cells()
        rest = ACTIONS.index("rest")
        for dominance, liked, expected in ((0.0, True, sm.LEXICON_ACT * (1 + sm.DUTY_FELT * 6)),
                                           (7.0, True, sm.LEXICON_ACT * (1 - sm.DUTY_FELT)), (7.0, False, sm.LEXICON_ACT)):
            hearer.mind["dominance"] = dominance
            hearer.close_turn = hearer.meant_turn = world.turn - 1
            hearer.meant_thing, hearer.meant_close = 7, hearer.was_close[7]
            hearer.meant_deed = hearer.last_choice = rest
            hearer.meant_liked = liked
            _, _, situation = world._sense(hearer)
            self.assertEqual(hearer.judged_liked, liked)
            self.assertAlmostEqual(situation["word_reward"], expected)

    def test_heeding_a_word_an_animal_learns_how_it_fares_going_nearer_each_thing_and_further(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        animal = world._add_agent(encode_dna("grazer"), 10, 10)
        world._add_agent(encode_dna("grazer"), 13, 10)
        world._index_cells()
        world._sense(animal)
        animal.close_turn = world.turn - 1
        animal.was_close[7] -= 0.2
        world._sense(animal)
        self.assertEqual(animal.moved[7], 1)
        animal.close_turn = world.turn - 1
        animal.last_comfort = 2.0
        world._sense(animal)
        self.assertAlmostEqual(animal.nearer_comfort[7], sm.LEXICON_WORTH_RATE * 2.0)
        self.assertEqual(animal.farther_comfort[7], 0.0)

    def test_goals_what_eases_a_need_is_learnt_and_the_worst_need_picks_a_goal_held_till_reached_or_given_up(self):
        sm = simulation_module
        world = Simulation(width=60, height=60, population=0, seed=3)
        animal = world._add_agent(encode_dna("grazer"), 10, 10)
        world._index_cells()
        eat, rest, flee = ACTIONS.index("eat"), ACTIONS.index("rest"), ACTIONS.index("flee")
        animal.has_needs, animal.needs, animal.hunger, animal.last_choice = True, [0.5, 0.0, 0.0, 0.0, 0.0, 0.0], 20.0, eat
        world._sense(animal)
        self.assertAlmostEqual(animal.relief_deeds[sm.NEED_HUNGER][eat], sm.RELIEF_RATE * 0.3)
        self.assertEqual(animal.relief_deeds[sm.NEED_HUNGER][rest], 0.0)
        animal.goal_kind = sm.NO_GOAL
        animal.relief_deeds = [[0.0] * len(ACTIONS) for _ in range(6)]
        animal.relief_things = [[0.0] * 21 for _ in range(6)]
        animal.relief_deeds[sm.NEED_LONELINESS][rest] = 0.3
        animal.last_choice = flee
        senses, _, situation = world._sense(animal)
        self.assertEqual((animal.goal_kind, animal.goal_target, animal.goal_need), (sm.GOAL_FOR_DEED, rest, sm.NEED_LONELINESS))
        urgency = animal.goal_urgency
        self.assertAlmostEqual(urgency, animal.needs[sm.NEED_LONELINESS])
        self.assertEqual(senses[SENSES.index("goal")], 1.0)
        self.assertEqual(senses[SENSES.index("goal_deed_rest")], 1.0)
        self.assertEqual(senses[SENSES.index("goal_need_loneliness")], 1.0)
        self.assertAlmostEqual(situation["goal_unease"], sm.GOAL_UNEASE * urgency)
        _, _, situation = world._sense(animal)
        self.assertAlmostEqual(animal.goal_urgency, min(sm.GOAL_URGENCY_MAX, urgency + sm.GOAL_RISE * animal.needs[sm.NEED_LONELINESS]))
        held = animal.goal_urgency
        animal.goal_turn, animal.last_choice = world.turn - 1, rest
        _, _, situation = world._sense(animal)
        self.assertEqual(animal.goals_reached, 1)
        self.assertAlmostEqual(situation["goal_relief"], sm.GOAL_JOY * held)
        self.assertEqual(animal.goal_kind, sm.GOAL_FOR_DEED)
        animal.goal_turn, animal.last_choice = world.turn - 10 * sm.GOAL_PATIENCE, flee
        _, _, situation = world._sense(animal)
        self.assertEqual(animal.goals_abandoned, 1)
        self.assertAlmostEqual(situation["goal_relief"], -sm.GOAL_GIVE_UP)
        animal.relief_things[sm.NEED_LONELINESS][7] = 100.0  # the herd
        world._sense(animal)
        self.assertEqual((animal.goals_switched, animal.goal_kind, animal.goal_target), (1, sm.GOAL_FOR_THING, 7))
        mother = world._add_agent(encode_dna("grazer"), 20, 20)
        father = world._add_agent(encode_dna("grazer"), 21, 20)
        child = world._add_agent(encode_dna("grazer"), 22, 20)
        mother.relief_things[sm.NEED_HUNGER][4], father.relief_things[sm.NEED_HUNGER][4] = 0.4, 0.2
        world.inherit_relief(child, mother, father)
        self.assertAlmostEqual(child.relief_things[sm.NEED_HUNGER][4], sm.RELIEF_INHERIT * 0.3)

    def test_desire_what_felt_good_is_liked_a_cue_sparks_it_lingering_the_stronger_pull_is_the_goal_pleasure_fades(self):
        sm = simulation_module
        world = Simulation(width=60, height=60, population=0, seed=3)
        animal = world._add_agent(encode_dna("grazer"), 10, 10)
        world._index_cells()
        browse, rest, flee = ACTIONS.index("browse"), ACTIONS.index("rest"), ACTIONS.index("flee")
        animal.has_needs, animal.last_choice, animal.joy_mark, animal.reward = True, browse, 0.0, 0.5
        world._sense(animal)
        self.assertAlmostEqual(animal.want_deeds[browse], sm.WANTING_RATE * 0.5)
        self.assertEqual(animal.want_deeds[rest], 0.0)
        animal.goal_kind, animal.goal_desire = sm.NO_GOAL, False
        animal.relief_deeds = [[0.0] * len(ACTIONS) for _ in range(6)]
        animal.relief_things = [[0.0] * 21 for _ in range(6)]
        animal.want_deeds = [0.0] * len(ACTIONS)
        animal.want_deeds[browse] = 0.5
        animal.spark_deeds = [0.0] * len(ACTIONS)
        animal.reward = animal.joy_mark = 0.0
        animal.last_choice = flee
        animal.meant_turn, animal.meant_by_deed, animal.meant_deed = world.turn - 1, True, browse
        senses, _, _ = world._sense(animal)
        spark = sm.DESIRE * 0.5 * sm.HEARD_CUE * (0.5 + animal.feeling("curiosity"))
        self.assertAlmostEqual(animal.spark_deeds[browse], spark)
        self.assertEqual((animal.goal_kind, animal.goal_target, animal.goal_need, animal.goal_desire), (sm.GOAL_FOR_DEED, browse, -1, True))
        self.assertEqual(animal.desires_formed, 1)
        self.assertEqual(animal.desires_by_cue[sm.CUE_HEARD], 1)  # woken by the word heard
        self.assertAlmostEqual(animal.goal_urgency, spark)
        self.assertEqual(senses[SENSES.index("goal_desire")], 1.0)
        self.assertEqual(sum(senses[SENSES.index(f"goal_need_{need}")] for need in ("hunger", "fatigue", "pain", "fear", "loneliness", "discomfort")), 0.0)
        animal.meant_turn = -10
        world._sense(animal)
        self.assertAlmostEqual(animal.spark_deeds[browse], spark * sm.DESIRE_LINGER)
        held = animal.goal_urgency
        animal.goal_turn, animal.last_choice = world.turn - 1, browse
        _, _, situation = world._sense(animal)
        self.assertEqual(animal.desires_reached, 1)
        self.assertAlmostEqual(situation["goal_relief"], sm.GOAL_JOY * held)
        self.assertAlmostEqual(animal.fade_deeds[browse], sm.PLEASURE_FADE)
        mother = world._add_agent(encode_dna("grazer"), 20, 20)
        father = world._add_agent(encode_dna("grazer"), 21, 20)
        child = world._add_agent(encode_dna("grazer"), 22, 20)
        mother.want_things[4], father.want_things[4] = 0.4, 0.2
        world.inherit_relief(child, mother, father)
        self.assertAlmostEqual(child.want_things[4], sm.WANTING_INHERIT * 0.3)

    def test_remembered_places_wake_desire_out_of_sight_and_give_the_goal_a_way(self):
        sm = simulation_module
        from tools.Brain import OUTSIDE_SENSES
        world = Simulation(width=80, height=80, population=0, seed=3)
        animal = world._add_agent(encode_dna("grazer", sight=7), 30, 30)
        other = world._add_agent(encode_dna("grazer", sight=7), 31, 30)
        world._index_cells()
        herd = 7
        senses, _, _ = world._sense(animal)
        self.assertGreaterEqual(senses[OUTSIDE_SENSES[herd]], sm.CLOSE_SEEN)
        self.assertEqual((animal.place_x[herd], animal.place_y[herd], animal.place_turn[herd]), (30, 30, world.turn))
        animal.x = 60
        world._index_cells()
        animal.goal_kind, animal.goal_desire = sm.NO_GOAL, False
        animal.relief_deeds = [[0.0] * len(ACTIONS) for _ in range(6)]
        animal.relief_things = [[0.0] * 21 for _ in range(6)]
        animal.relief_ones = []
        animal.want_things = [0.0] * 21
        animal.want_things[herd] = 0.5
        animal.spark_things, animal.fade_things = [0.0] * 21, [0.0] * 21
        animal.meant_turn = animal.called_turn = -10
        senses, _, _ = world._sense(animal)
        self.assertEqual(senses[OUTSIDE_SENSES[herd]], 0.0)
        self.assertAlmostEqual(animal.spark_things[herd], sm.DESIRE * 0.5 * sm.REMEMBERED_CUE * (0.5 + animal.feeling("curiosity")))
        self.assertEqual((animal.goal_kind, animal.goal_target, animal.goal_desire, animal.goal_remembered), (sm.GOAL_FOR_THING, herd, True, True))
        self.assertEqual(animal.desires_by_cue[sm.CUE_REMEMBERED], 1)  # woken by the place remembered
        self.assertAlmostEqual(senses[SENSES.index("goal_east")], -1.0)
        self.assertEqual(senses[SENSES.index("goal_south")], 0.0)
        other.x = other.y = 75
        animal.x = 30
        world._index_cells()
        world._sense(animal)
        self.assertEqual(animal.place_turn[herd], -1)

    def test_ingenuity_learns_what_opens_what_and_seeks_a_shut_goal_by_steps(self):
        sm = simulation_module
        world = Simulation(width=80, height=80, population=0, seed=3)
        animal = world._add_agent(encode_dna("grazer", patience=7, curiosity=7), 30, 30)
        world._index_cells()
        bow, wood, east, rest = (21 + ACTIONS.index(a) for a in ("make_bow", "take_wood", "go_east", "rest"))
        world._sense(animal)
        animal.has_needs = animal.has_open = True
        animal.was_open = [True] * len(animal.was_open)
        animal.was_open[east] = False
        animal.moved = [0.0] * len(animal.moved)
        animal.last_choice = ACTIONS.index("rest")
        animal.opens = []
        world._sense(animal)
        self.assertEqual(len(animal.opens), 1)
        self.assertEqual(animal.opens[0][:2], [rest, east])
        self.assertAlmostEqual(animal.opens[0][2], sm.OPENS_RATE)
        with patch.object(sm, "PLAN_DEPTH", 8.0):
            animal.opens = [[wood, bow, 0.8, False], [east, wood, 0.8, False]]
            animal.goal_kind, animal.goal_target, animal.goal_desire, animal.goal_need = sm.GOAL_FOR_DEED, ACTIONS.index("make_bow"), True, -1
            animal.goal_turn, animal.goal_urgency = world.turn - 1, 0.5
            animal.relief_deeds = [[0.0] * len(ACTIONS) for _ in range(6)]
            animal.relief_things = [[0.0] * 21 for _ in range(6)]
            animal.want_deeds = [0.0] * len(ACTIONS)
            animal.want_deeds[ACTIONS.index("make_bow")] = 0.5
            animal.spark_deeds = [0.0] * len(ACTIONS)
            animal.spark_deeds[ACTIONS.index("make_bow")] = 0.5
            senses, options, _ = world._sense(animal)
            self.assertNotIn(ACTIONS.index("make_bow"), options)
            self.assertNotIn(ACTIONS.index("take_wood"), options)
            self.assertEqual(animal.goal_kind, sm.GOAL_FOR_DEED)
            self.assertEqual(animal.goal_steps, [wood, east])
            self.assertEqual(animal.chains_begun, 1)
            self.assertEqual(senses[SENSES.index("goal_deed_go_east")], 1.0)
            self.assertEqual(senses[SENSES.index("goal_deed_make_bow")], 0.0)
            self.assertAlmostEqual(senses[SENSES.index("goal_depth")], 2.0 / 3.0)
            animal.last_choice, animal.step_turn = ACTIONS.index("go_east"), world.turn - 1
            world._sense(animal)
            self.assertEqual((animal.steps_reached, animal.links_first_followed, animal.opens[1][3]), (1, 1, True))
            self.assertEqual(animal.goal_steps, [wood, east])
            strength = animal.opens[1][2]
            animal.last_choice, animal.step_turn = ACTIONS.index("rest"), world.turn - 1000
            world._sense(animal)
            self.assertEqual((animal.steps_given_up, animal.goal_steps, animal.failed_links), (1, [wood], [[east, wood]]))
            self.assertLess(animal.opens[1][2], strength)
            animal.goal_kind, animal.goal_target = sm.NO_GOAL, -1
            animal.spark_deeds = [0.0] * len(ACTIONS)
            animal.want_deeds = [0.0] * len(ACTIONS)
            world._sense(animal)
            self.assertEqual(animal.goal_steps, [])
            self.assertEqual(animal.chains_unfinished, 1)
        mother = world._add_agent(encode_dna("grazer"), 20, 20)
        father = world._add_agent(encode_dna("grazer"), 21, 20)
        child = world._add_agent(encode_dna("grazer"), 22, 20)
        mother.opens, father.opens = [[wood, bow, 0.4, True]], [[wood, bow, 0.2, False]]
        world.inherit_relief(child, mother, father)
        self.assertEqual(len(child.opens), 1)
        self.assertAlmostEqual(child.opens[0][2], sm.OPENS_INHERIT * 0.3)
        self.assertFalse(child.opens[0][3])

    def test_learning_a_word_a_wrong_guess_corrected_by_the_speaker_is_worth_a_share_taught_as_the_right_pairing(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        speaker = world._add_agent(encode_dna("grazer"), 10, 10)
        learner = world._add_agent(encode_dna("grazer"), 11, 10)
        world._index_cells()
        learner.learn_turn, learner.learn_from, learner.learn_correct, learner.learn_call = world.turn - 2, speaker.identifier, False, FIRST_CALL + 1
        speaker.word_turn, speaker.word_tries, speaker.word_call, speaker.word_point = world.turn - 1, 1, FIRST_CALL + 1, 6
        speaker.address_to = learner.identifier
        plans = [(agent, world._sense(agent)[0], None, None) for agent in (speaker, learner)]
        world._gauge_understanding(plans)
        self.assertAlmostEqual(learner.corrected_gain, sm.LEARN_CORRECTED * sm.LEARN_GAIN * sm.LEARN_MATCH * sm.minds_met(learner, speaker))
        self.assertEqual(learner.corrected_thing, 6)
        speaker.word_call = FIRST_CALL + 3  # another word: no correction of this one
        world._gauge_understanding(plans)
        self.assertEqual(learner.corrected_gain, 0.0)

    def test_a_call_is_heard_within_its_reach_the_louder_the_nearer_with_its_way_and_kind(self):
        from tools.Brain import FIRST_CALL
        world = Simulation(width=40, height=40, population=0, seed=3)
        small = world._add_agent(encode_dna("grazer", size=0), 10, 10)
        large = world._add_agent(encode_dna("grazer", size=7), 30, 30)
        self.assertLess(simulation_module.call_reach(small), simulation_module.call_reach(large))
        near = world._add_agent(encode_dna("predator"), 11, 10)  # any kind hears
        far = world._add_agent(encode_dna("grazer"), 10 + simulation_module.call_reach(small) + 1, 10)
        world._index_cells()
        small.call, small.call_turn = FIRST_CALL + 2, world.turn - 1  # called last turn
        heard = dict(zip(SENSES, world._sense(near)[0]))
        self.assertAlmostEqual(heard["heard_call_3"], 1 - 1 / (simulation_module.call_reach(small) + 1))
        self.assertEqual((heard["heard_call_1"], heard["heard_call_3_south"], heard["heard_call_3_kin"]), (0.0, 0.0, 0.0))
        self.assertLess(heard["heard_call_3_east"], 0)  # the caller lies to its west
        self.assertEqual(dict(zip(SENSES, world._sense(far)[0]))["heard_call_3"], 0.0)  # beyond its reach
        herd_mate = world._add_agent(encode_dna("grazer"), 10, 11)
        stranger = world._add_agent(encode_dna("predator"), 10, 9)  # the same call, from either side
        world._index_cells()
        stranger.call, stranger.call_turn = FIRST_CALL + 2, world.turn - 1
        heard = dict(zip(SENSES, world._sense(herd_mate)[0]))
        self.assertEqual(heard["heard_call_3_kin"], 1.0)  # its own kind, nearest
        self.assertLess(heard["heard_call_3_south"], 0)  # and from the north
        small.call_turn = stranger.call_turn = world.turn - 2  # an old call is no longer heard
        self.assertEqual(dict(zip(SENSES, world._sense(near)[0]))["heard_call_3"], 0.0)

    def test_volume_a_whisper_is_heard_by_none_speech_by_those_beside_a_shout_by_all_in_reach_hunters_too(self):
        from tools.Brain import FIRST_CALL, SCREAM, SHOUT, SPEAK, VOLUME_OUTPUT, WHISPER, later_sound
        world = Simulation(width=40, height=40, population=0, seed=3)
        caller = world._add_agent(encode_dna("grazer", size=7), 10, 10)  # large: its call carries far
        beside = world._add_agent(encode_dna("grazer"), 11, 10)
        two_off = world._add_agent(encode_dna("grazer"), 12, 10)
        hunter = world._add_agent(encode_dna("predator", sight=0), 10, 19)
        self.assertGreaterEqual(simulation_module.call_reach(caller), 9)
        world._index_cells()
        self.assertIsNone(world._sense(hunter)[2].get("quarry"))  # out of its sight
        caller.call, caller.sounds, caller.call_turn = FIRST_CALL, [-1, -1], world.turn - 1

        def hears(one):
            return dict(zip(SENSES, world._sense(one)[0]))["heard_call_1"] > 0
        for volume in (SHOUT, SCREAM):
            caller.volume = volume
            self.assertTrue(hears(beside) and hears(two_off))
            self.assertIs(world._sense(hunter)[2].get("quarry"), caller)  # heard, it draws the hunter
        caller.volume = SPEAK
        self.assertEqual(simulation_module.call_reach(caller), simulation_module.SPEAK_REACH)
        self.assertTrue(hears(beside))
        self.assertFalse(hears(two_off))
        self.assertIsNone(world._sense(hunter)[2].get("quarry"))
        caller.volume = WHISPER
        self.assertEqual(simulation_module.call_reach(caller), 0)
        self.assertFalse(hears(beside))  # muttered to itself
        self.assertTrue(hears(caller))  # and heard by itself, its inner voice (see INNER_VOICE), as no caller heard
        self.assertIsNone(world._sense(caller)[2].get("loudest_from"))
        self.assertTrue(world._sense(caller)[2]["inner_voice"])
        with patch.object(simulation_module, "INNER_VOICE", 0.0):
            self.assertFalse(hears(caller))
        self.assertIsNone(world._sense(hunter)[2].get("quarry"))
        caller.last_call = FIRST_CALL
        self.assertEqual(Simulation._call_cost(caller), 0.0)  # a whisper costs nothing
        caller.volume = SHOUT
        self.assertGreater(Simulation._call_cost(caller), 0.0)
        self.assertFalse(later_sound(VOLUME_OUTPUT + SHOUT))
        brain = Brain.random(random.Random(5), 2, 40)  # a new brain shouts, as all once did, before it learns otherwise
        self.assertGreater(brain.output_biases[VOLUME_OUTPUT + SHOUT], brain.output_biases[VOLUME_OUTPUT + WHISPER])
        self.assertGreater(brain.output_biases[VOLUME_OUTPUT + SHOUT], brain.output_biases[VOLUME_OUTPUT + SPEAK])

    def test_every_animal_that_thinks_calls_or_keeps_silent_and_a_world_keeps_its_calls(self):
        from tools.Brain import CALLS, FIRST_CALL, SILENT
        from tools.WorldFile import world_bytes, world_from_bytes
        world = Simulation(width=30, height=30, population=12, seed=4)
        for _ in range(20):
            world._take_turn()
        self.assertTrue(all(SILENT <= agent.call < len(CALLS) for agent in world.living))
        caller = world._add_agent(encode_dna("grazer"), 5, 5)
        caller.call, caller.call_turn, caller.last_call = FIRST_CALL + 4, 7, FIRST_CALL + 4
        again = world_from_bytes(world_bytes(world)).find_agent(caller.identifier)
        self.assertEqual((again.call, again.call_turn, again.last_call), (FIRST_CALL + 4, 7, FIRST_CALL + 4))


class MemoryTests(unittest.TestCase):
    def test_an_animals_memory_is_written_as_it_chooses_read_back_as_it_senses_and_kept_with_the_world(self):
        from tools.WorldFile import world_bytes, world_from_bytes
        world = Simulation(width=30, height=30, population=0, seed=3)
        for index in range(6):
            world._add_agent(encode_dna("grazer"), 5 + index, 5)
        world._add_agent(encode_dna("predator"), 20, 20)
        for _ in range(6):
            world._take_turn()
        grazer = next(agent for agent in world.living if agent.species == "grazer" and agent.last_wrote)
        self.assertTrue(any(grazer.held))
        self.assertLessEqual(len(grazer.past), simulation_module.MEMORY_STEPS)
        sensed = dict(zip(SENSES, world._sense(grazer)[0]))
        self.assertEqual([sensed[f"memory_{neuron}"] for neuron in range(1, simulation_module.MEMORY_NEURONS + 1)], grazer.held)
        again = world_from_bytes(world_bytes(world)).find_agent(grazer.identifier)
        self.assertEqual((again.held, again.past, again.last_wrote), (grazer.held, grazer.past, grazer.last_wrote))


class MapTests(unittest.TestCase):
    def test_an_animals_mental_map_remembers_each_place_by_season_points_to_the_best_and_forgets_the_longest_ago(self):
        from tools.WorldFile import world_bytes, world_from_bytes
        world = Simulation(width=60, height=60, population=0, seed=3)
        grazer = world._add_agent(encode_dna("grazer"), 4, 4)
        world._index_cells()
        found = dict.fromkeys(SENSES, 0.0)
        found.update(grass_here=1.0, climate_discomfort=0.5)
        world._note_place(grazer, [found[name] for name in SENSES])
        quarter = simulation_module.season(world.turn)
        first = grazer.places[0]
        self.assertEqual((first.column, first.row, first.seen[quarter], first.food[quarter], first.comfort[quarter]), (0, 0, True, 1.0, 0.5))
        found["grass_here"] = 0.0
        world._note_place(grazer, [found[name] for name in SENSES])  # again, finding none: by Map learning toward it
        self.assertAlmostEqual(grazer.places[0].food[quarter], 1 - simulation_module.MAP_LEARNING)
        grazer.x, grazer.y = 30, 4  # a patch with no food, far east of the first
        found["threat_closeness"] = 0.8  # and a hunter close
        world._note_place(grazer, [found[name] for name in SENSES])
        senses = dict(zip(SENSES, world._sense(grazer)[0]))
        self.assertAlmostEqual(senses["map_food"], 1 - simulation_module.MAP_LEARNING)
        self.assertLess(senses["map_food_east"], 0)  # the food lies back west
        self.assertAlmostEqual(senses["map_danger"], 0.8)
        self.assertLess(abs(senses["map_danger_east"]), 0.1)  # the danger is here
        self.assertEqual(senses["map_comfort"], 0.0)  # it has known no place next season
        with patch.object(simulation_module, "MAP_PLACES", 2):
            grazer.x = 50
            world._note_place(grazer, [found[name] for name in SENSES])  # a third place: the one longest ago is forgotten
        self.assertEqual(len(grazer.places), 2)
        self.assertNotIn(0, [place.column for place in grazer.places])
        self.assertEqual(world_from_bytes(world_bytes(world)).find_agent(grazer.identifier).places, grazer.places)


class AcquaintanceTests(unittest.TestCase):
    def test_an_animal_remembers_others_by_what_they_did_to_it_senses_the_nearest_and_knows_a_caller(self):
        from tools.Brain import FIRST_CALL
        from tools.WorldFile import world_bytes, world_from_bytes
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        grazer = world._add_agent(encode_dna("grazer", sight=7), 10, 10)
        friendly = world._add_agent(encode_dna("grazer"), 12, 10)
        brute = world._add_agent(encode_dna("predator"), 10, 12)  # within earshot
        world._index_cells()
        world._note_deed(grazer, friendly, sm.ALERT_DEED)  # it heeded an alert
        world._struck(grazer, brute)  # and was struck
        self.assertEqual([(one.identifier, one.regard) for one in grazer.known],
                         [(friendly.identifier, sm.ALERT_DEED), (brute.identifier, sm.BLOW_DEED)])
        world._note_deed(grazer, friendly, sm.FEEDING_DEED)  # a later deed moves its regard by Regard learning
        self.assertAlmostEqual(grazer.known[0].regard, sm.ALERT_DEED + sm.REGARD_LEARNING * (sm.FEEDING_DEED - sm.ALERT_DEED))
        senses = dict(zip(SENSES, world._sense(grazer)[0]))
        self.assertAlmostEqual(senses["known_regard"], grazer.known[0].regard)  # the nearest it knows: the friend, two east
        self.assertGreater(senses["known_east"], 0)
        self.assertGreater(senses["known_closeness"], 0)
        self.assertEqual(senses["caller_known"], 0.0)
        brute.call, brute.call_turn = FIRST_CALL, world.turn - 1  # the brute calls
        senses = dict(zip(SENSES, world._sense(grazer)[0]))
        self.assertEqual((senses["caller_known"], senses["caller_regard"]), (1.0, sm.BLOW_DEED))
        with patch.object(sm, "ACQUAINTANCES", 2):
            world._note_deed(grazer, world._add_agent(encode_dna("grazer"), 20, 20), sm.MATING_DEED)  # the one regarded least, either way, forgotten
        self.assertEqual(len(grazer.known), 2)
        self.assertNotIn(friendly.identifier, [one.identifier for one in grazer.known])
        self.assertEqual(world_from_bytes(world_bytes(world)).find_agent(grazer.identifier).known, grazer.known)

    def test_an_enemy_is_a_pleasure_to_strike_and_a_friend_a_pain(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        agent = world._add_agent(encode_dna("grazer", sight=7), 10, 10)
        other = world._add_agent(encode_dna("grazer", sight=7), 11, 10)
        plain = world._hearth(agent, {})
        agent.known.append(sm.Acquaintance(other.identifier, -0.8, 0))
        self.assertAlmostEqual(world._hearth(agent, {}), plain - sm.REGARD_COMFORT * 0.8 * (0.5 + agent.fearfulness))
        self.assertAlmostEqual(world._harm_felt(agent, -1.0), sm.GRUDGE_JOY * (0.5 + agent.feeling("aggression")))
        self.assertAlmostEqual(world._help_felt(agent, 1.0), sm.FRIEND_JOY * (0.5 + agent.feeling("empathy")))
        self.assertEqual(world._help_felt(agent, -1.0), 0.0)

    def test_one_held_skilled_comforts_and_is_copied_a_teacher_anchors_and_one_to_follow_spares_dread(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        agent = world._add_agent(encode_dna("omnivore", sight=7), 10, 10)
        doer = world._add_agent(agent.dna, 12, 10)
        stranger = world._add_agent(encode_dna("grazer", sight=7), 11, 11)
        world._index_cells()
        plain = world._hearth(agent, {"threats": 0})
        agent.known.append(sm.Acquaintance(doer.identifier, 0.0, 0, skill=0.8))
        self.assertAlmostEqual(world._hearth(agent, {"threats": 0}), plain + sm.SKILL_COMFORT * 0.8 * (0.5 + agent.feeling("curiosity")))
        agent.known[0].skill = 0.3
        self.assertAlmostEqual(world._hearth(agent, {"threats": 0}), plain)  # not held skilled
        self.assertAlmostEqual(world._hearth(agent, {"threats": 0, "teacher_steps": sm.ELDER_REACH}),
                               plain + sm.ELDER_COMFORT * (0.5 + agent.feeling("trust")))
        self.assertAlmostEqual(world._hearth(agent, {"threats": 0, "teacher_steps": sm.ELDER_REACH + 1}), plain)
        agent.mind["fear"] = 9.0
        agent.known[0].regard = 0.8
        danger = {"threats": 2}
        beside = world._hearth(agent, danger)
        doer.x = 10 + sm.FOLLOW_REACH + 1
        world._index_cells()
        self.assertGreater(beside, world._hearth(agent, danger))  # a friend beside it with danger in sight

        doer.x = 12
        world._index_cells()
        agent.known[0].skill, agent.known[0].regard = 0.0, -1.0
        stranger.known.append(sm.Acquaintance(doer.identifier, 0.0, 0, skill=0.9))
        with patch.object(sm, "WATCH_LEARNING", 1.0):
            world._deed_seen(doer, sm.CRAFT_DEED, None, "skill", 1)
            self.assertFalse(agent.crafts & 2)  # held a foe: nothing learnt from it
            self.assertFalse(stranger.crafts & 2)  # not of its kind
            agent.known[0].regard = 0.0  # no foe, skilled or not
            world._deed_seen(doer, sm.CRAFT_DEED, None, "skill", 1)
            self.assertTrue(agent.crafts & 2)
        crafter = world._add_agent(agent.dna, 14, 10)
        world._index_cells()
        world._deed_seen(crafter, sm.CRAFT_DEED, None, "skill")
        world._deed_seen(crafter, sm.CRAFT_DEED, None, "skill")
        seen = next(one for one in agent.known if one.identifier == crafter.identifier)
        self.assertGreaterEqual(seen.skill, sm.SKILL_HELD)  # two crafts seen are enough to be held skilled
        self.assertLess(seen.regard, sm.REGARD_STRONG)  # though no friend for it

    def test_hot_land_near_water_grows_grass_as_temperate_land_does_and_can_be_tilled(self):
        sm = simulation_module
        world = Simulation(width=80, height=80, population=0, seed=5, ocean=30)
        reach = sm.WATERED_REACH

        def near_water(x, y):
            return any(world.sea((x + dx) % 80, y + dy) for dy in range(-reach, reach + 1)
                       for dx in range(abs(dy) - reach, reach - abs(dy) + 1))
        expected = {(x, y) for y in range(80) for x in range(80)
                    if sm.zone_temperature(y, 80) == HOT and not world.sea(x, y) and near_water(x, y)}
        self.assertTrue(expected)
        self.assertEqual(world._watered, expected)
        shore = min(expected)
        self.assertEqual(world.growth_at(*shore), 1.0)
        self.assertIn(shore[1], world._grass_rows)
        farmer = world._add_agent(encode_dna("omnivore", size=3), *shore)
        farmer.weapon = sm.CLUB
        world._dig(farmer)
        self.assertIn(shore, world.arable)
        with patch.object(sm, "WATERED_REACH", 0):
            world._update_climate()
            self.assertFalse(world.watered(*shore))  # none, by the rule

    def test_fruit_leaves_a_seed_and_a_tool_works_temperate_land(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        temperate = next(y for y in range(40) if sm.zone_temperature(y, 40) == sm.MEDIUM)
        hot = next(y for y in range(40) if sm.zone_temperature(y, 40) == sm.HOT)
        farmer = world._add_agent(encode_dna("omnivore", size=3), 5, temperate)
        nomad = world._add_agent(encode_dna("omnivore", size=3), 5, hot)
        farmer.weapon = nomad.weapon = sm.CLUB
        world._dig(farmer)
        world._dig(nomad)
        self.assertEqual(world.arable, {(5, temperate)})
        farmer.carried_fruit = 1
        world._eat_carried(farmer)
        self.assertEqual(farmer.carried_seed, 1)
        seeds = len(world.seeds)
        world._plant_seed(farmer)
        self.assertEqual((len(world.seeds), farmer.carried_seed), (seeds + 1, 0))

    def test_a_deed_colours_the_view_of_the_doers_faction(self):
        from tools.WorldFile import world_bytes, world_from_bytes
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        agent = world._add_agent(encode_dna("grazer", sight=7), 10, 10)
        brute = world._add_agent(encode_dna("predator"), 11, 10)
        same = world._add_agent(brute.dna, 13, 10)
        world._index_cells()
        world._note_deed(agent, brute, sm.BLOW_DEED)
        self.assertEqual(world._regard_for(agent, brute), sm.BLOW_DEED)
        self.assertAlmostEqual(world._regard_for(agent, same), sm.BLOW_DEED * sm.FACTION_SHARE)
        self.assertEqual(world_from_bytes(world_bytes(world)).find_agent(agent.identifier).factions, agent.factions)

    def test_a_deed_seen_counts_for_a_share_and_a_blow_only_against_ones_own_kind(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        doer = world._add_agent(encode_dna("omnivore", sight=7), 10, 10)
        watcher = world._add_agent(encode_dna("grazer", sight=7), 12, 10)
        kin = world._add_agent(encode_dna("grazer", sight=7), 11, 10)
        stranger = world._add_agent(encode_dna("predator", sight=7), 10, 11)
        world._index_cells()
        world._deed_seen(doer, sm.BLOW_DEED, kin, "harm")
        self.assertAlmostEqual(watcher.known[0].regard, sm.BLOW_DEED * sm.WITNESS_SHARE)
        self.assertEqual(kin.known, [])
        self.assertAlmostEqual(watcher.known[0].danger, sm.WITNESS_SHARE)
        regard, danger = watcher.known[0].regard, watcher.known[0].danger
        world._deed_seen(doer, sm.BLOW_DEED, stranger, "harm")
        self.assertEqual(watcher.known[0].regard, regard)  # no wrong to it, yet it has seen what the doer can do
        self.assertGreater(watcher.known[0].danger, danger)
        world._note_deed(watcher, doer, sm.CRAFT_DEED, 1.0, "skill", False)
        self.assertGreater(watcher.known[0].skill, 0)
        reward = doer.reward
        doer.carried_stone = sm.FIRE_STONES  # two stones to strike it
        world._light_fire(doer)
        self.assertAlmostEqual(doer.reward, reward + sm.FIRE_JOY)


class MaterialTests(unittest.TestCase):
    def test_stones_fall_as_in_the_cpp_version_and_bodies_leave_bone(self):
        simulation = Simulation(30, 30, 0, seed=1)
        self.assertGreater(sum(simulation.stone_piles.values()), 0)
        self.assertLessEqual(sum(simulation.stone_piles.values()), 9)
        carrier = Bitzkey(1, encode_dna("grazer", size=3), 3, 3)
        carrier.carried_stone, carrier.carried_wood = 1, 2
        self.assertEqual(carrier.load, 3)

    def test_a_dressed_body_is_bone_and_materials_are_taken_one_by_one(self):
        simulation = Simulation(30, 30, 0, seed=1)
        dresser = Bitzkey(1, encode_dna("predator"), 5, 5)
        corpse = Bitzkey(2, encode_dna("grazer", size=3), 6, 5)
        corpse.portions, corpse.meat = 4, 10.0
        simulation.bone_piles.clear()
        simulation._move_toward = lambda *_: None  # already beside it
        simulation._dress(dresser, corpse)
        self.assertEqual(simulation.bone_piles[(6, 5)], 4)
        self.assertEqual((corpse.portions, corpse.meat), (0, 0))
        simulation._take_material(dresser, (6, 5), "bone")
        self.assertEqual((dresser.carried_bone, simulation.bone_piles[(6, 5)]), (1, 3))

    def test_gear_strikes_harder_and_bone_and_wood_break_after_three_uses(self):
        hitter, target = Bitzkey(1, encode_dna("predator"), 0, 0), Bitzkey(2, encode_dna("grazer", armour=0), 1, 0)
        plain = Simulation._damage(hitter, target)
        hitter.carried_stone = 1
        self.assertAlmostEqual(Simulation._damage(hitter, target), 1.5 * plain)
        hitter.weapon = 3
        self.assertAlmostEqual(Simulation._damage(hitter, target), 2 * plain)
        hitter.weapon, hitter.carried_stone = 2, 0
        for _ in range(7):
            self.assertEqual(hitter.weapon, 2)
            Simulation._wear_weapon(hitter)
        self.assertEqual(hitter.weapon, 0)

    def test_digging_finds_a_stone(self):
        simulation = Simulation(30, 30, 0, seed=1)
        digger = Bitzkey(1, encode_dna("predator"), 0, 0)
        digger.weapon = 2
        simulation.random.random = lambda: 0.0
        simulation._dig(digger)
        self.assertEqual((digger.carried_stone, digger.weapon_uses), (1, 1))

    def test_two_stones_strike_a_fire_and_are_kept(self):
        simulation = Simulation(30, 30, 0, seed=1)
        striker = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        striker.weapon, striker.carried_stone = 2, simulation_module.FIRE_STONES
        simulation._light_fire(striker)
        self.assertEqual(simulation.fires[(5, 5)][0], simulation.turn + simulation_module.FIRE_TURNS)
        self.assertEqual((striker.carried_stone, striker.weapon), (simulation_module.FIRE_STONES, 2))  # both kept

    def test_a_fire_lasts_a_day_fed_for_longer_and_cooks(self):
        simulation = Simulation(30, 30, 0, seed=1)
        lighter = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        lighter.weapon, lighter.carried_wood, lighter.carried_meat = 2, 1, 1
        lighter.carried_wood += 1  # the second stick, rubbed against its club
        simulation._light_fire(lighter)
        self.assertEqual(lighter.weapon, 2)  # the club kept, the wood spent
        simulation._feed_fire(lighter, (5, 5))
        self.assertEqual(simulation.fires[(5, 5)], (simulation.turn + 48, 1))
        simulation._cook(lighter)
        self.assertEqual((lighter.carried_meat, lighter.cooked_meat), (0, 1))

    def test_beside_a_fire_an_animal_cooks_food_at_hand_without_carrying_it_there(self):
        simulation = Simulation(30, 30, 0, seed=1)
        cook = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        simulation.fruit_piles[(6, 5)] = 2
        self.assertEqual(simulation._food_to_cook(cook, None, None, None, (6, 5)), "fruit_pile")
        simulation._cook_at_hand(cook, {"kill": None, "flora": None, "meat_pile": None, "fruit_pile": (6, 5), "fire": (5, 5)})
        self.assertEqual(simulation.fruit_piles[(6, 5)], 1)
        self.assertEqual((cook.carried_fruit, cook.cooked_fruit), (0, 1))

    def test_food_gone_between_choosing_and_acting_is_never_taken_below_nothing(self):
        simulation = Simulation(30, 30, 0, seed=1)
        eater = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        other = Bitzkey(2, encode_dna("omnivore", size=3), 6, 5)
        simulation._eat_carried(eater)
        simulation._cook(eater)
        simulation._pass_good(eater, other, simulation_module.MEAT_GOOD)
        self.assertEqual((eater.carried_meat, eater.carried_fruit, eater.cooked_meat, other.carried_meat), (0, 0, 0, 0))

    def test_seven_units_make_a_shelter_that_doubles_a_square(self):
        simulation = Simulation(30, 30, 0, seed=1)
        builder = Bitzkey(1, encode_dna("omnivore", size=7), 5, 5)
        builder.carried_stone, builder.carried_wood, builder.weapon = 4, 3, 3
        builder.mind["curiosity"] = 7.0
        thrill = BUILD_THRILL * builder.feeling("curiosity")
        last = 0.0
        for stage in range(6):
            builder.reward = 0.0
            simulation._construct(builder)
            self.assertAlmostEqual(builder.reward, thrill * (stage + 1) / 7)  # each stage thrills more
            self.assertGreater(builder.reward, last)
            last = builder.reward
        self.assertEqual(simulation.sites[(5, 5)], 6)
        builder.reward = 0.0
        simulation._construct(builder)
        self.assertAlmostEqual(builder.reward, 2 * thrill)  # finishing thrills twice the whole
        self.assertIn((5, 5), simulation.shelters)
        self.assertEqual(builder.load, 0)
        simulation._add_to_pile(simulation.bone_piles, (5, 5), 2)  # nor does a shelter let bone or wood rot
        simulation._add_to_pile(simulation.wood_piles, (5, 5), 2)
        simulation._add_to_pile(simulation.bone_piles, (7, 7), 2)
        with patch.object(simulation_module, "WOOD_LASTS", 0):
            simulation._rot_materials()
        self.assertEqual(simulation.bone_piles[(5, 5)], 2)
        self.assertEqual(simulation.wood_piles[(5, 5)], 2)
        self.assertNotIn((7, 7), simulation.bone_piles)

    def test_a_shelter_comforts_its_rester_who_longs_to_build_and_a_fallen_site_leaves_piles(self):
        simulation = Simulation(30, 30, 0, seed=1)
        rester = Bitzkey(1, encode_dna("omnivore", size=7), 5, 5)
        builder = Bitzkey(2, encode_dna("omnivore", size=7), 9, 9)
        simulation.shelters.add((5, 5))
        bare = {"kin": 0, "others": 0, "threats": 0}
        sheltered = {**bare, "spared": 0.5, "inside": 2}
        self.assertAlmostEqual(simulation._hearth(rester, sheltered) - simulation._hearth(rester, bare),
                               0.5 * simulation_module.PROTECTION_JOY + simulation_module.SHELTER_COMFORT)
        simulation._act(rester, "rest", {})
        self.assertAlmostEqual(rester.shelter_known, 1 / DAY_LENGTH)  # a turn inside, remembered
        builder.carried_stone, builder.carried_wood, builder.weapon = 1, 1, 3
        builder.shelter_known = 1.0  # one who knows a shelter is thrilled to build, whatever its curiosity
        simulation._construct(builder)
        self.assertAlmostEqual(builder.reward, BUILD_THRILL * (builder.feeling("curiosity") + simulation_module.SHELTER_LONGING) / 7)
        simulation._construct(builder)
        with patch.object(simulation_module, "SITE_TURNS", 0):
            simulation._rot_materials()  # left unfinished, it falls in, and its stone and wood lie in piles
        self.assertNotIn((9, 9), simulation.sites)
        self.assertEqual(simulation.stone_piles[(9, 9)], 1)
        self.assertEqual(simulation.wood_piles[(9, 9)], 1)

    def test_possessions_are_demanded_fought_over_stolen_and_given_and_foes_victory_and_cowardice_move_regard(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        taker = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        owner = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        onlooker = simulation._add_agent(encode_dna("omnivore", size=3), 5, 6)
        simulation._index_cells()
        for one in (taker, owner, onlooker):
            for trait in ("aggression", "dominance", "empathy", "sociability"):
                one.mind[trait] = 0.0
        self.assertAlmostEqual(Simulation._foe_level(onlooker), 0.5 * sm.FOE_LEVEL)
        onlooker.known.append(sm.Acquaintance(owner.identifier, -0.9, 0))
        self.assertTrue(simulation._is_foe(onlooker, owner))
        onlooker.known[-1].regard = 0.0

        owner.hide, owner.weapon = sm.SPECIES.index("predator"), sm.STONE_AXE
        self.assertEqual(Simulation._better_possession(taker, owner), sm.HIDE_POSSESSION)
        simulation._demand(taker, owner, sm.HIDE_POSSESSION)  # asked, a meek owner yields
        self.assertEqual((taker.hide, owner.hide), (sm.SPECIES.index("predator"), 0))
        owner.mind["aggression"] = 7.0  # a fierce owner fights
        simulation._demand(taker, owner, sm.WEAPON_POSSESSION)
        simulation._settle_fights()  # the fight begun
        self.assertEqual(len(simulation.fights), 1)
        self.assertEqual(simulation._regard_for(onlooker, taker), -1.0)  # a foe while it fights to take
        taker.mind["aggression"] = 7.0
        simulation._act(taker, "rest", {})  # in a fight, it fights
        self.assertEqual(taker.last_action, "fought")
        owner.health = owner.max_health / 2  # beaten
        simulation._settle_fights()
        self.assertEqual(simulation.fights, [])
        self.assertEqual((taker.weapon, owner.weapon), (sm.STONE_AXE, sm.NO_WEAPON))

        held = lambda by: next((one.regard for one in by.known if one.identifier == taker.identifier), 0.0)
        owner.health = owner.max_health
        owner.armour_worn = sm.WOOD_ARMOUR
        before = held(onlooker)
        simulation._steal(taker, owner, sm.ARMOUR_POSSESSION)  # a theft seen
        self.assertEqual(taker.armour_worn, sm.WOOD_ARMOUR)
        self.assertLess(held(onlooker), before)
        self.assertLess(held(owner), held(onlooker))  # twice the wrong to its victim
        simulation._settle_fights()
        self.assertEqual(len(simulation.fights), 1)  # it fights to get it back
        taker.last_action = "fled"  # the thief runs
        simulation._settle_fights()
        self.assertEqual(owner.armour_worn, sm.WOOD_ARMOUR)  # and gives it up

        seen = next(one for one in onlooker.known if one.identifier == taker.identifier)
        seen.regard = sm.REGARD_STRONG  # a friend
        simulation._deed_seen(taker, 0.0, None, "coward")
        self.assertLess(seen.regard, sm.REGARD_STRONG)

        onlooker.mind["empathy"] = 7.0  # a kind one gives a friend what it lacks
        onlooker.known.append(sm.Acquaintance(owner.identifier, sm.REGARD_STRONG, 0))
        onlooker.hide = sm.SPECIES.index("grazer")
        simulation._give(onlooker, owner, sm.HIDE_POSSESSION)
        self.assertEqual((owner.hide, onlooker.hide), (sm.SPECIES.index("grazer"), 0))
        self.assertGreater(simulation._regard_for(owner, onlooker), 0)

    def test_fights_are_settled_one_at_a_time_for_each(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        taker, owner, other = (simulation._add_agent(encode_dna("omnivore", size=3), x, 5) for x in (5, 6, 7))
        simulation._index_cells()
        simulation._fights_begun = [[taker.identifier, owner.identifier, sm.WEAPON_POSSESSION, False],
                                    [taker.identifier, other.identifier, sm.WEAPON_POSSESSION, False],
                                    [other.identifier, owner.identifier, sm.HIDE_POSSESSION, False]]
        simulation._settle_fights()
        self.assertEqual(len(simulation.fights), 1)  # the rest dropped
        owner.health = owner.max_health / 2
        simulation._settle_fights()
        self.assertEqual(simulation.fights, [])

    def test_a_hide_warms_armours_and_draws_regard_fleeing_in_it_is_a_lie_and_the_envious_want_it(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        skinner = simulation._add_agent(encode_dna("grazer", size=3), 5, 5)
        seer = simulation._add_agent(encode_dna("grazer", size=3), 6, 5)
        body = simulation._add_agent(encode_dna("predator", size=3, armour=6), 5, 6)
        simulation._index_cells()
        simulation._die(body, "killed")
        skinner.weapon = sm.STONE_AXE
        bare = Simulation._gear_toughness(skinner)
        simulation._skin(skinner, body)
        self.assertEqual(skinner.hide, sm.SPECIES.index("predator"))
        self.assertAlmostEqual(skinner.hide_armour, sm.HIDE_ARMOUR_SHARE * body.physique("armour"))
        self.assertTrue(body.skinned)
        self.assertAlmostEqual(Simulation._gear_toughness(skinner), bare + (1 - sm.SIZE_IN_MIGHT) * skinner.hide_armour)
        home = skinner.climate[0]
        self.assertEqual(skinner.climate_steps(home + 1), 0)  # a step colder, kept out
        self.assertAlmostEqual(skinner.climate_steps(home + 2), 1.0)
        self.assertAlmostEqual(skinner.climate_steps(home - 1), 1.0)  # but not heat
        simulation._skin(seer, body)
        self.assertEqual(seer.hide, 0)  # already skinned
        self.assertEqual(len(seer.known), 1)  # it saw the skinning, a craft
        skilled = seer.known[0].regard
        for _ in range(5):
            simulation._deed_seen(skinner, sm.PRESTIGE_GARB, None, "garb")
        won = seer.known[0].regard - skilled
        self.assertGreater(won, 0)
        self.assertAlmostEqual(seer.known[0].garb, won)
        simulation._index_cells()
        self.assertAlmostEqual(skinner.regarded, skilled + won)
        simulation._deed_seen(skinner, 0.0, None, "lie")  # seen fleeing a fight in it
        self.assertAlmostEqual(seer.known[0].regard, skilled - sm.LIE_DISREGARD * won)
        self.assertTrue(seer.known[0].liar)
        simulation._deed_seen(skinner, sm.PRESTIGE_GARB, None, "garb")
        self.assertAlmostEqual(seer.known[0].regard, skilled - sm.LIE_DISREGARD * won)  # a liar's garb wins nothing
        seer.mind["dominance"], seer.mind["moodiness"] = 7.0, 0.0
        skinner.mind["dominance"] = skinner.mind["moodiness"] = 0.0
        simulation._index_cells()  # envy goes by rank within its kind: the moodier or more dominant of the two
        self.assertAlmostEqual(simulation._envy_of(seer), 1.0)
        self.assertEqual(simulation._envy_of(skinner), 0.0)
        self.assertGreater(Simulation._possessions(skinner), Simulation._possessions(seer))
        bare = {"kin": 0, "others": 0, "threats": 0}
        self.assertAlmostEqual(simulation._hearth(seer, bare) - simulation._hearth(seer, {**bare, "envy": 1.0}), sm.ENVY_UNEASE)
        seer.mind["dominance"], skinner.mind["dominance"] = 0.0, 7.0
        simulation._index_cells()
        self.assertEqual(simulation._envy_of(seer), 0.0)
        self.assertAlmostEqual(simulation._envy_of(skinner), 1.0)

    def test_a_plants_fruit_is_picked_unhurt_while_it_has_any_and_grows_back_one_a_morning(self):
        simulation = Simulation(30, 40, 0, seed=1)
        plant = simulation._add_agent(encode_dna("plant", size=7), 10, 20)
        grazer = simulation._add_agent(encode_dna("grazer"), 11, 20)
        simulation._index_cells()
        full = Simulation.fruit_capacity(plant)
        self.assertEqual(full, int(plant.max_health / simulation_module.PLANT_BITE))
        health = plant.health
        for _ in range(full):
            grazer.hunger = 90.0
            simulation._browse(grazer, plant)
            self.assertEqual(grazer.last_action, "browsed")
        self.assertEqual(plant.health, health)  # unhurt
        self.assertEqual(Simulation.fruit_left(plant), 0)
        simulation._browse(grazer, plant)
        self.assertEqual(grazer.last_action, "sought plants")  # none left to pick
        mornings = [x for x in range(simulation.width) if simulation.dawn(x)]
        self.assertTrue(all(not simulation.night(x) for x in mornings))

    def test_each_species_esteems_its_own_culture_seen_among_its_kind_twice_from_family(self):
        simulation = Simulation(30, 40, 0, seed=1)
        sower, seer, sibling = (simulation._add_agent(encode_dna("grazer"), x, 20) for x in (10, 11, 12))
        sower.mother = sibling.mother = 999
        simulation._index_cells()
        simulation._culture_seen(seer, sower, "sowing")
        self.assertAlmostEqual(Simulation._raw_regard_for(seer, sower), simulation_module.CULTURE_REGARD)
        simulation._culture_seen(seer, sower, "craft")  # not a grazer's
        self.assertAlmostEqual(Simulation._raw_regard_for(seer, sower), simulation_module.CULTURE_REGARD)
        simulation._culture_seen(sibling, sower, "sowing")
        self.assertAlmostEqual(Simulation._raw_regard_for(sibling, sower), 2 * simulation_module.CULTURE_REGARD)
        self.assertTrue(Simulation._family(sower, sibling))
        self.assertFalse(Simulation._family(sower, seer))

    def test_a_hunter_senses_its_pack_beside_its_prey_and_striking_alongside_one_gladdens_it(self):
        simulation = Simulation(30, 40, 0, seed=1)
        hunter_dna = encode_dna("predator", empathy=7, patience=7)
        hunter = simulation._add_agent(hunter_dna, 10, 20)
        prey = simulation._add_agent(encode_dna("grazer", size=7), 11, 20)
        simulation._index_cells()
        flanked = SENSES.index("prey_flanked")
        self.assertEqual(simulation._sense(hunter)[0][flanked], 0.0)
        hunter.reward = 0.0
        simulation._attack(hunter, prey, "hunting")
        alone = hunter.reward
        mate = simulation._add_agent(hunter_dna, 12, 20)  # the pack-mate on the far side
        simulation._index_cells()
        self.assertTrue(simulation._herd_mate(hunter, mate))
        self.assertAlmostEqual(simulation._sense(hunter)[0][flanked], 0.5)
        prey.health = prey.max_health
        hunter.reward = 0.0
        simulation._attack(hunter, prey, "hunting")
        self.assertAlmostEqual(hunter.reward - alone, simulation_module.JOINED_HUNT_JOY * (0.5 + hunter.herd_instinct), delta=0.05)

        rival = simulation._add_agent(encode_dna("predator", size=7), 15, 25)  # a rival, in a fight with it
        flanker = simulation._add_agent(hunter_dna, 16, 25)  # and a pack-mate beside the rival
        hunter.x, hunter.y = 14, 25
        simulation._die(prey, "killed")  # no prey left: only the rival
        simulation._index_cells()
        simulation.fights.append([hunter.identifier, rival.identifier, 1, False])
        senses, _, situation = simulation._sense(hunter)
        self.assertIsNone(situation.get("quarry"))
        self.assertTrue(simulation._herd_mate(hunter, flanker))
        self.assertAlmostEqual(senses[flanked], 0.5)  # its pack beside its opponent

    def test_a_child_is_held_at_half_how_its_parents_are_until_judged_by_its_own_deeds(self):
        from tools.Simulation import Acquaintance
        simulation = Simulation(30, 40, 0, seed=1)
        dna = encode_dna("grazer")
        seer, mother, father, child, stranger = (simulation._add_agent(dna, x, 20) for x in (5, 6, 7, 8, 9))
        child.mother, child.father = mother.identifier, father.identifier
        simulation._index_cells()
        seer.known = [Acquaintance(mother.identifier, 0.8, 0, danger=0.2, skill=0.6), Acquaintance(father.identifier, 0.4, 0, skill=0.2)]
        share = simulation_module.INHERITED_REGARD
        self.assertAlmostEqual(Simulation._raw_regard_for(seer, child), share * 0.6)  # half the mean of the two
        self.assertAlmostEqual(Simulation._skill_held(seer, child), share * 0.4)
        self.assertEqual(Simulation._raw_regard_for(seer, stranger), 0.0)
        simulation._note_deed(seer, child, 1.0, 1.0)  # its own deed, from where its parents left it
        start = share * 0.6
        self.assertAlmostEqual(Simulation._raw_regard_for(seer, child), start + simulation_module.REGARD_LEARNING * (1.0 - start))

    def test_lessons_of_restraint_a_kill_where_prey_are_few_the_last_bite_a_sown_seed_and_a_sense_of_plenty(self):
        simulation = Simulation(30, 40, 0, seed=1)
        hunter = simulation._add_agent(encode_dna("predator", sight=0), 10, 20)
        victim = simulation._add_agent(encode_dna("grazer"), 11, 20)
        other = simulation._add_agent(encode_dna("grazer"), 12, 20)
        simulation._index_cells()
        hunter.reward = 0.0
        simulation._die(victim, "killed", hunter, "hunting")  # one other left of four
        self.assertAlmostEqual(hunter.reward, -simulation_module.HUNTER_RESTRAINT * 0.75)
        hunter.reward = 0.0
        simulation._die(other, "killed", hunter, "hunting")  # none left
        self.assertAlmostEqual(hunter.reward, -simulation_module.HUNTER_RESTRAINT)

        grazer = simulation._add_agent(encode_dna("grazer"), 20, 20)
        simulation._index_cells()
        grazer.reward = 0.0
        simulation._last_bite(grazer)
        self.assertAlmostEqual(grazer.reward, 0.0 if simulation._food_in_sight(grazer) else -simulation_module.LAST_BITE)

        simulation._survey(grazer)
        self.assertAlmostEqual(grazer.plenty_known, grazer.plenty)  # its first reading is its memory
        grazer.plenty_known = 2 * grazer.plenty + 2  # it remembers more than it finds
        before = grazer.plenty_known
        senses = simulation._sense(grazer)[0]
        self.assertLess(senses[SENSES.index("food_plenty")], 0.5)
        self.assertLess(grazer.plenty_known, before)  # the memory follows the food

        grazer.carried_seed = 1
        simulation._plant_seed(grazer)
        self.assertEqual(simulation.sowers[(grazer.x, grazer.y, simulation.turn)], grazer.identifier)

    def test_cooked_food_is_a_growing_delight_raw_a_letdown_once_known_cooking_a_pleasure_and_smelt_afar(self):
        simulation = Simulation(30, 40, 0, seed=1)
        eater = simulation._add_agent(encode_dna("omnivore", size=3, sight=0), 5, 20)
        simulation._index_cells()
        eater.hunger, eater.reward = 90.0, 0.0
        tasty = simulation_module.TASTE_JOY * eater.feeling("appetite")
        Simulation._taste(eater, False)  # raw, knowing nothing better: only untasty
        self.assertAlmostEqual(eater.reward, -tasty)
        eater.cooked_meat = 1
        simulation._eat_carried(eater)  # a cooked portion eaten tastes
        self.assertAlmostEqual(eater.cooked_known, simulation_module.COOKED_TASTE)
        eater.reward = 0.0
        Simulation._taste(eater, True)
        self.assertAlmostEqual(eater.reward, tasty + simulation_module.COOKED_JOY * (0.5 + 2 * simulation_module.COOKED_TASTE))
        eater.reward = 0.0
        Simulation._taste(eater, False)
        self.assertAlmostEqual(eater.reward, -tasty - simulation_module.RAW_DISTASTE * 2 * simulation_module.COOKED_TASTE)  # untasty, now a letdown

        simulation.meat_piles[(6, 20)] = 1  # raw and cooked beside it: the cooked first
        simulation.cooked_meat_piles[(6, 20)] = 1
        simulation._index_cells()
        situation = simulation._sense(eater)[2]
        simulation._eat_pile(eater, situation)
        self.assertNotIn((6, 20), simulation.cooked_meat_piles)
        self.assertEqual(simulation.meat_piles.get((6, 20)), 1)

        sight = eater.sight
        simulation.cooked_meat_piles[(5 + sight + 2, 20)] = 1  # beyond sight, within smell
        simulation._index_cells()
        situation = simulation._sense(eater)[2]
        self.assertGreater(simulation._cooking_smell(eater, sight), 0.0)
        self.assertLess(simulation._cooking_smell(eater, sight), 1.0)
        self.assertEqual(situation["eat_meat"], (6, 20))  # the raw in sight before cooked only smelt

        eater.carried_meat, eater.reward = 1, 0.0
        simulation._cook(eater, (5, 21))
        self.assertAlmostEqual(eater.reward, simulation_module.COOK_JOY * (0.5 + 3 * simulation_module.COOKED_TASTE))
        self.assertEqual(simulation.cooked_on[(5, 21)], simulation.turn)

    def test_a_grazer_eating_marrow_edges_toward_meat_until_it_turns_omnivore_in_its_genes_too(self):
        simulation = Simulation(10, 40, 0, seed=1)
        grazer = simulation._add_agent(encode_dna("grazer", size=3, carrion=7), 2, 20)
        simulation._index_cells()
        self.assertEqual(grazer.species, "grazer")
        grazer.carried_stone = 1
        meals = round(1 / simulation_module.MARROW_LEAN)
        for _ in range(meals - 1):
            grazer.carried_bone = 1
            simulation._eat_marrow(grazer)
        self.assertEqual(grazer.species, "grazer")
        self.assertAlmostEqual(grazer.meat_lean, (meals - 1) * simulation_module.MARROW_LEAN)
        grazer.carried_bone = 1
        simulation._eat_marrow(grazer)
        self.assertEqual((grazer.species, decode_body(grazer.dna)["species"], grazer.meat_lean), ("omnivore", "omnivore", 0.0))  # its young too
        grazer.carried_bone = 1
        simulation._eat_marrow(grazer)
        self.assertEqual(grazer.meat_lean, 0.0)  # only grazers lean

    def test_a_grazer_eating_cooked_meat_leans_toward_meat_half_as_much_as_from_marrow(self):
        sm = simulation_module
        simulation = Simulation(10, 40, 0, seed=1)
        grazer = simulation._add_agent(encode_dna("grazer", size=3, carrion=7), 2, 20)
        simulation._index_cells()
        grazer.cooked_meat = 2
        simulation._eat_carried(grazer)
        self.assertEqual(grazer.cooked_meat, 1)
        self.assertAlmostEqual(grazer.meat_lean, sm.MARROW_LEAN * sm.COOKED_LEAN)
        grazer.meat_lean = 1.0 - sm.MARROW_LEAN * sm.COOKED_LEAN / 2
        simulation._eat_carried(grazer)
        self.assertEqual((grazer.species, grazer.meat_lean), ("omnivore", 0.0))

    def test_a_predator_may_eat_cooked_fruit_not_raw_fed_a_share_and_leans_toward_omnivore(self):
        sm = simulation_module
        simulation = Simulation(10, 40, 0, seed=1)
        predator = simulation._add_agent(encode_dna("predator"), 2, 20)
        simulation._index_cells()
        self.assertEqual(Simulation.fruit_share(predator, False), 0.0)
        self.assertAlmostEqual(Simulation.fruit_share(predator, True), sm.BROWSING["omnivore"] * sm.PREDATOR_COOKED_FRUIT)
        predator.carried_fruit, predator.cooked_fruit, predator.hunger = 1, 2, 50
        simulation._eat_carried(predator)
        self.assertEqual((predator.cooked_fruit, predator.carried_fruit), (1, 1))
        self.assertLess(predator.hunger, 50)
        self.assertAlmostEqual(predator.meat_lean, sm.MARROW_LEAN * sm.COOKED_LEAN)
        predator.meat_lean = 1.0 - sm.MARROW_LEAN * sm.COOKED_LEAN / 2
        simulation._eat_carried(predator)
        self.assertEqual(predator.species, "omnivore")

    def test_asking_a_stuck_goal_and_calls_counted_and_come_free_after_a_call_with_one_beside_is_relief(self):
        sm = simulation_module
        world = Simulation(width=80, height=80, population=0, seed=3)
        animal = world._add_agent(encode_dna("grazer", sociability=7), 30, 30)
        friend = world._add_agent(encode_dna("grazer", sociability=7), 31, 30)
        world._index_cells()
        bow = ACTIONS.index("make_bow")
        animal.goal_kind, animal.goal_target, animal.goal_desire, animal.goal_need, animal.goal_turn = sm.GOAL_FOR_DEED, bow, True, -1, world.turn - 1
        animal.want_deeds = [0.0] * len(ACTIONS)
        animal.want_deeds[bow] = 0.5
        animal.spark_deeds = [0.0] * len(ACTIONS)
        animal.spark_deeds[bow] = 0.5
        animal.relief_deeds = [[0.0] * len(ACTIONS) for _ in range(6)]
        animal.relief_things = [[0.0] * 21 for _ in range(6)]
        senses, _, _ = world._sense(animal)
        self.assertEqual(animal.goal_kind, sm.GOAL_FOR_DEED)
        self.assertTrue(animal.stuck)
        self.assertEqual(senses[SENSES.index("goal_stuck")], 1.0)  # it senses its goal stuck
        self.assertEqual(animal.stuck_turns, 1)
        animal.help_call_turn = world.turn
        friend.help_to, friend.help_deed, friend.help_kind, friend.help_turn, friend.help_pending = animal.identifier, ACTIONS.index("give"), sm.HELP_GAVE, world.turn, False
        world._settle_help()
        self.assertTrue(friend.help_pending)
        friend.help_turn = world.turn - 1
        animal.goal_target = ACTIONS.index("go_east")
        animal.want_deeds, animal.spark_deeds = [0.0] * len(ACTIONS), [0.0] * len(ACTIONS)  # nothing pulls it back to the bow
        world._sense(animal)
        self.assertFalse(animal.stuck)
        self.assertEqual(animal.unstuck_after_call, 1)
        before, helper_before = animal.reward, friend.reward
        world._settle_help()
        self.assertEqual((animal.helped, animal.helped_turn, friend.helping, friend.help_given[sm.HELP_GAVE], friend.help_to), (1, world.turn, 1, 1, -1))
        self.assertGreater(animal.reward, before)
        self.assertGreater(friend.reward, helper_before)
        animal.help_call_turn = world.turn
        friend.heard_from = animal.identifier
        world._sense(friend)
        self.assertEqual(friend.helping, 1)  # merely beside: no help

    def test_projects_learnt_taken_up_progress_felt_steps_sought_leaders_instruct_and_plans_confided(self):
        sm = simulation_module
        with patch.multiple(sm, PROJECT_EVERY=1, PROJECT_PULL=2.0, INSTRUCTED_PULL=2.0):
            world = Simulation(width=80, height=80, population=0, seed=3)
            leader = world._add_agent(encode_dna("grazer", patience=7, curiosity=7), 30, 30)
            follower = world._add_agent(encode_dna("grazer"), 31, 30)
            world._index_cells()
            leader.aim_sampled, leader.aim_last, leader.aim_good, leader.aim_good_drift = True, [0.0] * 15, 4.0, 0.0
            leader.aim_agree = [0.0] * 15
            leader.aim_agree[sm.SELF_GEAR] = 0.9  # it has moved its way, with good, nearly always
            leader.bow = True
            world._sense(leader)
            self.assertGreater(leader.aim_value[sm.SELF_GEAR], 0.0)
            self.assertEqual((leader.project_aim, leader.project_dir, leader.projects_taken), (sm.SELF_GEAR, 1, 1))
            leader.project_last = 0.0
            senses, _, _ = world._sense(leader)
            self.assertGreaterEqual(leader.project_progress_turns, 1)
            self.assertEqual(senses[SENSES.index("plan")], 1.0)
            self.assertEqual(senses[SENSES.index("plan_self")], 1.0)
            rest = ACTIONS.index("rest")
            leader.project_deeds = [0.0] * len(ACTIONS)
            leader.project_deeds[rest] = 0.5
            leader.goal_kind = sm.NO_GOAL
            senses, _, situation = world._sense(leader)
            self.assertEqual((leader.goal_kind, leader.goal_target, leader.goal_project), (sm.GOAL_FOR_DEED, rest, True))
            self.assertEqual(senses[SENSES.index("goal_project")], 1.0)
            world._act(leader, "rest", situation)
            self.assertEqual((leader.shown_step, leader.plan_open), (rest, True))
            leader.shown_turn = world.turn - 1  # shown last turn
            follower.follows = leader.identifier
            follower.known.append(sm.Acquaintance(leader.identifier, sm.REGARD_STRONG, 0))
            senses, _, _ = world._sense(follower)
            self.assertEqual((follower.goal_kind, follower.goal_target, follower.goal_instructed, follower.instructed_by),
                             (sm.GOAL_FOR_DEED, rest, True, leader.identifier))
            self.assertEqual(senses[SENSES.index("goal_instructed")], 1.0)
            _, _, situation = world._sense(leader)
            situation["addressee"] = follower
            follower.project_aim = -1
            leader.project_deeds = [0.0] * len(ACTIONS)
            leader.project_deeds[rest] = 0.5
            leader.goal_kind = sm.NO_GOAL
            leader.deeds = [[sm.FIRST_CALL, 1, -1, rest, 1.0, 0], [sm.FIRST_CALL + 1, 2, -1, ACTIONS.index("dig"), 1.0, 0]]
            follower.deeds = []
            world._act(leader, "confide", situation)
            self.assertEqual([(w[0], w[3]) for w in follower.deeds], [(sm.FIRST_CALL, rest)])  # the step's word, not dig's
            self.assertEqual(world.deed_tally[follower.species]["confided"], 1)
            self.assertEqual((follower.project_deeds[rest], follower.project_deeds[ACTIONS.index("dig")]), (0.5, 0.0))  # and the steps
            self.assertEqual((leader.confided, follower.confided_to, follower.project_aim, follower.project_confided, follower.project_from),
                             (1, 1, sm.SELF_GEAR, True, leader.identifier))
            self.assertGreater(follower.aim_value[sm.SELF_GEAR], 0.0)
            follower.project_aim, follower.project_dir, follower.project_confided, follower.in_want = sm.GROUP_OWN, -1, False, False
            world._sense(follower)
            self.assertNotEqual(follower.project_aim, sm.GROUP_OWN)  # to thin its own, dropped once fed

    def test_vendetta_struck_makes_an_enemy_sought_and_a_challenge_is_a_duel_the_loser_shamed(self):
        sm = simulation_module
        world = Simulation(width=80, height=80, population=0, seed=3)
        victim = world._add_agent(encode_dna("grazer", aggression=7, size=7), 30, 30)
        striker = world._add_agent(encode_dna("grazer", size=0), 31, 30)
        world._index_cells()
        world._attack(striker, victim)
        self.assertTrue(victim.alive)
        self.assertEqual([e[0] for e in victim.enemies], [striker.identifier])
        self.assertAlmostEqual(victim.enemies[0][1], sm.ENEMY_STRUCK)
        victim.enemies[0][1] = 1.0
        victim.relief_deeds = [[0.0] * len(ACTIONS) for _ in range(6)]
        victim.relief_things = [[0.0] * 21 for _ in range(6)]
        victim.want_deeds, victim.want_things, victim.relief_ones = [0.0] * len(ACTIONS), [0.0] * 21, []
        victim.goal_kind = sm.NO_GOAL
        senses, _, _ = world._sense(victim)
        self.assertGreater(victim.enemies[0][2], 0.0)
        self.assertEqual((victim.goal_kind, victim.goal_target, victim.goal_vendetta, victim.vendettas_formed),
                         (sm.GOAL_FOR_ONE, striker.identifier, True, 1))
        self.assertEqual(senses[SENSES.index("goal_enemy")], 1.0)
        leader = world._add_agent(encode_dna("grazer"), 40, 40)
        rival = world._add_agent(encode_dna("grazer"), 41, 40)
        onlooker = world._add_agent(encode_dna("grazer"), 42, 40)
        world._index_cells()
        leader.realm = rival.realm = onlooker.realm = 7
        leader.leader = True
        _, options, situation = world._sense(rival)
        self.assertIs(situation["challenge_to"], leader)
        self.assertIn(ACTIONS.index("challenge"), options)
        world._act(rival, "challenge", situation)
        self.assertEqual(rival.challenges_made, 1)
        rival.health = rival.max_health * 0.4
        world._settle_fights()
        self.assertEqual((leader.challenges_faced, leader.challenges_held, rival.humbled_until), (1, 1, world.turn + sm.CHALLENGE_HUMBLED))
        regard = {known.identifier: known.regard for known in onlooker.known}
        self.assertLess(regard.get(rival.identifier, 0.0), 0.0)
        self.assertGreater(regard.get(leader.identifier, 0.0), 0.0)

    def test_a_child_hearing_its_parent_call_learns_the_call_and_what_the_parent_did_a_strangers_not(self):
        simulation = Simulation(30, 30, 0, seed=1)
        parent = simulation._add_agent(encode_dna("grazer"), 5, 5)
        stranger = simulation._add_agent(encode_dna("grazer"), 4, 5)
        child = simulation._add_agent(encode_dna("grazer"), 6, 5)
        child.mother = parent.identifier
        for caller in (parent, stranger):
            caller.last_senses, caller.last_call, caller.last_choice = [1.0] + [0.0] * (len(simulation_module.SENSES) - 1), simulation_module.FIRST_CALL + 2, 0
        child.last_senses = [0.0, 1.0] + [0.0] * (len(simulation_module.SENSES) - 2)
        child.heard_turn = simulation.turn
        with patch.object(type(child), "infant", new=property(lambda self: True)):
            child.heard_from = stranger.identifier
            self.assertEqual(simulation._parent_lessons(child, 5.0, 4.0), [])  # a stranger's call
            child.heard_from = parent.identifier
            self.assertEqual(simulation._parent_lessons(child, 5.0, 4.0),
                             [(child.last_senses, simulation_module.call_output(simulation_module.FIRST_CALL + 2), 4.0),  # where it was itself
                              (child.last_senses, sound_output(1, -1), 4.0),  # its whole call: one sound, then stopping
                              (child.last_senses, 0, 5.0)])
            with patch("tools.Simulation.COPY_OWN_SENSES", 0):  # or, as before, where its parent was
                self.assertEqual(simulation._parent_lessons(child, 5.0, 4.0),
                                 [(parent.last_senses, simulation_module.call_output(simulation_module.FIRST_CALL + 2), 4.0),
                                  (parent.last_senses, sound_output(1, -1), 4.0),
                                  (child.last_senses, 0, 5.0)])

    @patch.object(simulation_module, "CALL_EFFORT", 0.0)
    @patch.object(simulation_module, "CALL_COST", 0.3)  # as it was before 3.214, so the cost shows
    def test_by_the_call_baseline_a_call_learns_its_own_part_and_a_copier_takes_the_callers(self):
        simulation = Simulation(30, 30, 0, seed=1)
        caller = simulation._add_agent(encode_dna("grazer"), 5, 5)
        learner = simulation._add_agent(encode_dna("grazer"), 6, 5)
        one = (0.5 + caller.feeling("appetite")) * simulation_module.CALL_COST / 100
        caller.last_call = simulation_module.ALERT_CALL
        self.assertAlmostEqual(Simulation._call_cost(caller), one)  # the alert is one sound
        caller.last_call, caller.last_sounds = simulation_module.FIRST_CALL + 2, [1, 4]
        self.assertAlmostEqual(Simulation._call_cost(caller), 3 * one)
        with patch.object(simulation_module, "CALL_EFFORT", 0.2):  # the effort, once a call however long
            self.assertAlmostEqual(Simulation._call_cost(caller), 3 * one + 0.2)
        caller.last_call = simulation_module.SILENT
        self.assertEqual(Simulation._call_cost(caller), 0.0)
        caller.call_part, learner.call_part = 0.4, -0.1
        with patch.object(simulation_module, "CALL_BASELINE", 1.0):
            self.assertAlmostEqual(Simulation._copied_call_target(learner, caller, -0.1), 0.4)  # as the caller valued it
        with patch.object(simulation_module, "CALL_BASELINE", 0.0):
            self.assertAlmostEqual(Simulation._copied_call_target(learner, caller, 30.0), 30.0)  # the learner's own turn
        caller.last_call, caller.last_sounds, caller.habit_pull, caller.call_whole = simulation_module.FIRST_CALL + 1, [3, -1], 0.2, 3.0
        cost = (0.5 + caller.feeling("appetite")) * simulation_module.CALL_COST * 2 / 100
        with patch.object(simulation_module, "CALL_BASELINE", 0.0):
            self.assertAlmostEqual(Simulation._silence_target(caller, 3.0), 3.0 - simulation_module.CALL_HABIT * 0.2 + cost)
        with patch.object(simulation_module, "CALL_BASELINE", 1.0):
            self.assertAlmostEqual(Simulation._silence_target(caller, 3.0), 0.0)  # silence's own part is nothing
        from tools.Brain import choice_odds
        self.assertAlmostEqual(choice_odds([0.0, 0.2], [0, 1], 0.1)[1], 1 / (1 + math.exp(-2.0)))  # calls' own temperature

    def test_a_sharer_brings_its_food_to_the_store_nearest_its_herds_middle_glad_as_it_is_generous(self):
        simulation = Simulation(30, 30, 0, seed=1)
        sharer = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        simulation.fires[(9, 5)] = (simulation.turn + 10, -1)
        simulation.fruit_piles[(3, 5)] = 1
        self.assertEqual(simulation._herd_store(sharer, (10, 5), 6), (9, 5))  # the fire, nearer the herd's middle
        self.assertEqual(simulation._herd_store(sharer, (1, 5), 6), (3, 5))  # the pile, nearer a middle the other way
        sharer.mind["sociability"] = 7.0
        sharer.carried_fruit, sharer.cooked_meat, sharer.reward = 2, 1, 0.0
        for _ in range(6):
            if sharer.cooked_meat:
                simulation._provision(sharer, (9, 5))
        self.assertEqual(sharer.carried_fruit + sharer.cooked_meat, 0)
        self.assertLessEqual(abs(sharer.x - 9) + abs(sharer.y - 5), 1)
        self.assertEqual((simulation.fruit_piles[(sharer.x, sharer.y)], simulation.cooked_meat_piles[(sharer.x, sharer.y)]), (2, 1))
        self.assertGreater(Simulation._generosity(sharer), 0)
        self.assertAlmostEqual(sharer.reward, simulation_module.SHARE_JOY * Simulation._generosity(sharer))
        for trait in ("patience", "sociability", "empathy"):
            sharer.mind[trait] = 0.0
        sharer.mind["appetite"] = 7.0  # the greedy
        self.assertLess(Simulation._generosity(sharer), 0)
        sharer.carried_fruit, sharer.reward = 1, 0.0
        simulation._provision(sharer, (9, 5))
        self.assertLess(sharer.reward, 0)  # uneasy to give it up
        friend = simulation._add_agent(encode_dna("omnivore", size=3), sharer.x, sharer.y + 1)
        simulation._index_cells()
        sharer.known.append(simulation_module.Acquaintance(friend.identifier, simulation_module.REGARD_STRONG, 0))
        sharer.mind["kinship"] = 7.0
        sharer.carried_fruit, sharer.reward = 1, 0.0
        simulation._provision(sharer, (9, 5))
        self.assertAlmostEqual(sharer.reward, simulation_module.SHARE_JOY * Simulation._generosity(sharer)
                               + simulation_module.KIN_SHARE_JOY * sharer.feeling("kinship"))
        self.assertGreater(sharer.reward, 0)  # greedy, yet glad to share with a friend

    def test_worked_land_left_untended_goes_wild_its_bone_with_it(self):
        simulation = Simulation(10, 40, 0, seed=1)
        temperate = max(y for y in range(40) if simulation_module.zone_temperature(y, 40) == simulation_module.MEDIUM)
        farmer = simulation._add_agent(encode_dna("omnivore", size=3), 6, temperate)
        farmer.weapon = 2
        simulation._dig(farmer)
        simulation.fertilized.add((6, temperate))
        self.assertEqual(simulation.tended[(6, temperate)], simulation.turn)
        simulation._go_fallow()
        self.assertIn((6, temperate), simulation.arable)  # tended just now
        with patch("tools.Simulation.FALLOW_YEARS", 0):
            simulation._go_fallow()
        self.assertIn((6, temperate), simulation.arable)  # never, at 0
        farmer.y = (temperate + 20) % 40  # away, so it can't tend it again as the turn passes
        simulation.advance()
        with patch("tools.Simulation.FALLOW_YEARS", 1e-9):  # as if a year had passed untended
            simulation._go_fallow()
        self.assertNotIn((6, temperate), simulation.arable)
        self.assertNotIn((6, temperate), simulation.fertilized)

    def test_crushed_bone_gives_a_scavenger_marrow_or_fertilizes_worked_land(self):
        simulation = Simulation(10, 40, 0, seed=1)
        temperate = max(y for y in range(40) if simulation_module.zone_temperature(y, 40) == simulation_module.MEDIUM)
        scavenger = simulation._add_agent(encode_dna("omnivore", size=3, carrion=7), 2, temperate)
        farmer = simulation._add_agent(encode_dna("omnivore", size=3, carrion=0), 6, temperate)
        simulation._index_cells()
        self.assertGreater(scavenger.scavenger, 0)
        scavenger.carried_bone = 1
        self.assertFalse(simulation._can_crush(scavenger))  # nothing to crush it with
        scavenger.carried_stone = 1
        self.assertTrue(simulation._can_crush(scavenger))
        scavenger.hunger = 90.0
        simulation._eat_marrow(scavenger)
        self.assertEqual((scavenger.carried_bone, scavenger.carried_stone), (0, 1))  # the stone kept
        self.assertLess(scavenger.hunger, 90.0)
        simulation.bone_piles[(2, temperate)] = 1  # or a bone from the pile it stands on
        simulation._eat_marrow(scavenger)
        self.assertNotIn((2, temperate), simulation.bone_piles)
        fed = scavenger.hunger
        simulation._eat_marrow(scavenger)  # as when another took the last bone first this turn
        self.assertEqual((scavenger.last_action, scavenger.hunger), ("found no bone", fed))

        farmer.weapon, farmer.carried_bone = 2, 1
        simulation.arable |= {(6, temperate), (2, temperate)}
        farmer.reward = 0.0
        simulation._fertilize(farmer)
        self.assertIn((6, temperate), simulation.fertilized)
        self.assertEqual(farmer.carried_bone, 0)
        self.assertAlmostEqual(farmer.reward, simulation_module.FERTILIZING_JOY * (0.5 + farmer.feeling("curiosity")))
        farmer.carried_seed = scavenger.carried_seed = 1
        simulation._plant_seed(farmer)  # fed with bone
        simulation._plant_seed(scavenger)  # not
        simulation.agents = [plant for plant in simulation.agents if plant not in (farmer, scavenger)]  # out of the way
        simulation._index_cells()
        simulation.turn += simulation_module.PLANT_GESTATION // 2
        simulation._germinate()
        waiting = {(seed[0], seed[1]) for seed in simulation.seeds}
        self.assertNotIn((6, temperate), waiting)  # sprouted in half the time
        self.assertNotIn((6, temperate), simulation.fertilized)  # the bone spent on it
        self.assertIn((2, temperate), waiting)

    def test_a_road_takes_three_turns_clears_its_square_joins_shelters_and_is_easy_going(self):
        simulation = Simulation(30, 30, 0, seed=1)
        builder = simulation._add_agent(encode_dna("omnivore", size=7), 4, 5)
        plant = simulation._add_agent(encode_dna("plant"), 5, 5)
        simulation._index_cells()
        simulation.shelters |= {(3, 5), (7, 5)}
        builder.weapon = 3
        builder.mind["curiosity"] = 7.0
        inspiration = simulation_module.ROAD_THRILL * builder.feeling("curiosity")

        def lay(x):  # a whole section at x, 5; the reward of its last turn
            builder.x = x
            simulation._index_cells()
            for turn in range(1, simulation_module.ROAD_TURNS):
                builder.reward = 0.0
                simulation._build_road(builder)
                self.assertAlmostEqual(builder.reward, inspiration * turn / simulation_module.ROAD_TURNS)
                self.assertNotIn((x, 5), simulation.roads)
            builder.reward = 0.0
            stone = builder.carried_stone
            simulation._build_road(builder)
            self.assertIn((x, 5), simulation.roads)
            self.assertEqual(builder.carried_stone, stone - simulation_module.ROAD_STONES)  # laid into it
            return builder.reward

        builder.carried_stone = 3 * simulation_module.ROAD_STONES
        simulation.grass[(5, 5)] = 3
        self.assertAlmostEqual(lay(4), 2 * inspiration)  # beside one shelter only
        self.assertAlmostEqual(lay(5), 2 * inspiration)
        self.assertNotIn((5, 5), simulation.grass)  # cleared
        self.assertFalse(plant.alive)
        self.assertAlmostEqual(lay(6), 2 * inspiration + simulation_module.ROAD_LINK_JOY * (0.5 + builder.feeling("curiosity")))  # the two joined
        self.assertEqual(builder.last_action, "joined shelters by road")

        walker = simulation._add_agent(encode_dna("omnivore", size=7), 4, 5)
        rambler = simulation._add_agent(encode_dna("omnivore", size=7), 4, 8)
        simulation._index_cells()
        simulation._act(walker, "walk_east", {})
        simulation._act(rambler, "walk_east", {})
        self.assertEqual(walker.x, 5)
        self.assertGreater(walker.stamina, rambler.stamina)  # half a step's cost by road
        self.assertAlmostEqual(walker.road_known, 1 / DAY_LENGTH)  # remembered
        self.assertEqual(rambler.road_known, 0.0)
        walker.road_known, walker.weapon = 1.0, 3  # one who knows roads longs to lay them, whatever its curiosity
        walker.mind["curiosity"] = 0.0
        walker.carried_stone = simulation_module.ROAD_STONES  # what a road needs, carried
        walker.x, walker.y = 9, 9
        walker.reward = 0.0
        simulation._build_road(walker)
        self.assertAlmostEqual(walker.reward, simulation_module.ROAD_THRILL * (walker.feeling("curiosity") + simulation_module.ROAD_LONGING) / simulation_module.ROAD_TURNS)

    def test_a_fire_of_its_own_comforts_and_a_strangers_does_not(self):
        simulation = Simulation(30, 30, 0, seed=1)
        lighter = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        stranger = Bitzkey(2, encode_dna("predator", size=3), 20, 20)
        lighter.weapon = 2
        lighter.carried_wood += 1  # the second stick, rubbed against its club
        simulation._light_fire(lighter)
        lighter.weapon = 0  # the club, kept, set aside: its ease apart from the fire's
        without = {"kin": 0, "others": 0, "threats": 0}
        seen = {**without, "fire": (5, 5)}
        self.assertAlmostEqual(simulation._hearth(lighter, seen), FIRE_COMFORT)
        self.assertEqual(simulation._hearth(stranger, seen), 0.0)
        self.assertEqual(simulation._hearth(lighter, without), 0.0)

    def test_feeding_a_fire_pays_a_friends_fire_welcomes_and_a_fire_shared_bonds(self):
        from tools.Simulation import FIRE_FEED_JOY
        simulation = Simulation(30, 30, 0, seed=1)
        lighter = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        friend = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        simulation._index_cells()
        lighter.weapon, lighter.carried_wood = 2, 1
        lighter.carried_wood += 1  # the second stick, rubbed against its club
        simulation._light_fire(lighter)
        lighter.reward = 0.0
        simulation._feed_fire(lighter, (5, 5))
        self.assertAlmostEqual(lighter.reward, FIRE_FEED_JOY)
        self.assertFalse(simulation._fire_friendly(friend, (5, 5)))  # omnivores live alone: a stranger's fire
        for _ in range(20):
            simulation._note_deed(friend, lighter, 1.0)
        self.assertTrue(simulation._fire_friendly(friend, (5, 5)))  # a friend's welcomes
        before = simulation._regard_for(lighter, friend)
        simulation._share_hearths([(lighter, None, None, {"fire": (5, 5)}), (friend, None, None, {"fire": (5, 5)})])
        self.assertGreater(simulation._regard_for(lighter, friend), before)

    def test_an_option_never_taken_is_hoped_for_as_well_as_the_average_until_tried(self):
        from tools.Simulation import hope_for_untried
        animal = Bitzkey(1, encode_dna("omnivore"), 5, 5)
        eat, rest, feed = ACTIONS.index("eat"), ACTIONS.index("rest"), ACTIONS.index("feed_fire")
        valued = [0.0] * len(ACTIONS)
        valued[eat], valued[rest], valued[feed] = 20.0, 10.0, -3.0
        self.assertEqual(hope_for_untried(animal, valued, [eat, rest, feed])[feed], -3.0)  # nothing tried yet
        animal.last_tried = {"eat": 1, "rest": 1}
        hoped = hope_for_untried(animal, valued, [eat, rest, feed])
        self.assertAlmostEqual(hoped[feed], 15.0)
        self.assertEqual(hoped[eat], 20.0)
        animal.last_tried["feed_fire"] = 2
        self.assertEqual(hope_for_untried(animal, valued, [eat, rest, feed])[feed], -3.0)

    def test_defending_a_herd_mate_bonds_the_defended_most_and_the_defender_too(self):
        simulation = Simulation(30, 30, 0, seed=1)
        victim = simulation._add_agent(encode_dna("grazer"), 5, 10)
        defender = simulation._add_agent(encode_dna("grazer"), 6, 10)
        attacker = simulation._add_agent(encode_dna("predator", size=7), 7, 10)
        simulation._index_cells()
        victim.assailant = attacker.identifier
        simulation._defend(defender, attacker, for_herd=True)
        grateful, bonded = simulation._regard_for(victim, defender), simulation._regard_for(defender, victim)
        self.assertGreater(bonded, 0.0)
        self.assertGreater(grateful, bonded)

    def test_a_craft_that_works_a_weapons_harm_and_armours_saving_are_each_a_joy(self):
        simulation = Simulation(30, 30, 0, seed=1)
        crafter = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        crafter.mind["curiosity"] = 7.0
        crafter.carried_wood = crafter.carried_bone = 1
        crafter.craft_tries[2] = 9
        crafter.reward = 0.0
        simulation._make_gear(crafter, "make_club")
        self.assertAlmostEqual(crafter.reward, CRAFT_JOY * 1.5 + DON_JOY * TOOL_JOY)  # half plus a full curiosity, and glad of a weapon
        crafter.craft_tries[1] = 9
        crafter.reward = 0.0
        simulation._make_gear(crafter, "make_bone_armour")
        self.assertAlmostEqual(crafter.reward, CRAFT_JOY * 0.75 + DON_JOY * ARMOUR_JOY)  # armour, half, and glad of it
        striker = Bitzkey(2, encode_dna("omnivore", size=3), 8, 8)
        victim = Bitzkey(3, encode_dna("grazer", size=3), 8, 9)
        striker.reward = victim.reward = 0.0
        Simulation._gear_pays(striker, victim, 3.0)
        self.assertEqual((striker.reward, victim.reward), (0.0, 0.0))  # bare-handed
        striker.weapon = 2
        Simulation._gear_pays(striker, victim, 3.0)
        self.assertAlmostEqual(striker.reward, TOOL_JOY * 3.0 * (1 - 1 / WEAPON_FORCE) / victim.max_health)
        self.assertEqual(victim.reward, 0.0)
        victim.armour_worn = 1
        Simulation._gear_pays(striker, victim, 3.0)
        saved = victim.reward
        self.assertGreater(saved, 0)
        Simulation._gear_pays(striker, victim, 6.0)
        self.assertAlmostEqual(victim.reward, 3 * saved)  # the bigger the blow, the more it saved

    def test_a_wagon_is_made_hitched_dragged_and_unhitched_with_what_it_holds(self):
        simulation = Simulation(30, 30, 0, seed=1)
        maker = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        maker.weapon = 1  # a bone axe
        maker.carried_stone, maker.carried_wood = simulation_module.WAGON_STONE, simulation_module.WAGON_WOOD
        maker.crafts = 1 << 6
        maker.craft_tries[6] = 10
        simulation._make_gear(maker, "make_wagon")
        self.assertEqual(len(simulation.wagons), 1)
        self.assertEqual((maker.carried_stone, maker.carried_wood, maker.weapon, maker.wagon), (0, 0, 1, -1))  # the axe kept, left for any
        alone = maker.capacity
        simulation._hitch(maker, 0)
        self.assertEqual(maker.capacity, alone + simulation_module.SHELTER_UNITS)
        self.assertTrue(simulation._under_cover(maker))
        maker.carried_stone = alone + 2
        simulation._unhitch(maker)
        self.assertLessEqual(maker.load, alone)
        self.assertEqual(simulation.wagons[0][3][0], 2)  # the stones it could not carry, left in the wagon
        self.assertTrue(simulation._under_cover(maker))  # standing by it
        simulation._hitch(maker, 0)
        self.assertEqual(maker.carried_stone, alone + 2)  # and taken up again
        self.assertEqual(Simulation._value_of(maker, simulation_module.WAGON_GOOD), 1)

    def test_struck_from_afar_it_shoots_back_if_it_has_arrows_else_charges(self):
        simulation = Simulation(30, 30, 0, seed=1)
        archer = simulation._add_agent(encode_dna("predator", size=3), 5, 5)
        target = simulation._add_agent(encode_dna("omnivore", size=7, sight=4), 9, 5)
        simulation._index_cells()
        target.assailant = archer.identifier  # as if an arrow had struck it
        situation = simulation._sense(target)[2]
        self.assertIs(situation["defend_target"], archer)
        simulation._do(target, "defend", situation)
        self.assertEqual(target.last_action, "charged")
        self.assertLess(abs(target.x - archer.x) + abs(target.y - archer.y), 4)  # closer
        target.x, target.bow, target.bow_uses = 9, True, 5
        situation = simulation._sense(target)[2]
        simulation._do(target, "defend", situation)
        self.assertEqual(target.bow_uses, 4)  # an arrow back
        weak = simulation._add_agent(encode_dna("grazer", size=3, strength=0), 6, 5)  # too weak to strike back
        simulation._index_cells()
        weak.assailant = archer.identifier
        self.assertNotIn(ACTIONS.index("defend"), simulation._sense(weak)[1])
        weak.bow, weak.bow_uses = True, 3  # but any with arrows may answer, however weak, close by too
        senses, options, situation = simulation._sense(weak)
        self.assertIn(ACTIONS.index("defend"), options)
        simulation._do(weak, "defend", situation)
        self.assertEqual(weak.bow_uses, 2)

    def test_one_who_sees_the_caller_it_hears_may_read_what_it_meant_by_its_intellect(self):
        from tools.Brain import OUTPUTS, WISH, POINT
        simulation = Simulation(30, 30, 0, seed=1)
        caller = simulation._add_agent(encode_dna("predator", size=3), 10, 10)
        listener = simulation._add_agent(encode_dna("predator", size=3, sight=4), 12, 10)
        simulation._index_cells()
        caller.last_senses, caller.last_call, caller.last_choice = [0.0] * len(SENSES), simulation_module.FIRST_CALL, ACTIONS.index("hunt")
        caller.intent, caller.point, caller.point_turn = 4, 0, simulation.turn - 1  # wish_eat, pointing at the first outside thing
        listener.last_senses, listener.heard_from, listener.heard_turn = [0.0] * len(SENSES), caller.identifier, simulation.turn
        listener.mind["intellect"] = 0.0
        self.assertEqual(simulation._body_language_lessons(listener, 1.0, 5.0), [])  # none of it, however plainly seen
        listener.mind["intellect"] = 7.0
        with patch("tools.Simulation.BODY_LANGUAGE", 1.0):  # read whenever seen
            listener.x = 25  # out of sight: only heard
            self.assertEqual(simulation._body_language_lessons(listener, 1.0, 5.0), [])
            listener.x = 12
            lessons = simulation._body_language_lessons(listener, 1.0, 5.0)
        self.assertEqual([(action, target) for _, action, target in lessons],
                         [(simulation_module.call_output(simulation_module.FIRST_CALL), 5.0), (sound_output(1, -1), 5.0), (ACTIONS.index("hunt"), 1.0),
                          (POINT, 5.0), (POINT, 5.0)])  # what it pointed at; not what it wanted

    def test_a_whole_fruit_may_be_planted_and_feeds_the_ground_as_if_fertilized(self):
        simulation = Simulation(30, 30, 0, seed=1)
        farmer = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        farmer.carried_fruit, farmer.carried_seed = 1, 1
        simulation._plant_seed(farmer)
        self.assertEqual((farmer.carried_seed, farmer.carried_fruit), (0, 1))  # the seed first
        self.assertNotIn((5, 5), simulation.fertilized)
        farmer.x = 7
        simulation._plant_seed(farmer)
        self.assertEqual((farmer.carried_fruit, farmer.last_action), (0, "planted a fruit"))
        self.assertIn((7, 5), simulation.fertilized)
        simulation._plant_seed(farmer)
        self.assertEqual(farmer.last_action, "had nothing to plant")

    def test_felling_a_plant_gives_a_seed_for_each_fruit_it_would_bear(self):
        simulation = Simulation(30, 30, 0, seed=1)
        feller = simulation._add_agent(encode_dna("omnivore", size=7), 5, 5)
        plant = simulation._add_agent(encode_dna("plant"), 6, 5)
        feller.weapon = 3  # a stone axe
        simulation._index_cells()
        fruit = Simulation.fruit_capacity(plant)
        simulation._cut(feller, plant)
        self.assertFalse(plant.alive)
        self.assertEqual(feller.carried_seed, min(fruit, feller.capacity))

    def test_arrows_restore_a_bow_its_own_or_anothers_beside_it_empty_or_not(self):
        simulation = Simulation(30, 30, 0, seed=1)
        bow = simulation_module.CRAFTS.index("make_bow")
        archer = simulation._add_agent(encode_dna("predator", size=3), 5, 5)
        archer.crafts = 1 << bow
        archer.bow, archer.bow_uses, archer.carried_wood = True, 3, 1
        simulation._index_cells()
        simulation._craft_arrows(archer, archer)
        self.assertEqual((archer.bow_uses, archer.carried_wood, archer.craft_tries[bow]), (simulation_module.BOW_USES, 0, 1))
        self.assertGreater(archer.reward, 0)
        fletcher = simulation._add_agent(encode_dna("predator", size=3), 10, 10)
        friend = simulation._add_agent(encode_dna("predator", size=3), 11, 10)
        fletcher.crafts = 1 << bow
        simulation._add_to_pile(simulation.wood_piles, (10, 11), 1)  # a wood at hand, not carried
        friend.bow, friend.bow_uses = True, 0  # its arrows spent, the bow kept, empty
        simulation._index_cells()
        regard = simulation._regard_for(friend, fletcher)
        simulation._craft_arrows(fletcher, friend)
        self.assertEqual(friend.bow_uses, simulation_module.BOW_USES)
        self.assertNotIn((10, 11), simulation.wood_piles)
        self.assertGreater(simulation._regard_for(friend, fletcher), regard)  # a gift
        friend.bow, friend.bow_uses = False, 0  # no bow at all
        simulation._add_to_pile(simulation.wood_piles, (10, 11), 1)
        simulation._craft_arrows(fletcher, friend)
        self.assertEqual((friend.bow_uses, fletcher.last_action), (0, "had nothing to craft"))

    @patch("tools.Simulation.OFF_HOURS_SIGHT", 0.5)  # the rule as it stands, here alone
    def test_each_sees_less_out_of_its_own_hours(self):
        simulation = Simulation(30, 30, 0, seed=1)
        dark = next(x for x in range(30) if simulation.night(x))
        light = next(x for x in range(30) if not simulation.night(x))
        agent = simulation._add_agent(encode_dna("grazer", sight=4), dark, 5)
        self.assertFalse(agent.nocturnal)
        self.assertEqual(simulation._sight_now(agent), max(1, round(agent.sight * simulation_module.OFF_HOURS_SIGHT)))
        self.assertLess(simulation._sight_now(agent), agent.sight)
        agent.x = light
        self.assertEqual(simulation._sight_now(agent), agent.sight)
        night_owl = simulation._add_agent(encode_dna("grazer", sight=4) | NOCTURNAL, light, 6)
        self.assertLess(simulation._sight_now(night_owl), night_owl.sight)  # the nocturnal, dazzled by day
        night_owl.x = dark
        self.assertEqual(simulation._sight_now(night_owl), night_owl.sight)  # and at home in the dark

    def test_gluttony_rises_with_appetite_falls_with_kinship_and_a_needless_meal_is_an_unease(self):
        agent = Bitzkey(1, encode_dna("grazer", size=3), 5, 5)
        agent.mind["appetite"], agent.mind["kinship"] = 7.0, 0.0
        self.assertAlmostEqual(Simulation._gluttony(agent), 1.0)
        self.assertAlmostEqual(Simulation._gluttony_unease(agent, 0.0), 0.0)  # the wholly gluttonous feel none
        agent.mind["appetite"], agent.mind["kinship"] = 0.0, 7.0
        self.assertAlmostEqual(Simulation._gluttony_unease(agent, 0.0), simulation_module.GLUTTONY_UNEASE)
        self.assertAlmostEqual(Simulation._gluttony_unease(agent, 25.0), simulation_module.GLUTTONY_UNEASE / 2)  # fading as it hungers
        self.assertAlmostEqual(Simulation._gluttony_unease(agent, simulation_module.GLUTTONY_HUNGER), 0.0)  # hungry enough
        agent.mind["appetite"], agent.mind["kinship"] = 3.5, 3.5
        self.assertAlmostEqual(Simulation._gluttony_unease(agent, 0.0), 0.5 * simulation_module.GLUTTONY_UNEASE)

    def test_crafting_takes_from_piles_work_and_friends_and_a_bow_or_wagon_is_worked_on_in_parts(self):
        simulation = Simulation(30, 30, 0, seed=1)

        def knows(agent, craft):
            agent.crafts |= 1 << craft
            agent.craft_tries[craft] = simulation_module.CRAFT_TRIES
        archer = simulation._add_agent(encode_dna("predator", size=1), 5, 5)  # from a pile beside it
        archer.weapon, archer.hide = 3, 1  # a stone axe, a grazer's hide
        knows(archer, 5)
        simulation._add_to_pile(simulation.wood_piles, (6, 5), simulation_module.BOW_WOOD)
        self.assertTrue(simulation._can_finish(archer, "make_bow"))
        simulation._make_gear(archer, "make_bow")
        self.assertEqual(archer.bow_uses, simulation_module.BOW_USES)
        self.assertNotIn((6, 5), simulation.wood_piles)
        first = simulation._add_agent(encode_dna("predator", size=1), 10, 10)  # worked on in parts
        second = simulation._add_agent(encode_dna("predator", size=1), 10, 10)
        finisher = simulation._add_agent(encode_dna("predator", size=3), 10, 10)
        for one in (first, second, finisher):
            knows(one, 5)
        first.carried_wood, second.carried_wood = 1, 3
        second.spare_hides.append([1, 0.1])
        finisher.weapon = 3
        self.assertFalse(simulation._can_finish(first, "make_bow"))
        self.assertTrue(simulation._can_add(first, 5))
        simulation._make_gear(first, "make_bow")
        self.assertEqual((first.carried_wood, first.last_action), (0, "worked on a craft"))
        simulation._make_gear(second, "make_bow")
        self.assertEqual(second.carried_wood, 2)  # only what the work lacked
        self.assertEqual(simulation.works[(10, 10)][:5], [5, 0, 0, simulation_module.BOW_WOOD, 1])
        self.assertFalse(simulation._can_add(second, 5))
        second.carried_wood = 0
        self.assertTrue(simulation._can_finish(finisher, "make_bow"))
        simulation._make_gear(finisher, "make_bow")
        self.assertEqual(finisher.bow_uses, simulation_module.BOW_USES)
        self.assertNotIn((10, 10), simulation.works)  # finished
        wright = simulation._add_agent(encode_dna("omnivore", size=3), 15, 15)  # from a friend's pack
        friend = simulation._add_agent(encode_dna("omnivore", size=3), 16, 15)
        wright.weapon = 1
        knows(wright, 6)
        friend.crafts = 1 << 6
        friend.carried_stone, friend.carried_wood = simulation_module.WAGON_STONE, simulation_module.WAGON_WOOD
        simulation._index_cells()
        self.assertFalse(simulation._can_finish(wright, "make_wagon"))  # a stranger's pack is not at hand
        wright.known.append(simulation_module.Acquaintance(friend.identifier, simulation_module.REGARD_STRONG, 0))
        self.assertTrue(simulation._can_finish(wright, "make_wagon"))
        simulation._make_gear(wright, "make_wagon")
        self.assertEqual(len(simulation.wagons), 1)
        self.assertEqual(friend.carried_stone + friend.carried_wood, 0)
        self.assertEqual(friend.craft_tries[6], 1)  # a hand in it
        self.assertAlmostEqual(friend.reward, simulation_module.SHARE_JOY * Simulation._generosity(friend))
        idler = simulation._add_agent(encode_dna("omnivore", size=3), 20, 20)  # left untouched, it falls apart
        knows(idler, 6)
        idler.carried_stone = 1
        simulation._make_gear(idler, "make_wagon")
        self.assertEqual(simulation.works[(20, 20)][1], 1)
        with patch("tools.Simulation.SITE_TURNS", 0):
            simulation._rot_works()
        self.assertNotIn((20, 20), simulation.works)
        self.assertEqual(simulation.stone_piles[(20, 20)], 1)

    def test_tools_and_hides_are_carried_beside_those_in_hand_and_worn(self):
        simulation = Simulation(30, 30, 0, seed=1)
        agent = Bitzkey(1, encode_dna("predator", size=3), 5, 5)
        agent.weapon, agent.hide = 1, 3  # a bone axe, a predator's hide
        agent.spare_tools.append([3, 0])  # a stone axe
        agent.spare_hides.append([1, 0.1])  # a grazer's hide
        simulation._arrange(agent)
        self.assertEqual(agent.weapon, 3)  # the better to hand
        self.assertEqual(agent.spare_tools, [[1, 0]])
        self.assertEqual(agent.hide, 3)  # the finer worn
        self.assertEqual(agent.load, 2)
        agent.armour_worn, agent.weapon, agent.spare_tools = 1, 0, [[1, 0]]
        simulation._arrange(agent)
        self.assertEqual(agent.weapon, 0)  # no bone axe in hand with armour on, but carried
        self.assertTrue(agent.has_tool(1))
        agent.armour_worn, agent.spare_tools, agent.weapon = 0, [[3, 0]], 2
        agent.carried_wood = simulation_module.BOW_WOOD
        agent.crafts = 1 << 5
        agent.craft_tries[5] = 10
        simulation._arrange(agent)
        simulation._make_gear(agent, "make_bow")  # the stone axe carried serves, and the poorer hide is spent
        self.assertEqual(agent.bow_uses, simulation_module.BOW_USES)
        self.assertEqual(agent.spare_hides, [])
        self.assertEqual(agent.hide, 3)
        agent.spare_hides.extend([[1, 0.1] for _ in range(20)])
        simulation._arrange(agent)
        self.assertLessEqual(agent.load, agent.capacity)  # what it cannot carry falls

    def test_holding_all_a_known_thing_needs_is_a_joy_by_its_parts(self):
        crafter = Bitzkey(1, encode_dna("predator", size=3), 5, 5)
        crafter.carried_wood = crafter.carried_stone = 2
        crafter.hide, crafter.weapon = 1, 3
        self.assertEqual(Simulation._ready_sets(crafter), 0)  # it knows nothing to make of them
        crafter.crafts = 1 << 2 | 1 << 5  # the club and the bow
        self.assertEqual(Simulation._ready_sets(crafter), 1 << 2 | 1 << 5)
        club = Simulation._ready_worth(crafter, 1 << 2)
        self.assertGreater(club, 0)
        self.assertAlmostEqual(Simulation._ready_worth(crafter, 1 << 5), 4 * club)  # a bow, four parts
        crafter.road_known = 0.5
        self.assertEqual(Simulation._ready_sets(crafter) >> (len(simulation_module.CRAFTS) + 1) & 1, 1)  # a road section's stones, with a stone axe
        self.assertEqual(Simulation._ready_sets(crafter) >> len(simulation_module.CRAFTS) & 1, 0)  # not a shelter's worth, nor known

    def test_a_call_answered_by_a_deed_good_for_both_is_a_joy_to_each(self):
        caller = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        listener = Bitzkey(2, encode_dna("grazer", size=3), 6, 5)
        listener.answer_to = caller.identifier
        Simulation._answered(listener, caller, 1.0, 0.0)
        self.assertEqual((listener.answer_to, listener.reward), (caller.identifier, 0.0))  # the caller untouched: still to answer
        Simulation._answered(listener, caller, 1.0, 2.0)
        self.assertAlmostEqual(listener.reward, COMMUNICATION_JOY * 1.0)
        self.assertAlmostEqual(caller.reward, COMMUNICATION_JOY * 2.0)
        self.assertEqual(listener.answer_to, -1)  # answered
        listener.answer_to, caller.reward, listener.reward = caller.identifier, 0.0, 0.0
        Simulation._answered(listener, caller, 1.0, -2.0)
        self.assertEqual((listener.reward, caller.reward, listener.answer_to), (0.0, 0.0, -1))  # ill for the caller
        listener.answer_to = caller.identifier
        Simulation._answered(listener, caller, -1.0, 2.0)
        self.assertEqual(caller.reward, 0.0)  # ill for the listener

    def test_seeing_gear_pay_off_stirs_a_desire_for_it_and_desire_weighs_in_envy(self):
        simulation = Simulation(30, 30, 0, seed=1)
        striker = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        struck = Bitzkey(2, encode_dna("grazer", size=3), 5, 6)
        watcher = Bitzkey(3, encode_dna("predator", size=3), 6, 5)
        simulation.agents.extend([striker, struck, watcher])
        simulation._index_cells()
        striker.weapon, struck.armour_worn = 3, 1
        simulation._gear_witnessed(striker, struck)
        self.assertAlmostEqual(watcher.desire[0], GEAR_DESIRE)
        self.assertAlmostEqual(watcher.desire[1], GEAR_DESIRE)
        self.assertEqual(watcher.desire[2], 0.0)
        self.assertEqual(striker.desire[0], 0.0)  # not stirred by its own blow
        self.assertAlmostEqual(Simulation._possessions_as(striker, watcher), Simulation._possessions(striker) + GEAR_DESIRE)
        for _ in range(100):
            simulation._gear_witnessed(striker, struck)
        self.assertAlmostEqual(watcher.desire[0], 1.0)  # up to 1

    def test_the_tenth_try_at_a_craft_is_sure(self):
        simulation = Simulation(30, 30, 0, seed=1)
        crafter = Bitzkey(1, encode_dna("omnivore", size=3), 5, 5)
        crafter.carried_wood = 2
        crafter.craft_tries[2] = 9
        simulation._make_gear(crafter, "make_club")
        self.assertEqual((crafter.weapon, crafter.carried_wood), (2, 1))


class LandTests(unittest.TestCase):
    def setUp(self):
        sm = simulation_module
        self.saved = (sm.LAND_SIZE, sm.LAND_HOLD, sm.LAND_PATCH, sm.WAR_KILLS, sm.WAR_FADE)
        sm.LAND_SIZE, sm.LAND_HOLD, sm.LAND_PATCH, sm.WAR_KILLS = 3, 2, 8, 2

    def tearDown(self):
        sm = simulation_module
        sm.LAND_SIZE, sm.LAND_HOLD, sm.LAND_PATCH, sm.WAR_KILLS, sm.WAR_FADE = self.saved

    def test_a_defeat_earns_a_mark_of_the_victor_kept_for_life_esteemed_and_dreaded_by_foes(self):
        sm = simulation_module
        simulation = Simulation(12, 12, 0, seed=3)
        victor = simulation._add_agent(encode_dna("predator", size=3), 5, 5)
        omnivore = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        predator = simulation._add_agent(encode_dna("predator", size=3), 7, 5)
        grazer = simulation._add_agent(encode_dna("grazer", size=3), 5, 7)
        friend = simulation._add_agent(encode_dna("grazer", size=3), 4, 5)
        foe = simulation._add_agent(encode_dna("grazer", size=3), 5, 4)
        simulation._index_cells()
        self.assertEqual(victor.mark, sm.NO_MARK)
        omnivore.health = 0
        simulation._die(omnivore, "killed", victor)
        self.assertEqual(victor.mark, sm.WARRIOR_MARK_KIND)  # the warrior's, for an omnivore
        predator.health = 0
        simulation._die(predator, "killed", victor)
        self.assertEqual(victor.mark, sm.PRESTIGE_MARK_KIND)  # prestige, for a predator
        grazer.health = 0
        simulation._die(grazer, "killed", victor)
        self.assertEqual(victor.mark, sm.PRESTIGE_MARK_KIND)  # kept: a lesser defeat takes nothing away
        foe.known.append(sm.Acquaintance(victor.identifier, -0.9, 0))
        self.assertTrue(simulation._is_foe(foe, victor))
        reward = foe.reward
        simulation._deed_seen(victor, simulation._mark_worth(victor.mark), None, "mark")
        self.assertGreater(simulation._regard_for(friend, victor), 0.0)  # esteemed
        held = next(one for one in foe.known if one.identifier == victor.identifier)
        self.assertAlmostEqual(held.regard, -0.9)  # a foe esteems it no more
        self.assertGreater(held.danger, 0.0)  # but holds it the more dangerous
        self.assertLess(foe.reward, reward)  # and dreads it
        simulation._deed_seen(victor, 0.0, None, "coward")
        self.assertEqual(victor.mark, sm.PRESTIGE_MARK_KIND)  # never lost

    def test_a_colour_group_claims_its_land_defends_it_and_goes_to_war_over_contested_land(self):
        sm = simulation_module
        simulation = Simulation(24, 24, 0, seed=3)
        red = encode_dna("omnivore", size=3)
        blue = red ^ (0xFFFF0000 << 32)
        reds = [simulation._add_agent(red, x, y) for x, y in ((2, 2), (3, 2), (2, 3))]
        outsider = simulation._add_agent(blue, 3, 3)
        simulation._index_cells()
        simulation._count_lands()
        realm = reds[0].realm
        self.assertGreaterEqual(realm, 0)
        self.assertEqual(reds[1].realm, realm)
        self.assertNotEqual(outsider.realm, realm)  # another colour, another group
        self.assertTrue(simulation._claims(simulation._claims_at(7, 7), realm))  # the whole square, to its edge
        self.assertFalse(simulation._claims(simulation._claims_at(8, 8), realm))
        self.assertTrue(simulation._in_own_land(reds[0]))
        self.assertTrue(simulation._trespassing(outsider))
        self.assertAlmostEqual(simulation._land_guard(reds[0], outsider), 1 - sm.LAND_DEFENCE)
        self.assertEqual(simulation._land_guard(reds[0], reds[1]), 1.0)
        self.assertAlmostEqual(simulation._nerve(reds[0], outsider), 1 - sm.LAND_RALLY)
        self.assertAlmostEqual(simulation._land_herd(reds[0]), 1 + sm.LAND_HERD)
        senses, _, situation = simulation._sense(reds[0])
        self.assertEqual(senses[SENSES.index("own_land")], 1.0)
        self.assertGreater(senses[SENSES.index("trespasser")], 0.0)
        self.assertEqual(situation["land"], 1.0)
        self.assertEqual(simulation._sense(outsider)[0][SENSES.index("foreign_land")], 1.0)

        simulation._trespass(outsider)  # thought the worse of each turn it stays, the more each turn
        first = simulation._regard_for(reds[0], outsider)
        self.assertLess(first, 0.0)
        for _ in range(20):
            simulation._trespass(outsider)
        self.assertLess(simulation._regard_for(reds[0], outsider), first)
        self.assertTrue(simulation._is_foe(reds[0], outsider))  # until it is a foe
        self.assertTrue(simulation._drives_out(reds[0], outsider))  # to be struck down in the land
        self.assertFalse(simulation._drives_out(reds[0], reds[1]))

        blues = [simulation._add_agent(blue, x, y) for x, y in ((4, 3), (3, 4))]  # a second group, in strength: war
        simulation._index_cells()
        simulation._count_lands()
        enemy = outsider.realm
        self.assertEqual(simulation.realms[enemy].members, 3)
        self.assertTrue(simulation._claims(simulation._claims_at(2, 2), enemy))
        self.assertEqual(len(simulation.wars), 1)
        self.assertEqual(simulation._war_standing(realm), 0)  # too few deaths yet to tell
        for blue_one, red_one in zip(blues, reds):
            blue_one.health = 0
            simulation._die(blue_one, "killed", red_one)
        self.assertEqual(simulation._war_standing(realm), 1)  # clearly winning
        self.assertEqual(simulation._war_standing(enemy), -1)  # clearly losing
        self.assertGreater(simulation._nerve(outsider, outsider), 1.0)  # and shaken by it, where it can't rally
        for _ in range(sm.LAND_MEMORY):
            simulation._count_lands()
        self.assertFalse(simulation._claims(simulation._claims_at(2, 2), enemy))  # the loser gives it up
        self.assertEqual(simulation.wars, [])  # and the war is over
        self.assertTrue(simulation._claims(simulation._claims_at(2, 2), realm))

    def test_a_beaten_group_may_not_take_back_the_winners_land_until_the_wars_kills_have_faded(self):
        sm = simulation_module
        sm.WAR_FADE = 0.0
        simulation = Simulation(24, 24, 0, seed=3)
        red = encode_dna("omnivore", size=3)
        blue = red ^ (0xFFFF0000 << 32)
        reds = [simulation._add_agent(red, x, y) for x, y in ((2, 2), (3, 2), (2, 3))]
        blues = [simulation._add_agent(blue, x, y) for x, y in ((4, 3), (3, 4), (4, 4), (5, 4), (4, 5))]
        simulation._index_cells()
        simulation._count_lands()
        simulation._count_lands()  # the one claims, then the other contests it
        realm, enemy = reds[0].realm, blues[0].realm
        self.assertEqual(len(simulation.wars), 1)
        for fallen in blues[:2]:
            fallen.health = 0
            simulation._die(fallen, "killed", reds[0])
        self.assertEqual(simulation._war_standing(enemy), -1)
        for _ in range(2 * sm.LAND_MEMORY):
            simulation._count_lands()
        self.assertTrue(simulation._claims(simulation._claims_at(2, 2), realm))
        self.assertFalse(simulation._claims(simulation._claims_at(2, 2), enemy))  # still there in strength, but beaten
        self.assertEqual(len(simulation.wars), 1)  # and the war remembered
        sm.WAR_FADE = 1.0
        simulation._count_lands()
        self.assertEqual(simulation.wars, [])  # its kills forgotten, the war is over
        simulation._count_lands()
        self.assertTrue(simulation._claims(simulation._claims_at(2, 2), enemy))  # and the land may be fought for again

    def test_a_grazer_may_attack_a_foe_within_reach_at_half_the_base_force_and_makes_no_meal_of_it(self):
        import copy
        sm = simulation_module
        simulation = Simulation(12, 12, 0, seed=3)
        grazer = simulation._add_agent(encode_dna("grazer", size=3), 5, 5)
        foe = simulation._add_agent(encode_dna("grazer", size=3), 6, 5)
        stranger = simulation._add_agent(encode_dna("grazer", size=3), 5, 6)
        hunter = simulation._add_agent(encode_dna("predator", size=3), 4, 5)
        simulation._index_cells()
        self.assertFalse(simulation._preys_on(grazer, foe))
        grazer.known.append(sm.Acquaintance(foe.identifier, -0.9, 0))
        self.assertTrue(simulation._is_foe(grazer, foe))
        self.assertTrue(simulation._preys_on(grazer, foe))  # a foe, it may strike
        self.assertFalse(simulation._preys_on(grazer, stranger))  # not one it holds nothing against
        self.assertIs(simulation._sense(grazer)[2]["prey"], foe)
        twin = copy.copy(grazer)
        twin.species = "omnivore"
        weapons, alike = 1 + 0.75 * Simulation._armed(grazer), 1 + 0.75 * Simulation._armed(twin)
        self.assertAlmostEqual(Simulation._damage(grazer, foe) / weapons, sm.GRAZER_FORCE * Simulation._damage(twin, foe) / alike)
        self.assertGreater(Simulation._damage(grazer, hunter, True), Simulation._damage(grazer, hunter))  # but not in defence
        hunger, health = grazer.hunger, foe.health
        simulation._attack(grazer, foe)
        self.assertLess(foe.health, health)
        self.assertGreaterEqual(grazer.hunger, hunger)  # no meal of it

    def test_lands_and_marks_are_saved_and_loaded_back(self):
        from tools import WorldFile
        simulation = Simulation(24, 24, 0, seed=3)
        for x, y in ((2, 2), (3, 2), (2, 3)):
            simulation._add_agent(encode_dna("omnivore", size=3), x, y)
        simulation._index_cells()
        simulation._count_lands()
        simulation.living[0].mark = simulation_module.PRESTIGE_MARK_KIND
        loaded = WorldFile.world_from_bytes(WorldFile.world_bytes(simulation))
        self.assertEqual(sorted(loaded.realms), sorted(simulation.realms))
        self.assertEqual(loaded.lands, simulation.lands)
        self.assertEqual(next(iter(loaded.realms.values())).patches, next(iter(simulation.realms.values())).patches)
        self.assertEqual(max(agent.mark for agent in loaded.living), simulation_module.PRESTIGE_MARK_KIND)

    def test_an_animal_senses_its_standout_is_at_ease_near_it_and_glad_to_be_held_a_friend(self):
        sm = simulation_module
        simulation = Simulation(12, 12, 0, seed=3)
        follower = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        esteemed = simulation._add_agent(encode_dna("omnivore", size=3), 6, 6)
        stranger = simulation._add_agent(encode_dna("omnivore", size=3), 4, 5)
        simulation._index_cells()
        senses, _, alone = simulation._sense(follower)
        self.assertEqual(senses[SENSES.index("standout_esteem")], 0.0)  # none esteemed above none
        follower.known += [sm.Acquaintance(esteemed.identifier, 0.8, 0), sm.Acquaintance(stranger.identifier, 0.2, 0)]
        esteemed.known.append(sm.Acquaintance(follower.identifier, 0.9, 0))
        senses, _, situation = simulation._sense(follower)
        self.assertAlmostEqual(senses[SENSES.index("standout_esteem")], 0.8)  # the one it esteems most
        self.assertGreater(senses[SENSES.index("standout_closeness")], 0.0)
        self.assertGreater(senses[SENSES.index("standout_east")], 0.0)
        self.assertAlmostEqual(situation["admired"], 1 / 3)  # one about it holds it a friend
        self.assertGreater(Simulation._comfort(follower, situation), Simulation._comfort(follower, alone))

    def test_hawking_a_deal_with_one_that_heard_the_owner_from_afar_and_came_is_hawked_and_taught_once(self):
        import numpy as np
        sm = simulation_module
        for came in (True, False):
            simulation = Simulation(30, 30, 0, seed=1)
            trader = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
            owner = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
            simulation._index_cells()
            for one in (trader, owner):
                for trait in ("aggression", "dominance", "empathy"):
                    one.mind[trait] = 0.0
                one.mind["intellect"] = 7.0
                one.mind["sociability"] = one.mind["curiosity"] = sm.TRAIT_MAX
            trader.weapon = sm.STONE_AXE
            owner.armour_worn = sm.WOOD_ARMOUR
            owner.mind["aggression"] = 7.0
            now = simulation.turn
            owner.hawk_call_turn = owner.voiced_turn = now
            owner.habits.append((np.zeros(len(owner.last_senses) if owner.last_senses is not None else 1, dtype=np.int8), [2, 1, -1]))
            if came:
                trader.hawk_to, trader.hawk_deed, trader.hawk_move_turn, trader.hawk_far = owner.identifier, ACTIONS.index("go_east"), now, 4
            simulation._offer(trader, owner, sm.ARMOUR_POSSESSION, sm.WEAPON_POSSESSION)
            self.assertEqual(trader.last_action, "traded")
            self.assertEqual(owner.hawked_sales, 1 if came else 0)
            self.assertEqual(trader.hawked_buys, 1 if came else 0)
            if came:
                self.assertIsNotNone(owner.sold_call)
                self.assertGreater(owner.sold_gain, 0.0)
                self.assertEqual(simulation._hawk_lessons(trader) == [], trader.hawk_senses is None)
                self.assertEqual(trader.bought_taught_turn, now)
                self.assertEqual(owner.sold_taught_turn, -1)
                self.assertTrue(simulation._hawk_lessons(owner))
                self.assertEqual(owner.sold_taught_turn, now)
                self.assertEqual(simulation._hawk_lessons(owner), [])  # taught once

    def test_wooing_a_mating_with_one_that_heard_the_caller_from_afar_and_came_is_wooed_and_taught_once(self):
        import numpy as np
        for came in (True, False):
            simulation = Simulation(30, 30, 0, seed=1)
            caller = simulation._add_agent(encode_dna("grazer", size=3), 5, 5)
            comer = simulation._add_agent(encode_dna("grazer", size=3), 5, 6)
            simulation._index_cells()
            now = simulation.turn
            caller.woo_call_turn = caller.voiced_turn = now  # it called, ready to breed
            caller.habits.append((np.zeros(len(caller.last_senses) if caller.last_senses is not None else 1, dtype=np.int8), [3, 0, -1]))
            if came:  # the other heard it from five away and moved
                comer.woo_to, comer.woo_deed, comer.woo_move_turn, comer.woo_far = caller.identifier, ACTIONS.index("go_north"), now, 5
                comer.woo_senses = [0.0] * 4
            simulation._breed(comer, caller)
            self.assertEqual((caller.matings, comer.matings), (1, 1))
            self.assertEqual(caller.wooed_count, 1 if came else 0)
            self.assertEqual(comer.came_count, 1 if came else 0)
            self.assertEqual(comer.wooed_count, 0)  # the comer did not call
            if came:
                self.assertIsNotNone(caller.wooed_call)
                self.assertEqual(caller.woo_calls[3], 1)
                self.assertEqual(caller.wooed_far_total, 5)
                self.assertEqual(comer.woo_to, -1)
                simulation._woo_lessons(comer)
                self.assertEqual(comer.came_taught_turn, now)
                simulation._woo_lessons(caller)
                self.assertEqual(caller.wooed_taught_turn, now)
                self.assertEqual(simulation._woo_lessons(caller), [])  # taught once

    def test_concept_words_coined_kept_taken_once_held_by_intellect_and_the_idea_on_its_mind(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        one = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        other = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        simulation._index_cells()
        for each in (one, other):
            each.mind["intellect"] = 7.0
            each.mind["sociability"] = sm.TRAIT_MAX
        one.call, one.sounds, one.call_turn = sm.FIRST_CALL + 2, [1, -1], simulation.turn
        word = simulation.concept_word(one, 2)
        self.assertIsNotNone(word)
        self.assertEqual(word[3], 2)
        self.assertEqual(len(one.concepts), 1)
        one.call = sm.SILENT
        self.assertEqual(simulation.concept_word(one, 2)[0], sm.FIRST_CALL + 2)  # held now, said again though silent
        self.assertIsNone(simulation.concept_word(one, 1))  # silent and holding none
        self.assertTrue(Simulation.take_concept(other, word, 0.5))
        self.assertFalse(Simulation.take_concept(other, word, 0.5))  # held already
        self.assertEqual(Simulation.concepts_capacity(other), int(math.floor(sm.CONCEPTS_SIZE * 8.0 + 0.5)))
        one.project_aim = 2
        self.assertEqual(Simulation.concept_on_mind(one), 2)
        one.project_aim = -1
        one.values[sm.GLORY_VALUE] = 2.0
        self.assertEqual(Simulation.concept_on_mind(one), sm.PROJECT_AIMS + sm.GLORY_VALUE)

    def test_terrain_hides_what_lies_behind_and_a_told_place_is_remembered(self):
        simulation = Simulation(30, 30, 0, seed=1)
        seer = simulation._add_agent(encode_dna("omnivore", size=3), 2, 5)
        simulation._index_cells()
        self.assertTrue(simulation.in_view(seer, 8, 5))
        simulation.set_relief(5, 5, 2)
        self.assertFalse(simulation.in_view(seer, 8, 5))
        self.assertTrue(simulation.in_view(seer, 5, 5))
        self.assertTrue(simulation.in_view(seer, 3, 5))
        simulation.set_relief(2, 5, 1)  # on a ridge it sees over all
        self.assertTrue(simulation.in_view(seer, 8, 5))
        simulation.set_relief(2, 5, 0)
        simulation.fruit_piles[(8, 5)] = 5
        self.assertIsNone(simulation._nearest_pile(seer, seer.sight, simulation.fruit_piles))
        seer.told_place = ("fruit", 8, 5, simulation.turn + 3)
        self.assertEqual(simulation._told_pile(seer, "fruit"), (8, 5))
        self.assertIsNone(simulation._told_pile(seer, "meat"))
        seer.told_place = ("fruit", 8, 5, simulation.turn - 1)
        self.assertIsNone(simulation._told_pile(seer, "fruit"))

    def test_windfalls_fall_only_deep_in_a_thicket_and_none_with_no_thicket(self):
        sm = simulation_module
        simulation = Simulation(12, 12, 0, seed=3)
        days = sm.WINDFALL_DAYS
        sm.WINDFALL_DAYS = 0.001
        try:
            simulation._take_turn()
            self.assertEqual(len(simulation.windfalls), 0)
            for y in range(4, 7):
                for x in range(4, 7):
                    simulation.set_relief(x, y, 2)
            simulation.set_relief(9, 9, 2)
            simulation._take_turn()
            self.assertEqual(len(simulation.windfalls), 1)
            self.assertGreater(simulation.fruit_piles.get((5, 5), 0) + simulation.meat_piles.get((5, 5), 0), 0)
            self.assertEqual(simulation.fruit_piles.get((9, 9), 0) + simulation.meat_piles.get((9, 9), 0), 0)
        finally:
            sm.WINDFALL_DAYS = days

    def test_following_a_told_place_is_tallied_by_how_it_ended(self):
        simulation = Simulation(12, 12, 0, seed=3)
        comer = simulation._add_agent(encode_dna("omnivore", size=3), 2, 5)
        loser = simulation._add_agent(encode_dna("omnivore", size=3), 2, 8)
        forgetter = simulation._add_agent(encode_dna("omnivore", size=3), 2, 10)
        simulation._index_cells()
        simulation.fruit_piles[(8, 5)] = 5
        simulation.fruit_piles[(9, 10)] = 5
        comer.told_place = ("fruit", 8, 5, simulation.turn + 3)
        loser.told_place = ("fruit", 8, 8, simulation.turn + 3)
        forgetter.told_place = ("fruit", 9, 10, simulation.turn - 1)
        for hearer in (comer, loser, forgetter):
            hearer.told_follow = (6, 6, False)
        comer.x = 7
        simulation._settle_told()
        tally = simulation.follow_tally
        self.assertEqual((tally["ended"], tally["arrived"], tally["gone_first"], tally["lapsed"]), (3, 1, 1, 1))
        self.assertEqual((tally["came_nearer"], tally["from_steps"], tally["closest_steps"]), (1, 18, 13))
        self.assertEqual(comer.told_follow[0], -1)
        simulation._settle_told()
        self.assertEqual(tally["ended"], 3)

    def test_order_agreement_credited_to_the_caller_it_heard_felt_either_way(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        caller = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        hearer = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        simulation._index_cells()
        caller.mind["sociability"] = sm.TRAIT_MAX
        now = simulation.turn
        hearer.call_heeded = caller.identifier
        hearer.chosen_turn = hearer.order_turn = now - 1
        hearer.order_from = caller.identifier
        hearer.order_agreed = -0.5  # said against the way it is used to hearing
        caller.reward = 0.0
        plans = [(caller, None, [], {}), (hearer, None, [], {})]
        simulation._credit_callers(plans, {1: (0.0,)})
        self.assertEqual(caller.order_hearers, 1)
        self.assertAlmostEqual(caller.order_credit, -0.5)
        self.assertAlmostEqual(caller.reward, sm.ORDER_JOY * -0.5 * sm.SOCIAL_SCALE * sm.Simulation._social_intel_scale(hearer, caller) * caller.value(sm.TALK_VALUE))
        hearer.order_from = caller.identifier + 1  # heard from another: nothing to this one
        simulation._credit_callers(plans, {1: (0.0,)})
        self.assertEqual(caller.order_credit, 0.0)

    def test_influence_deafened_senses_and_a_call_that_moved_a_hearer_credited_to_its_caller(self):
        import numpy as np
        from tools.Brain import SENSES
        sm = simulation_module
        deaf = sm.deafened(np.full(len(SENSES), 0.5))
        for name in ("heard_call_1", "heard_first_1", "meant", "named", "meant_eat", "heard_fourth_1", "voice_pitch"):
            self.assertEqual(deaf[SENSES.index(name)], 0.0, name)
        self.assertEqual(deaf[SENSES.index("meant_closeness")], 0.0)
        self.assertEqual(deaf[SENSES.index("goal")], 0.5)  # all else kept
        simulation = Simulation(30, 30, 0, seed=1)
        caller = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        hearer = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        simulation._index_cells()
        caller.mind["sociability"] = sm.TRAIT_MAX
        now = simulation.turn
        hearer.call_heeded = caller.identifier
        hearer.chosen_turn = hearer.influence_turn = now - 1
        hearer.influence_given = 0.4
        caller.reward = 0.0
        plans = [(caller, None, [], {}), (hearer, None, [], {})]
        simulation._credit_callers(plans, {1: (0.0,)})
        self.assertEqual(caller.influence_hearers, 1)
        self.assertAlmostEqual(caller.influence_credit, 0.4)
        self.assertAlmostEqual(caller.reward, sm.INFLUENCE_JOY * 0.4 * sm.SOCIAL_SCALE * sm.Simulation._social_intel_scale(hearer, caller) * caller.value(sm.TALK_VALUE))
        hearer.influence_turn = now - 5  # a choice made before: nothing
        simulation._credit_callers(plans, {1: (0.0,)})
        self.assertEqual(caller.influence_credit, 0.0)

    def test_messages_units_said_so_far_scrambled_keeps_length_and_drops_words_reversed_turns_them(self):
        import numpy as np
        from tools.Brain import SENSES, said_sense, heard_unit_sense, utterance_sense, UNIT_SOUND, UNIT_THING
        sm = simulation_module
        units = sm._empty_units()
        units[0] = [UNIT_SOUND + 2, sm.FIRST_CALL + 2, -1, -1]
        units[1] = [UNIT_THING, sm.FIRST_CALL + 1, 3, -1]
        said = sm.with_said(np.zeros(len(SENSES)), units, 2)
        self.assertEqual(said[said_sense(0, UNIT_SOUND + 2 - 1)], 1.0)
        self.assertEqual(said[said_sense(1, UNIT_THING - 1)], 1.0)
        heard = np.zeros(len(SENSES))
        heard[heard_unit_sense(0, 2)] = heard[heard_unit_sense(1, 1)] = heard[heard_unit_sense(1, UNIT_THING - 1)] = 1.0
        turned = sm.reversed_units(heard, 2)
        self.assertEqual(turned[heard_unit_sense(0, UNIT_THING - 1)], 1.0)
        heard[SENSES.index("meant")] = heard[utterance_sense(0, 1)] = 1.0
        mixed = sm.scrambled(heard, 12345)
        self.assertEqual(mixed[SENSES.index("meant")], 0.0)
        self.assertEqual(sum(mixed[utterance_sense(0, s)] != 0 for s in range(5)), 1)
        self.assertEqual(sum(any(mixed[heard_unit_sense(p, k)] != 0 for k in range(9)) for p in range(4)), 2)

    def test_values_inherited_mutated_taught_and_scaling_the_joys_they_name(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        mother = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        father = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        child = simulation._add_agent(encode_dna("omnivore", size=3), 7, 5)
        simulation._index_cells()
        self.assertEqual(child.value(sm.TRADE_VALUE), 1.0)
        mother.values, father.values, mother.taught = [2.0] * 8, [0.0] * 8, [0.4] * 8
        simulation.inherit_values(child, mother, father)
        for kind in range(8):
            self.assertLessEqual(abs(child.values[kind] - 1.0), sm.VALUE_MUTATION + 1e-9)
            self.assertAlmostEqual(child.taught[kind], sm.VALUE_INHERIT * 0.4)
        child.values, child.taught = [1.0] * 8, [0.0] * 8
        Simulation.teach_values(child, [2.0] * 8, 1.0)
        self.assertAlmostEqual(child.taught[sm.GLORY_VALUE], sm.VALUE_TEACH)
        self.assertAlmostEqual(child.value(sm.GLORY_VALUE), 1.0 + sm.VALUE_TEACH)
        Simulation.teach_values(child, [2.0] * 8, 0.0)
        self.assertEqual(child.value_lessons, 1)
        trader, owner = mother, father
        for one in (trader, owner):
            for trait in ("aggression", "dominance", "empathy", "sociability"):
                one.mind[trait] = 0.0
            one.mind["intellect"] = 7.0
            one.values, one.taught, one.reward = [1.0] * 8, [0.0] * 8, 0.0
        owner.values[sm.TRADE_VALUE] = 2.0
        trader.weapon = sm.STONE_AXE
        owner.armour_worn = sm.WOOD_ARMOUR
        owner.mind["aggression"] = 7.0
        simulation._offer(trader, owner, sm.ARMOUR_POSSESSION, sm.WEAPON_POSSESSION)
        self.assertEqual(trader.last_action, "traded")
        self.assertAlmostEqual(owner.reward - trader.reward, sm.TRADE_JOY)  # its trade joy twice over

    def test_an_offer_is_weighed_by_both_a_deal_that_seems_a_gain_to_each_is_made_one_that_doesnt_refused(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        trader = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        owner = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        simulation._index_cells()
        for one in (trader, owner):
            for trait in ("aggression", "dominance", "empathy", "sociability"):
                one.mind[trait] = 0.0
            one.mind["intellect"] = 7.0  # the sharpest misjudge nothing
        trader.weapon = sm.STONE_AXE  # worth 0.5 to the meek trader
        owner.armour_worn = sm.WOOD_ARMOUR  # worth 1 to either
        owner.mind["aggression"] = 7.0  # the axe worth 1.5 to the fierce owner
        simulation._offer(trader, owner, sm.ARMOUR_POSSESSION, sm.WEAPON_POSSESSION)
        self.assertEqual(trader.last_action, "traded")
        self.assertEqual((trader.armour_worn, trader.weapon), (sm.WOOD_ARMOUR, sm.NO_WEAPON))
        self.assertEqual((owner.weapon, owner.armour_worn), (sm.STONE_AXE, sm.NO_ARMOUR))
        self.assertGreater(simulation._regard_for(owner, trader), 0.0)  # a kindness both ways
        self.assertGreater(simulation._regard_for(trader, owner), 0.0)
        self.assertGreaterEqual(min(trader.reward, owner.reward), sm.TRADE_JOY)  # trade joy, to both

        owner.mind["aggression"] = 0.0  # the axe now worth 0.5 to the owner, less than the armour it would give up
        owner.armour_worn, owner.weapon = sm.WOOD_ARMOUR, sm.NO_WEAPON
        trader.weapon, trader.armour_worn = sm.STONE_AXE, sm.NO_ARMOUR
        simulation._offer(trader, owner, sm.ARMOUR_POSSESSION, sm.WEAPON_POSSESSION)
        self.assertEqual(trader.last_action, "was refused")
        self.assertEqual((trader.weapon, owner.armour_worn), (sm.STONE_AXE, sm.WOOD_ARMOUR))

        owner.hunger = 100.0  # food: a hungry owner takes a portion for its armour
        trader.carried_meat = 1
        simulation._offer(trader, owner, sm.ARMOUR_POSSESSION, sm.MEAT_GOOD)
        self.assertEqual(trader.last_action, "traded")
        self.assertEqual((owner.carried_meat, trader.carried_meat, trader.armour_worn), (1, 0, sm.WOOD_ARMOUR))

        # A dull owner may be talked into a deal that truly costs it: no joy, and it thinks the worse of the trader.
        self.assertEqual(sm.trade_bias(7, 2), sm.trade_bias(7, 2))  # its misjudgement, the same each time
        self.assertNotEqual(sm.trade_bias(7, 2), sm.trade_bias(7, 3))
        self.assertAlmostEqual(sm.trade_bias(7, 2), 0.9222179767494598, places=15)  # as the C++ version's
        owner.mind["intellect"], owner.hunger, owner.carried_meat = 0.0, 0.0, 0
        owner.armour_worn, trader.armour_worn, trader.carried_fruit = sm.WOOD_ARMOUR, sm.NO_ARMOUR, 1
        regard, joy = simulation._regard_for(owner, trader), owner.reward
        misjudge, sm.TRADE_MISJUDGE = sm.TRADE_MISJUDGE, 2.0  # badly, so it is soon talked into it
        try:
            for _ in range(200):
                simulation._offer(trader, owner, sm.ARMOUR_POSSESSION, sm.FRUIT_GOOD)
                if trader.last_action == "traded":
                    break
        finally:
            sm.TRADE_MISJUDGE = misjudge
        self.assertEqual(trader.last_action, "traded")
        self.assertEqual(owner.reward, joy)
        self.assertLess(simulation._regard_for(owner, trader), regard)

    def test_a_leader_is_recognised_by_those_who_hold_it_their_standout_and_its_followers_defer_rally_and_defend_it(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        dna = encode_dna("omnivore", size=3)
        head = simulation._add_agent(dna, 10, 10)
        band = [simulation._add_agent(dna, 11 + index % 3, 9 + index // 3) for index in range(sm.LEADER_FOLLOWERS)]
        simulation._index_cells()
        for one in band:
            one.standout = head.identifier
        simulation._recognise_leaders()
        self.assertTrue(head.leader)
        self.assertEqual(head.followers, sm.LEADER_FOLLOWERS)
        self.assertTrue(all(Simulation._follows(one, head) for one in band))
        self.assertTrue(simulation._leader_in_sight(band[0]))
        self.assertAlmostEqual(simulation._nerve(band[0], None), 1 - sm.LEADER_RALLY)

        owner = band[0]
        owner.mind["aggression"] = owner.mind["dominance"] = 7.0  # fierce, it would fight anyone else
        owner.weapon = sm.STONE_AXE
        simulation._demand(head, owner, sm.WEAPON_POSSESSION)
        self.assertEqual(head.last_action, "was yielded")
        self.assertEqual(head.weapon, sm.STONE_AXE)

        for one in band[:sm.LEADER_FOLLOWERS - 2]:
            one.standout = -1
        simulation._recognise_leaders()  # fewer than half as many: no longer
        self.assertEqual(head.followers, 2)
        self.assertFalse(head.leader)
        for one in band:
            one.standout = head.identifier
        simulation._recognise_leaders()
        self.assertTrue(head.leader)

        foe = simulation._add_agent(encode_dna("predator", size=3), 10, 9)
        simulation._index_cells()
        simulation._struck(head, foe)  # its followers close by come to its defence
        self.assertEqual(band[0].herd_assailant, foe.identifier)

    def test_a_guest_is_welcome_in_a_friends_land_and_contests_none_of_it_and_in_a_foes_land_is_drawn_to_stay(self):
        sm = simulation_module
        from tools.Brain import SENSES
        simulation = Simulation(24, 24, 0, seed=3)
        red = encode_dna("omnivore", size=3)
        blue = red ^ (0xFFFF0000 << 32)
        hosts = [simulation._add_agent(red, x, y) for x, y in ((2, 2), (3, 2), (2, 3))]
        guests = [simulation._add_agent(blue, x, y) for x, y in ((18, 18), (19, 18), (18, 19))]
        simulation._index_cells()
        simulation._count_lands()  # each group claims where it stands
        host, guest = hosts[0].realm, guests[0].realm
        self.assertTrue(host >= 0 and guest >= 0 and host != guest)
        for index, one in enumerate(guests):  # all of them into the host's land
            one.x, one.y = 4 + index, 4
        simulation._index_cells()
        self.assertTrue(simulation._trespassing(guests[0]))
        for one in hosts:  # the hosts think well of the guests' colour
            one.factions.append(sm.Faction(sm.body_word(blue), 0.9, 0))
        simulation._count_welcomes()
        self.assertTrue(simulation._welcomed(host, guest))
        self.assertFalse(simulation._trespassing(guests[0]))
        simulation._count_lands()
        land = simulation._claims_at(2, 2)
        self.assertTrue(simulation._claims(land, host))
        self.assertFalse(simulation._claims(land, guest))  # guests contest none of their host's land

        guests[0].factions.append(sm.Faction(sm.body_word(red), -0.8, 0))  # one dislikes its hosts, and uninvited it would stay
        for one in hosts:
            one.factions[-1].regard = 0.0
        simulation._count_welcomes()
        self.assertFalse(simulation._welcomed(host, guest))
        senses, _, situation = simulation._sense(guests[0])
        self.assertAlmostEqual(senses[SENSES.index("land_owner_regard")], -0.8)
        self.assertAlmostEqual(situation["ambition"], Simulation._ambition(guests[0], -0.8, False))  # by its temperament
        self.assertNotEqual(situation["ambition"], 0.0)
        simulation._count_lands()
        self.assertTrue(simulation._claims(simulation._claims_at(2, 2), guest))  # unwelcome, they contest it

    @patch("tools.Simulation.CALL_PAYOFF", 0.2)  # none by default
    @patch("tools.Simulation.HEEDED_REGARD", 0.05)
    def test_a_call_that_helps_pays_its_caller_with_joy_and_regard(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        dna = encode_dna("grazer", size=1)
        caller = simulation._add_agent(dna, 5, 5)
        listener = simulation._add_agent(dna, 6, 5)
        simulation._index_cells()
        simulation.turn = 10
        listener.heard_from, listener.heard_call, listener.heard_turn = caller.identifier, sm.FIRST_CALL + 1, 9
        listener.heard_danger, listener.struck_turn = True, -1  # a hunter in sight, and not struck since
        joy = caller.reward
        paid = {}
        simulation._pay_callers(listener, {}, paid)
        self.assertGreater(caller.reward, joy)
        self.assertGreater(simulation._regard_for(listener, caller), 0.0)
        self.assertEqual(listener.heard_from, -1)  # it heard nothing this time

        listener.heard_from, listener.heard_turn, listener.heard_danger, listener.struck_turn = caller.identifier, 9, True, 10
        before = caller.reward
        simulation._pay_callers(listener, {}, paid)  # struck after hearing: no payoff
        self.assertEqual(caller.reward, before)

    def test_the_hard_impose_on_a_foes_land_and_the_soft_are_a_friends_guests(self):
        simulation = Simulation(30, 30, 0, seed=1)
        hard = simulation._add_agent(encode_dna("grazer", aggression=7, dominance=7, fear=0, empathy=0, sociability=0, tolerance=0), 1, 1)
        soft = simulation._add_agent(encode_dna("grazer", aggression=0, dominance=0, fear=7, empathy=7, sociability=7, tolerance=7), 3, 3)
        self.assertAlmostEqual(Simulation._ambition(hard, -1.0, False), 2.0)  # a foe's land: drawn to it
        self.assertAlmostEqual(Simulation._ambition(soft, -1.0, False), -1.0)  # uneasy there
        self.assertAlmostEqual(Simulation._ambition(soft, 1.0, True), 2.0)  # at ease as a friend's guest
        self.assertAlmostEqual(Simulation._ambition(hard, 1.0, True), 0.0)
        self.assertAlmostEqual(Simulation._ambition(soft, 1.0, False), -1.0)  # uninvited, uneasy all the same

    def test_a_bow_is_made_of_two_wood_and_a_worn_hide_and_shoots_its_uses_and_hits_teach_and_are_respected(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        archer = simulation._add_agent(encode_dna("omnivore", size=3, patience=7, intellect=7, fear=0), 5, 5)
        archer.weapon, archer.carried_wood, archer.hide = sm.STONE_AXE, 3, 2
        archer.crafts = 1 << sm.CRAFTS.index("make_bow")
        archer.craft_tries[sm.CRAFTS.index("make_bow")] = sm.CRAFT_TRIES - 1
        simulation._make_gear(archer, "make_bow")
        self.assertEqual((archer.bow_uses, archer.carried_wood, archer.hide, archer.weapon), (sm.BOW_USES, 1, 0, sm.STONE_AXE))
        self.assertGreater(Simulation._hit_chance(archer, 1), Simulation._hit_chance(archer, archer.sight))
        plant = simulation._add_agent(encode_dna("plant", size=3), 7, 5)
        onlooker = simulation._add_agent(encode_dna("omnivore", size=3), 6, 6)
        simulation._index_cells()
        health, skill = plant.health, Simulation._skill_held(onlooker, archer)
        for _ in range(sm.BOW_USES):
            simulation._shoot(archer, plant, True)
        self.assertEqual(archer.bow_uses, 0)  # spent
        self.assertAlmostEqual(archer.archery, 1 - (1 - sm.ARCHERY_LEARNING) ** sm.BOW_USES)  # every shot taught
        self.assertEqual(plant.health, health)  # practice harms nothing
        self.assertGreater(Simulation._skill_held(onlooker, archer), skill)  # its hits were seen
        prey = simulation._add_agent(encode_dna("grazer", size=1), 5, 7)
        simulation._index_cells()
        archer.archery, before = 1.0, prey.health
        for _ in range(20):
            if prey.health != before:
                break
            archer.bow_uses = 1
            simulation._shoot(archer, prey, False)
        self.assertLess(prey.health, before)  # struck from two steps off

    def test_a_tutor_gives_one_of_its_kind_a_lesson_a_recipe_then_archery_then_a_try_nearer_mastery(self):
        sm = simulation_module
        simulation = Simulation(30, 30, 0, seed=1)
        tutor = simulation._add_agent(encode_dna("omnivore", size=3), 5, 5)
        pupil = simulation._add_agent(encode_dna("omnivore", size=3), 6, 5)
        simulation._index_cells()
        club = sm.CRAFTS.index("make_club")
        lesson = lambda to: Simulation._lesson_for(tutor, to, simulation.turn)  # noqa: E731
        self.assertEqual(lesson(pupil), -1)  # nothing worth teaching
        tutor.crafts, tutor.archery = 1 << club, 0.5
        self.assertEqual(lesson(pupil), len(sm.CRAFTS))  # a club it hasn't mastered isn't worth teaching; archery is
        tutor.craft_tries[club] = sm.CRAFT_TRIES  # mastered
        self.assertEqual(lesson(pupil), club)
        hunger, joy = tutor.hunger, tutor.reward
        with patch.object(sm, "TUTOR_PRACTICE", 1.0):  # a lesson as good as a try, to count
            simulation._tutor(tutor, pupil, club)
        self.assertTrue(pupil.crafts >> club & 1)  # the recipe, now known
        self.assertEqual(pupil.craft_tries[club], 1)
        self.assertAlmostEqual(tutor.hunger, hunger + sm.TUTOR_COST)
        self.assertGreater(tutor.reward, joy)
        self.assertGreater(simulation._regard_for(pupil, tutor), 0.0)
        self.assertEqual(lesson(pupil), -1)  # a lesson a day at most
        pupil.tutored_turn = simulation.turn - sm.DAY_LENGTH
        self.assertEqual(lesson(pupil), len(sm.CRAFTS))  # a day on, archery
        with patch.object(sm, "TUTOR_PRACTICE", 0.5):
            simulation._tutor(tutor, pupil, len(sm.CRAFTS))
        self.assertAlmostEqual(pupil.archery, 0.5 * sm.ARCHERY_LEARNING)  # half a shot's lesson
        pupil.archery, pupil.tutored_turn = 0.5, -1
        self.assertEqual(lesson(pupil), club)  # then a try nearer mastery, which a worthless lesson never gives
        with patch.object(sm, "TUTOR_PRACTICE", 0.0):
            simulation._tutor(tutor, pupil, club)
        self.assertEqual(pupil.craft_tries[club], 1)
        stranger = simulation._add_agent(encode_dna("grazer", size=3), 5, 6)
        self.assertEqual(lesson(stranger), -1)  # not of its kind


class ChatterTest(unittest.TestCase):
    def test_a_chatterer_costs_more_is_heard_less_annoys_and_draws_hunters(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        caller = world._add_agent(encode_dna("grazer"), 10, 10)
        hearer = world._add_agent(encode_dna("grazer"), 12, 10)
        world._index_cells()
        caller.call, caller.sounds, caller.call_turn = FIRST_CALL + 1, [-1, -1], world.turn - 1
        fresh = world._sense(hearer)[0][SENSES.index("heard_call_2")]
        self.assertGreater(fresh, 0)
        caller.chatter = 2.0
        senses, _, situation = world._sense(hearer)
        self.assertAlmostEqual(senses[SENSES.index("heard_call_2")], fresh * sm.attention(2.0))
        self.assertEqual(situation["annoyed_by"], caller.identifier)
        regard = world._regard_for(hearer, caller)
        world._act(hearer, "rest", situation)
        self.assertLess(world._regard_for(hearer, caller), regard)
        def spent(calls, chatter):  # stamina left short of the same turn kept quiet
            caller.call_turn, caller.stamina, caller.chatter = world.turn if calls else world.turn - 5, 50.0, chatter
            world._act(caller, "rest", {"alert_to": None})
            return caller.stamina
        quiet = spent(False, 0.0)
        fresh_cost = quiet - spent(True, 0.0)
        self.assertAlmostEqual(caller.chatter, 1.0)
        self.assertGreater(fresh_cost, 0)
        self.assertAlmostEqual(quiet - spent(True, 3.0 / sm.CHATTER_FADE), fresh_cost * (1 + 3 * sm.HOARSE))


class InitiativeTest(unittest.TestCase):
    def test_babbling_fades_with_age_and_answers_are_felt(self):
        sm = simulation_module
        world = Simulation(width=40, height=40, population=0, seed=3)
        young = world._add_agent(encode_dna("grazer"), 10, 10)
        elder = world._add_agent(encode_dna("grazer"), 11, 10)
        world._index_cells()
        young.age, elder.age = 0, sm.BABBLE_AGE
        self.assertAlmostEqual(sm.babble_urge(young), sm.BABBLE * young.feeling("sociability"))
        self.assertEqual(sm.babble_urge(elder), 0.0)
        before = young.reward
        situation = {"alert_to": None, "answers": [-1, young.identifier]}
        world._act(elder, "rest", situation)
        self.assertAlmostEqual(young.reward, before + sm.ANSWERED_JOY * young.feeling("sociability"))
        self.assertEqual(world.initiative_tally["grazer"]["answered_back"], 1)
        self.assertEqual(situation["answers"], [-1, -1])


class WishWordsTest(unittest.TestCase):
    """Wish-words, instinct and blind breeding: as the C++ version's tests."""

    def setUp(self):
        self.simulation = Simulation(width=10, height=10, population=0, seed=3)
        self.simulation.grass.clear()

    def test_a_calls_number_and_a_word_made_surer_weakened_replaced_and_one_call_one_wish(self):
        from tools.Brain import WISH_BREED, WISH_FLEE
        from tools.Simulation import learn_wish_word, word_key
        self.assertEqual(word_key(SILENT, [-1, -1]), -1)
        self.assertEqual(word_key(FIRST_CALL + 2, [-1, 4]), 2 * 36)  # a stop ends the word
        self.assertEqual(word_key(FIRST_CALL + 2, [0, 4]), 2 * 36 + 1 * 6 + 5)
        one = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        word, other = word_key(FIRST_CALL + 1, [3, -1]), word_key(FIRST_CALL, [-1, -1])
        learn_wish_word(one, WISH_BREED, word, 0.3)
        self.assertEqual((one.wish_word[WISH_BREED], round(one.wish_sure[WISH_BREED], 9)), (word, 0.3))
        learn_wish_word(one, WISH_BREED, word, 0.3)
        self.assertAlmostEqual(one.wish_sure[WISH_BREED], 0.51)
        learn_wish_word(one, WISH_BREED, other, 0.3)  # another word weakens it
        self.assertEqual(one.wish_word[WISH_BREED], word)
        self.assertAlmostEqual(one.wish_sure[WISH_BREED], 0.21)
        learn_wish_word(one, WISH_BREED, other, 0.3)  # and, once it is weak enough, takes its place
        self.assertEqual(one.wish_word[WISH_BREED], other)
        self.assertAlmostEqual(one.wish_sure[WISH_BREED], 0.3)
        learn_wish_word(one, WISH_FLEE, other, 0.1)  # held more surely for breeding: weakened there, not taken
        self.assertEqual(one.wish_word[WISH_FLEE], -1)
        self.assertAlmostEqual(one.wish_sure[WISH_BREED], 0.2)
        learn_wish_word(one, WISH_FLEE, other, 0.2)
        self.assertEqual((one.wish_word[WISH_BREED], one.wish_word[WISH_FLEE]), (-1, -1))
        learn_wish_word(one, WISH_FLEE, other, 0.2)  # now free, it is fleeing's
        self.assertEqual(one.wish_word[WISH_FLEE], other)

    def test_instinct_moves_one_of_little_intellect_to_call_the_most_urgent_first(self):
        from tools.Brain import WISH_BREED, WISH_DEFEND, WISH_FEED, WISH_FLEE
        dull = self.simulation._add_agent(encode_dna("grazer", intellect=1), 5, 5)
        bright = self.simulation._add_agent(encode_dna("grazer", intellect=6), 8, 8)
        dull.cooldown, dull.in_heat, dull.hunger = 0, True, 0
        bright.cooldown, bright.in_heat = 0, True
        if dull.can_breed:
            self.assertEqual(self.simulation.instinct_wish(dull, False), WISH_BREED)
        self.assertEqual(self.simulation.instinct_wish(bright, False), -1)  # its brain alone
        dull.hunger = 100
        self.assertEqual(self.simulation.instinct_wish(dull, False), WISH_FEED)
        self.assertEqual(self.simulation.instinct_wish(dull, True), WISH_FLEE)
        dull.struck_turn = self.simulation.turn
        self.assertEqual(self.simulation.instinct_wish(dull, True), WISH_DEFEND)
        dull.struck_turn, dull.hunger, dull.cooldown = -1, 0, 50  # not ready: nothing moves it
        self.assertEqual(self.simulation.instinct_wish(dull, False), -1)
        with patch("tools.Simulation.INSTINCT_INTELLECT", -1):
            dull.hunger = 100
            self.assertEqual(self.simulation.instinct_wish(dull, False), -1)

    def test_coming_nearer_meets_a_wish_to_breed_only_when_ready(self):
        from tools.Brain import WISH_BREED, WISH_NEAR
        caller = self.simulation._add_agent(encode_dna("grazer"), 5, 5)
        hearer = self.simulation._add_agent(encode_dna("grazer"), 8, 5)
        hearer.last_choice = ACTIONS.index("go_west")
        hearer.cooldown = 5  # not ready itself: coming nearer is only coming nearer
        self.assertEqual(self.simulation.deeds_of(hearer, caller), 1 << WISH_NEAR)
        with patch("tools.Simulation.BREED_WISH_READY", 0.0):
            self.assertEqual(self.simulation.deeds_of(hearer, caller), (1 << WISH_NEAR) | (1 << WISH_BREED))

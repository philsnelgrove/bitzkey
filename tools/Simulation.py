"""Turn-based Bitzkey world and its deterministic history."""

from __future__ import annotations

import bisect
import math
import random
import shutil
import tempfile
import time
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from typing import NamedTuple
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, lru_cache
from itertools import accumulate
from pathlib import Path

import numpy as np

from tools.Brain import _READ_SCALE, _READ_SHIFT  # how a brain reads each sense, to undo it
import tools.Brain as brain_rules  # its rules, as they now stand
from tools.Brain import (read_senses, ACTIONS, ALERT_CALL, CALL_COUNT, CALLS, FIRST_CALL, MAX_SOUNDS, sound_output, FORESEEN, FORESIGHT, MEMORY_GATES, MEMORY_NEURONS, OUTPUTS, SENSES, SILENT, Brain, BrainBatch, call_output,
                         OUTSIDE, OUTSIDE_FORESEEN, OUTSIDE_SENSES, VOICE_SENSES, utterance_sense, WISH, WISHES, HEARD_WISH_SENSE, WISH_BREED, WISH_REST, WISH_EAT, WISH_TRADE, WISH_FIGHT, WISH_ATTACK_THAT, WISH_FEED, WISH_DEFEND, WISH_BUILD, WISH_FLEE, OUTSIDE_THINGS, POINT, POINTED_SENSE, GOAL_SENSE, GOAL_NEED_SENSE, GOAL_DESIRE_SENSE, GOAL_THING_SENSE, GOAL_ONE_SENSE, GOAL_DEED_SENSE, MEANT_SENSE, NAMED_SENSE, MEANT_DEED_SENSE, utterance2_sense, word2_output, ATTEND, ATTEND_YES, ATTEND_NO, POINT_ONE, POINT_ONE_THING, POINT_SELF, POINT_SELF_THING, point_output,
                         choice_odds, depth_for, gene_senses, imagined_call, imagining, make_senses, memory_after, width_for,
                         MAX_UNITS, UNIT_KINDS, UNIT_STOP, UNIT_SOUND, UNIT_THING, UNIT_DEED, UNIT_NAME, UNIT_CONCEPT, UNIT_KIND_NAMES, unit_output, said_sense, heard_unit_sense,
                         VOLUME_OUTPUT, VOLUME_CHOICES, WHISPER, SPEAK, SHOUT, SCREAM,
                         OWN_CHOICE, UNSURE_OUTPUT, OTHER_CHOICE, FOCUS, SCHEMA, FOCUS_KINDS, FOCUS_OF, AGENCY_SENSE, GEAR_SENSES, WORD_KEPT_SENSE, IMAGINED_BITS,
                         OTHER_FOCUS, HOLD, HOLD_ON, HOLD_LET, GAZE_SENSES, CACHE_WATCHED_SENSE, STARTLE_SENSE, SURGE_SENSE, OWN_FOCUS_SENSE, FOCUS_HELD_SCALE, FOCUS_DANGER, FOCUS_FOOD, FOCUS_COMPANY)
from tools.Brain import BRAIN_MAX_DEPTH, BRAIN_MAX_WIDTH, BRAIN_MIN_WIDTH, INPUT_SIZE, MAX_DEPTH, MAX_WIDTH, WIDTH_STEP
from tools.Genome import brain_genes, with_brain_genes
from tools.Genome import (GENOME, SPECIES, TEMPERAMENT, TRAIT_MAX, body_word, color_from_word, colour_difference, cross, decode_nocturnal, dot_difference,
                          inherit_mind,
                          ring_difference, social_difference, social_word, BODY_MUTATION_CHANCE, COLD_TOLERANCE,
                          HEAT_TOLERANCE, MIND_MUTATION_CHANCE, TEMPERATURE_SHIFT, TEMPERATURES, decode_body, decode_climate,
                          decode_temperament, decode_terrain, decode_voice, VOICE_MAX, fits, make_dna, mind_word, share, swims, walks, with_terrain)
from tools.Census import Census
from tools.Exchange import Imported
from tools.Insights import DeathTally, Insights


GRID_SIZE = 100
NEVER_ADDRESSED = -1000000  # an animal's address_turn until it first addresses one: no call's turn
INITIAL_POPULATION = 90
GRASS_DENSITY = 50      # percent of cells that start with grass
GRASS_REGROWTH = 0.032  # share of the starting grass that grows back each turn
MAX_POPULATION = 20000  # the most Bitzkeys spawned at the start; a world's population cap is a setting
CROWDING_LIMIT = 10    # litters shrink as crowding nears this; at it, an animal doesn't breed; 0: no limit
SPAWN_GROUP = (3, 5)  # Bitzkeys spawn in groups of this many sharing one genome
# A new world's grazers start at least HUNTERS_APART squares (across and down, east and west wrapping) from its hunters'
# groups, and its hunters from its grazers', where there is room: the farthest of APART_TRIES places, else; 0: anywhere.
HUNTERS_APART = 15
APART_TRIES = 20
PREGROWTH_TURNS = 2000  # a new world's plants grow alone this many turns, uncounted, before its animals spawn
GRAZER_SPAWN_GROUP = 30  # a new world's grazers spawn in groups this large, so the hunters' prey outnumber them
MAX_IMPORTED = 120  # imported Bitzkeys, each spawning a group of its own
MAX_GRID = 1000  # the widest and tallest a world can be, in cells
# The sea: a new world's share of the map under it, in percent, and how broad its land and sea are, as a share of the
# map's width (smaller, and they break into more and smaller islands and seas). East and west, the coasts wrap round.
DEFAULT_OCEAN = 200 / 3
CONTINENT_BREADTH = 0.25
# Terrain. An avian animal's size, weapons and armour count AVIAN_BODY of its genes' (light enough to fly), and it burns
# FLIGHT_HUNGER more food; the terrestrial and aquatic can hunt or attack it only while it rests. An amphibious animal
# goes AMPHIBIOUS_SPEED of its usual steps on land, and rests AMPHIBIOUS_COOLDOWN times as long after breeding. An avian
# plant's seeds fly AVIAN_SEED_REACH times as far.
AVIAN_BODY = 0.5
FLIGHT_HUNGER = 0.25
AMPHIBIOUS_SPEED = 0.5
AMPHIBIOUS_COOLDOWN = 2.0
AVIAN_SEED_REACH = 2.0
# Stamina, 0 to 100: every action but rest tires an animal, and resting restores it. Its pace follows the day: of the
# half of each day an animal is awake, the average one acts ACTIVE_SHARE and rests the rest, spending its stamina in
# the one and getting it back in the other, however many turns a day is (see stamina_pace and rest_recovery). Before
# that pace is applied, any action but rest costs ACTION_FATIGUE, each square it moves STEP_FATIGUE more (a flyer's
# FLIGHT_FATIGUE times that), each blow it strikes STRIKE_FATIGUE and mating BREED_FATIGUE (each parent); a flyer over
# the sea, where it can't rest, tires HOVER_FATIGUE a turn more; an average turn of acting costs TYPICAL_FATIGUE. An
# animal with no stamina left can only rest, and a flyer exhausted over the sea drowns. An amphibious animal tires
# AMPHIBIOUS_FATIGUE times as fast at everything.
ACTIVE_SHARE = 2 / 3
TYPICAL_FATIGUE = 20.0  # an action and two squares' going
ACTION_FATIGUE = 10.0
STEP_FATIGUE = 5.0
FLIGHT_FATIGUE = 2.0
STRIKE_FATIGUE = 50.0
BREED_FATIGUE = 75.0
HOVER_FATIGUE = 5.0
AMPHIBIOUS_FATIGUE = 2.0
FULL_STAMINA = 100
SPAWN_SPREAD = 2      # a group's members appear within this many cells of each other's centre
# Biomes: each stretch of land or sea within one climate zone, joined square to square (east and west wrapping round),
# of BIOME_SIZE squares or more. A world started with any Bitzkeys has, on top of its population, BIOME_GROUPS groups of
# each species in every biome, each native there: the zone's usual temperature its home, and the surface's own
# terrain (terrestrial on land, aquatic at sea). As the C++ version's.
BIOME_GROUPS = 1
# Each death is kept whole, for the graph's tooltips, for this many turns; the death report counts every death since
# the world began as it happens (see DeathTally), and the tally lets go of the killers gone, but the deadliest, every
# KILLERS_LET_GO turns.
RECENT_DEATH_TURNS = 1000
KILLERS_LET_GO = 100
BIOME_SIZE = 25
# A square holds CELL_SPACE spaces, and every Bitzkey, plant or animal, takes 1 + its size of them. Bitzkeys share
# a square, and meet there as they would alongside, but none is born, moves or spawns into one without room for it.
CELL_SPACE = 10
# Full hunger doesn't kill at once: a starving Bitzkey loses this share of its full health each turn.
STARVING_DAMAGE = 0.1
# What a large body costs, against all it gains, so that size isn't simply better: it burns 1 + SIZE_HUNGER times its
# size squared as much (a share of the size range: twice as much at the largest, by default); it wastes away
# 1 + SIZE_STARVING times its size as fast starving; a hunter's blow misses a small animal outright with a chance of
# SMALL_HIDING times its smallness squared (40% at the smallest, none at the largest); and the smallest are infants
# SMALL_MATURITY as long as their lifespans would make them, rising to the whole of it at the largest.
SIZE_HUNGER = 1.0
SIZE_STARVING = 1.0
SMALL_HIDING = 0.4
SMALL_MATURITY = 0.1  # the smallest an infant some 4 days, the largest 360
# Meat lasts: the share of its fullness that is meat empties at this share of the usual rate.
# Meat lasts seven times as long as plant food: a meal of meat a week to a meal of plants a day. An omnivore's mixed
# fullness empties at the mix of the two rates.
MEAT_DIGESTION = 1 / 7
# Feeble: an animal in its infancy (the first FEEBLE_YOUTH of its lifespan) or its old age (past AGEING of it)
# has every body trait, and its health, at FEEBLE_SHARE of its own.
FEEBLE_YOUTH = 1 / 30  # 360 days for the largest; the smallest SMALL_MATURITY of their 36
PREDATOR_INFANCY = 0.5  # a predator is an infant this share as long
GRAZER_INFANCY = 0.5  # and a grazer this share as long
OMNIVORE_INFANCY = 0.5  # and an omnivore this share as long
GRAZER_GESTATION = 0.5  # a grazer carries its young this share as long as its size would have it
FEEBLE_SHARE = 0.5
DEPLOY_GROUP = 5      # Bitzkeys deployed from the catalog onto a running world, of each chosen, a click
USE_GPU = 0  # the C++ version's: 1 thinks on the GPUs; the Python version always thinks on the CPU
SPAWN_AT_HOME = 1     # 1: a group appears in rows whose usual temperature is its home (the nearest, if none); 0: anywhere
# Earlier versions kept the history on disk, in folders among the temporary files.
HISTORY_PREFIX = "bitzkey-history-"  # their names start so
STALE_HISTORY_HOURS = 24  # one left this long by a run that never closed it is cleared away
CORPSE_FERTILITY = 2   # grass grows this many times as fast on and around a corpse
FIRE_STONES = 2  # carried stones that strike a fire, and are kept; else a club and a wood rubbed together, the wood spent
WATERED_REACH = 7  # steps from water within which hot land grows grass and can be tilled
# An animal awake out of its own hours, in the dark if active by day or in the light if active by night (at its dusk and
# dawn), sees OFF_HOURS_SIGHT as far as in its own, at least a step. Calls carry as far either way.
OFF_HOURS_SIGHT = 0.5
CORPSE_TURNS = 90  # under four days
CORPSE_PLANT = 0.1     # chance an animal's body that rots away entirely leaves the seed of a new plant where it lay
BREED_RESERVE = 0  # hunger a parent must still have spare after paying to breed
# The most a partner's ring and dot colours may differ from an animal's own before it shuns
# them, at no tolerance; full tolerance widens both to 1, accepting any partner of its species.
MATE_RING_DIFFERENCE = 0.05
MATE_DOT_DIFFERENCE = 0.20
LITTER_RANGE = (1, 6)  # young per birth, while there is room around the parent
LITTER_SIZE_WEIGHT = 0.5  # how much of litter size comes from small bodies; the rest from the litter trait
SMALL_LITTERS = 2.0  # the smallest bodies' litters are this many times the usual, falling evenly to the usual for the largest
# Turns an animal carries its young, from mating to birth: from the first for the smallest body to the
# second for the largest, evenly between, rounded half up.
GESTATION = (30, 150)  # a day and a quarter to six and a quarter days
# Heat: an animal is fertile only while in heat, a stretch of the turns before its next winter, the winter of the row
# it stands in. Heat ends HEAT_CLOSEST of a year before that winter, and HEAT_FORESIGHT more for the most patient, who
# breed further from it; it begins HEAT_LENGTH of a year before it ends. No animal is in heat through its own winter,
# and one where no winter comes, at the polar caps or the equator's heart, always is. By species.
HEAT_CLOSEST = {"grazer": 0.1, "omnivore": 0.1, "predator": 0.1}
HEAT_LENGTH = {"grazer": 0.5, "omnivore": 0.5, "predator": 0.5}
HEAT_FORESIGHT = 0.15
BIRTH_REACH = 2  # young are born on the free cells nearest their mother, up to this many cells away
# Years a Bitzkey, plant or animal, is expected to live: the smallest bodies, with the fastest
# metabolisms; middling ones; and the largest, with the slowest. Between them, lifespan rises steadily
# with the metabolism slowing.
LIFESPAN_YEARS = (3.0, 15.0, 30.0)  # long enough for even the smallest to see its winter come round again
METABOLISM = (1.6, 0.6)  # metabolic rate of the smallest and the largest bodies
STOMACH = (0.5, 2.0)     # food a body holds, relative to the middle, from the smallest to the largest;
                         # hunger is how empty it is, so a meal fills a small stomach more
SIZE_IN_MIGHT = 0.5      # share of fighting strength and toughness that comes from body size
AGEING = 0.7  # from this share of its lifespan, an animal may die of old age

DEATH_PENALTY = 2.0
SLOW_DEATHS = frozenset(("old age", "starved", "froze", "overheated"))  # deaths no last choice is blamed for
# Breeding is the greatest pleasure there is, and courting a mate into reach the next: each at three quarters
# of its full strength, and the rest by libido, so even the coldest animal learns to seek a mate. Courting is
# rewarded only once it brings a ready, willing partner within MATE_REACH; neither costs anything when it fails.
BREED_JOY = 4.0
COURT_JOY = 2.5
LIBIDO_IN_JOY = 0.25  # the share of those pleasures that libido sets
FIGHT_JOY = 0.5
COMPANY_JOY = 0.1
CURIOSITY_JOY = 0.15   # pleasure of setting off in a direction, scaled by curiosity
CURIOUS_EXPLORATION = 0.1  # the chance, times its curiosity, that an animal tries any of its options at random rather
                            # than as its brain values them, so no option goes untried for good
# Boredom, 0..1: rising as an animal keeps to what it did lately, easing as it does what it hasn't for BOREDOM_HORIZON turns.
# It is felt, unpleasant, and may turn any choice into another, the longest undone the likeliest.
BOREDOM_HORIZON = 200
BOREDOM_RISE = 0.02
BOREDOM_RELIEF = 0.25
BOREDOM_DRIVE = 0.2
BOREDOM_UNEASE = 0.2
UNTRIED_HOPE = 1.0  # see hope_for_untried
# Foresight: a brain learns what its next turn will bring at this share of its learning rate, one foreseen thing a turn
# in rotation. How far what came differs from what it foresaw is its surprise, felt as a small pleasure.
FORESIGHT_LEARNING = 0.5
SURPRISE_JOY = 0.2
# Imagining: an animal awake and in no peril asks its brain what would come of its IMAGINED_OPTIONS best-valued options,
# and those it foresees leaving it better off gain on the others by this much for each whole unit.
IMAGINATION = 0.5
IMAGINED_OPTIONS = 3
FORESIGHT_SCALE = 10  # hunger, health and stamina change by hundredths a turn: foreseen at this many times that
RESTLESS_CURIOSITY = 0.5  # the chance, times a half and its curiosity, that an animal whose brain chose to rest (not made
                          # to) does any of its other options instead; in peril, neither, but as its brain chooses
# Moving costs food. A walk, a single cell, saves this share of the turn's burn, as resting does; going
# as far as its speed allows costs this share of a turn's burn more for each cell beyond the first.
WALK_REST = 0.5
GO_EFFORT = 0.25
FEAR_DREAD = 0.3
UNEASE = 0.1           # how much an intolerant animal minds other species close by
CLIMATE_UNEASE = 2.0   # discomfort two or more steps from home, half that one step; less for the hardy
PATIENT_DISCOUNT = 0.99  # gamma at the highest patience: how far ahead the patient look
IMPATIENT_DISCOUNT = 0.9  # and at the lowest: even the least patient look some ten turns ahead
# Tiredness is felt: an unease of FATIGUE_UNEASE x the cube of the stamina spent, hardly felt while fresh and sharply
# near exhaustion, times one and a half less its resilience (the resilient mind it least).
FATIGUE_UNEASE = 0.5
RESTING_UNEASE = 1.0  # unease, a turn, of having chosen to rest out of its temperature, two or more steps from home (half one step; less if hardy)
HOMEWARD_UNEASE = 3.0  # more discomfort away from home, rising with the distance to home to this at half the map's height
EMPATHY_PAIN = 0.15    # how much an empathetic animal feels another's wound; twice that for a death
# Parental attachment: a parent is glad of its own young, still infants, within its sight, up to PARENT_JOY with
# three or more, and grieves PARENT_GRIEF when one of them dies, wherever it is; both by half again and up to one
# and a half times as much with its empathy. Neither tells it what to do: what keeps its young alive is for its
# brain to learn.
PARENT_JOY = 0.3
FEEDING_JOY = 1.0  # how glad a parent is of feeding a starving infant of its own, and in proportion for one less hungry; more if empathetic
FEED_HUNGER = 25.0  # a parent may feed its infants within its sight once one of them is this hungry
PARENT_GRIEF = 2.0
# A hunter that kills a mother carrying young feels remorse, by half again and up to one and a half times as much
# with its empathy: a lesson, not a law.
PREGNANT_REMORSE = 1.0
# Lessons of restraint, felt, not laws. A hunter that kills where few others of its prey are left in its sight is
# uneasy (HUNTER_RESTRAINT, in full with none left, none with PREY_PLENTY or more). One that eats grass or a plant and
# leaves none of either in its sight is uneasy (LAST_BITE). One whose sown seed sprouts within its sight is proud
# (SOWER_PRIDE). A herd-mate's starving teaches those who see it FAMINE_LESSON of what a sudden death does.
PREY_PLENTY = 4
HUNTER_RESTRAINT, LAST_BITE, SOWER_PRIDE, FAMINE_LESSON = 1.0, 0.5, 1.0, 1.0
# A sense of plenty: the food within FORAGE_RADIUS (prey for a hunter; plants and grassy squares for a grazer, and
# both for an omnivore) against its memory of it there, which follows the food over about a day: 0.5 as remembered,
# toward 1 for more and 0 for less.
# Society: an animal sees what happens to its herd-mates (its pack, for a predator) within its sight. A
# herd-mate's kill is a success, its death (but of old age) a failure; the witness learns from it as
# if it had made the herd-mate's last choice itself, and feels it, by its empathy times its intellect.
FATAL_LESSON = 5.0  # how many times as hard a herd-mate's death teaches those who see it
SOCIAL_LEARNING = 1.0  # how fast it learns from what it sees, beside learning from its own choices
SOCIAL_MOOD = 0.3      # how much what it sees moves its mood
SOCIAL_MEMORY = 0.93   # the share of a seen success or failure it still senses a turn later (0.8 every three hours)
OTHER_KIND = 0.4       # how much of that pain reaches it when the victim is of another species
# The social background's traits. Loyalty: whenever it can herd, an animal values keeping to its herd this much
# more, times its loyalty. Dominance: a ready animal breeds with the most dominant willing partner in reach, and
# a territory's crowding troubles the dominant less and the submissive more, by up to this share.
LOYALTY_PULL = 0.25
# Loyalty to a leader: a follower turns from the leader it holds its standout to one held in more esteem only by
# chance. Not at all unless the new one is esteemed more by its loyalty times LOYALTY_MARGIN; past that, with the
# share of the way it is from there to the most there can be, raised to its loyalty. A loyal one needs a far better
# one even to waver; one without loyalty turns to any better on a whim.
LOYALTY_MARGIN = 0.5
# Convictions: a trait at CONVICTION_LEVEL of its full range or more is one it won't break, even starving. Empathy: a
# grazer won't uproot a plant, and a predator won't hunt, strike or feast on an infant or one carrying young.
# Tolerance: it won't strike a foe nor drive one from its land, only defend itself and its own; it still hunts to eat.
CONVICTION_LEVEL = 1.0
# Scruples, short of conviction: the kinder value uprooting a plant EMPATHY_SCRUPLE less, times their empathy, and a
# predator likewise hunting, striking or feasting on an infant or one carrying young; the more tolerant value striking
# a foe or driving one out TOLERANCE_SCRUPLE less, times their tolerance, though not hunting to eat.
EMPATHY_SCRUPLE, TOLERANCE_SCRUPLE = 1.0, 1.0
# Sociability: an animal values making an offer this much more, times its sociability.
SOCIABLE_TRADE = 0.25
# Its generosity: the strongest of its patience, sociability and empathy, less the strongest of its dominance,
# aggression and appetite, from -1 to 1. Food brought to its herd's store gladdens it by SHARE_JOY times that, and
# eating fruit off a plant, a kill where it lies or what it carries, with a herd to share with, by SELFISH_JOY times
# less: the generous glad to share and uneasy at keeping, the greedy the other way about.
SHARE_JOY, SELFISH_JOY = 0.5, 0.1
# And with a friend in sight there, KIN_SHARE_JOY times its kinship besides, however greedy it is.
KIN_SHARE_JOY = 1.0


def swayed(loyalty: float, margin: float, chance: float) -> bool:
    need = LOYALTY_MARGIN * loyalty
    if margin <= need or need >= 1.0:
        return False
    return chance < ((margin - need) / (1.0 - need)) ** loyalty


def agent_cue(agent, action: int) -> int:
    """Its cue for an action: one taken on from another, or else its own first, by chance (as the C++ version's)."""
    taken = agent.cues[action]
    return taken if taken >= 0 else FIRST_CALL + min(CALL_COUNT - 1, int(whim(agent.identifier ^ ((action + 1) * 40503), 0x43554553) * CALL_COUNT))


def cue_cry(agent) -> int:
    """The sound it cries out in pain or panic: its own, or else its first, by chance."""
    return agent.cry if agent.cry >= 0 else FIRST_CALL + min(CALL_COUNT - 1, int(whim(agent.identifier, 0x435259) * CALL_COUNT))


def whim(identifier: int, turn: int) -> float:
    """A chance of its own this turn, 0 to 1, as the C++ draws it."""
    mask = (1 << 64) - 1
    z = (((identifier & 0xFFFFFFFF) << 32 | (turn & 0xFFFFFFFF)) + 0x9E3779B97F4A7C15) & mask
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return ((z ^ (z >> 31)) >> 11) * 2.0 ** -53


PARENTAL_INSTINCT = 2.0  # how much of the gap between feeding its young and its best other option a parent closes, times
                         # the hungriest's hunger and a half and its empathy: at 2, half hungry, level
INFANT_HERDING = 1.0  # how much more an infant values keeping to its kind, and it herds once a cell from their middle
NURSING_REACH = 2     # each turn, a grown animal feeds the hungriest infant of its kind this close, a turn's burn of food,
NURSING_LIMIT = 80    # while it stays below this hunger itself
DOMINANCE_EASE = 0.5
# Trust: how much more, or less, the most and least trusting take in what they see of their herd-mates, by
# this share; and an alert reaches it from a herd-mate this many times its trust times its sight away.
TRUST_HEED = 0.5
TRUST_REACH = 2.0
STUDENT_INTELLECT = 4  # the least inborn intellect an animal needs to be taught
STUDENT_AGE = 0.5  # the oldest a student may be, as a share of its elder's age
STUDENT_TRUST = 0.25  # how trusting an animal must be to be willing to be taught
TEACHING_JOY = 1.0  # how glad an elder is of teaching a student; more if empathetic
# Tutoring, as the C++ version's (see there): one lesson to one of its kind beside it, not a foe, for a call's hunger:
# a recipe it lacks, else archery from a better shot, else a try nearer a recipe's mastery (TUTOR_JOY to the tutor).
TUTOR_JOY, TUTOR_PRACTICE = 0.5, 0.5  # a lesson a day, of mastered crafts, worth TUTOR_PRACTICE of real practice
ARCHERY_WORTH_TEACHING = 0.05  # how much the better a shot a tutor must be to teach archery
# Kinship: the most a herd-mate's or partner's social background may differ from its own, at full kinship and
# no tolerance, is 1 less this; less kinship, or more tolerance, accepts more.
KINSHIP_SHUN = 0.8
# The mind's new traits. Memory: an animal remembers where it last fed, and where it was last struck, for up to
# MEMORY_TURNS at the best memory, fewer the poorer. Resilience: the most resilient get over a herd-mate's failure
# faster, and fear a bad experience less, by up to this share, the least resilient slower and more. Moodiness:
# experience moves the moodiest temperament by up to this share more, the steadiest by this share less.
MEMORY_TURNS = 300
RESILIENCE = 0.5
MOODINESS = 0.5
LEARNING_RATE = 0.027  # at the highest intellect, before its boost
# The clever learn faster. The learning rate rises with intellect, and on top of that by up to
# LEARNING_BOOST times again at the highest; the least intelligent get no boost. And each turn an
# animal re-learns from REPLAY_PER_INTELLECT of its most recent experiences for each point of its
# inborn intellect, so the least replay none.
LEARNING_BOOST = 1.0
LEARNING_FLOOR = 0.25  # the share of LEARNING_RATE even the dullest learns at, intellect adding to it
REPLAY_PER_INTELLECT = 2
# What an animal learns toward is held between -VALUE_LIMIT and VALUE_LIMIT, so that a brain's overestimates, fed back
# into what it learns, can't run away with its values; 0: no limit. As the C++ version's.
VALUE_LIMIT = 50.0


def food_near(species: str, sense: Mapping[str, float]) -> float:
    """The food it senses, by what it eats: 0 none near, to 1 beside it."""
    food = 0.0
    if species != "predator":
        food = max(sense["grass_here"], sense["grass_closeness"], sense["plant_closeness"])
    if species != "grazer":
        food = max(food, sense["prey_closeness"], sense["kill_closeness"], sense["carrion_closeness"])
    return food


def foreseen_worth(sight: Sequence[float]) -> float:
    """How much better off a brain foresees itself, all counting alike."""
    return sight[1] + sight[2] + sight[3] - sight[0]


def what_changed(species: str, before: Sequence[float], now: Sequence[float]) -> list[float]:
    """What a turn did to what a brain foresees, as it foresees it."""
    was, is_now = dict(zip(SENSES, before)), dict(zip(SENSES, now))
    scaled = [max(-1.0, min(1.0, FORESIGHT_SCALE * (is_now[name] - was[name]))) for name in ("hunger", "health", "stamina")]
    return [*scaled, food_near(species, is_now) - food_near(species, was)]


def limited_value(target: float) -> float:
    return max(-VALUE_LIMIT, min(VALUE_LIMIT, target)) if VALUE_LIMIT > 0 else target
PREDATOR_LEARNING = 1.0  # a predator's brain learns this many times as fast, from its own choices and replays;
# an omnivore's gets half the bonus
# Food that takes a kill is harder to learn than grass: a choice to hunt, attack or feast is learnt from
# KILL_FOOD_LEARNING times as much, by any animal, and one to eat, forage, browse or uproot PLANT_FOOD_LEARNING.
# Breeding and courting may be learnt from more than other choices, BREED_LEARNING and COURT_LEARNING times as much;
# by default no more, as learning them harder unsettles the brain for all else (their pleasures teach them instead).
KILL_FOOD_LEARNING = 2.0
PLANT_FOOD_LEARNING = 0.5
BREED_LEARNING = 1.0
COURT_LEARNING = 1.0
# Forced lessons: 1 learns from every turn, even one with no choice in it (resting through its night or exhausted,
# panicking or frozen); 0 learns only from the turns it chose what to do.
FORCED_LESSONS = 0
KILL_FOOD = frozenset(ACTIONS.index(action) for action in ("hunt", "attack", "feast"))
PLANT_FOOD = frozenset(ACTIONS.index(action) for action in ("eat", "forage", "browse", "uproot", "eat_pile", "eat_carried", "eat_seed"))


def lesson_weight(choice: int, outcome: float) -> float:
    """How much a lesson from a choice counts: a success (an outcome above 0) by the choice's learning weight, a
    failure as any other, so that a weight makes success more, or less, memorable without making failure so."""
    return choice_learning(choice) if outcome > 0 else 1.0


def choice_learning(choice: int) -> float:
    """How much more, or less, a success from a choice is learnt from: for the food it seeks, or the mate."""
    if choice == ACTIONS.index("breed"):
        return BREED_LEARNING
    if choice == ACTIONS.index("court"):
        return COURT_LEARNING
    return KILL_FOOD_LEARNING if choice in KILL_FOOD else PLANT_FOOD_LEARNING if choice in PLANT_FOOD else 1.0


def mating_joy(agent: Bitzkey, joy: float) -> float:
    """A pleasure of mating as an animal feels it: LIBIDO_IN_JOY of it by its libido, the rest whatever it is."""
    return joy * (1 - LIBIDO_IN_JOY + LIBIDO_IN_JOY * agent.feeling("libido"))
# Primal fear: facing a hunter stronger than itself, an animal may be overcome, each turn, with a chance of
# PRIMAL_FEAR times how lopsided the fight would be (predators PRIMAL_FEAR_PREDATORS as often, and less
# the hungrier, none as they starve). While a
# hunter is in sight it then panics every turn, fleeing, or, with a chance of PRIMAL_FREEZE at the lowest
# intellect and none at the highest, freezes and does nothing at all.
# The instinct to hunt: whenever hunting or attacking is open to a predator, it values each this much more,
# times its hunger as a share, whatever its brain has learnt; the brain's learning adds to it.
HUNTING_INSTINCT = 1.0
MATE_REACH = 2         # a partner within this many steps is close enough to breed with
MATING_CALL = 0.5      # how much more a predator ready to breed values breeding, or else courting a mate it sees
MATING_CALL_RANGE = 2.0  # a predator ready to breed that sees no mate seeks one this many times its sight off
OMNIVORE_MATING_CALL = 0.25  # an omnivore's milder mating call
OMNIVORE_MATING_CALL_RANGE = 2.0  # and how far, times its sight, one ready to breed that sees no mate seeks one
FIRST_BREEDING_INSTINCT = 3.0  # how much more one of a world's first, ready to breed, values breeding, or else courting
HUNTER_BREEDING_COST = 0.5  # share of the usual breeding cost a predator or omnivore pays
GRAZER_BREEDING_COST = 0.5  # share of the usual breeding cost a grazer pays
PREDATOR_STING = 0.5   # share of a victim's spines a predator striking it takes
# A species grown scarce breeds more cheaply: below SCARCE_POPULATION living, its breeding cost falls evenly, to
# RARE_BREEDING_COST of the usual at RARE_POPULATION or fewer.
SCARCE_POPULATION = 100
RARE_POPULATION = 10
RARE_BREEDING_COST = 1 / 3
GRAZER_SCARCE_POPULATION = 300  # grazers' cheap breeding begins below this many,
GRAZER_RARE_BREEDING_COST = 1 / 9  # and falls to this share of the usual cost at RARE_POPULATION or fewer
PREDATOR_FULL_LITTER_FOOD = 8.0  # a predator's full litter needs this many times the prey a predator needs to breed
# Predators glutting the world turn on one another: above PREDATOR_GLUT alive, their reluctance to hunt other kinds of
# predator wears away, to none at twice it; past that their own kind become prey too, fully at three times it. So do
# predators whose prey are dying out: below twice the rare-prey line, other kinds, to none at it; below that, their own
# kind too, fully with none left.
PREDATOR_GLUT = 600
FULL_LITTER_FOOD = 4.0  # a full litter needs this many times the home food a mouth needs to breed; at the need, 1/this
RARE_PREY = 1800        # a hunter doesn't breed while its prey species (all together) number under this percentage of its own
HUNTERS_PREY = {"predator": ("grazer", "omnivore"), "omnivore": ("grazer", "predator")}  # the species each hunter lives on


def scarcity_share(population: int, species: str | None = None) -> float:
    """The share of the usual breeding cost a species of this many living pays: all of it at SCARCE_POPULATION or
    more, falling evenly to RARE_BREEDING_COST at RARE_POPULATION or fewer; for grazers, from GRAZER_SCARCE_POPULATION
    to GRAZER_RARE_BREEDING_COST."""
    grazer = species == "grazer"
    scarce = GRAZER_SCARCE_POPULATION if grazer else SCARCE_POPULATION
    rare_cost = GRAZER_RARE_BREEDING_COST if grazer else RARE_BREEDING_COST
    if population >= scarce:
        return 1.0
    if population <= RARE_POPULATION or scarce <= RARE_POPULATION:
        return rare_cost
    return rare_cost + (1 - rare_cost) * (population - RARE_POPULATION) / (scarce - RARE_POPULATION)
NEWBORN_FOOD = 15.0    # parents conceive only as many young as can each start with this much of a stomach of food; 0: no limit
BREEDING_COST_MOST = 25.0  # the hunger the least fertile pay to breed: the most a parent could give its young
PACK_MOUTHS = 0.5      # a hunter's pack-mates count as this many mouths each on its food, sharing their kills
BLOODLUST = 1.0        # how much more a predator values feasting whenever it sees a fresh kill, whatever its hunger
CARRION_CRAVING = 1.0  # how much more an animal values scavenging carrion it sees, at the highest carrion trait;
                       # nothing up to the middle of the trait's range
CARRION_AVERSION = 1.0  # how much less a carrion-eater values hunting and attacking, at the highest carrion trait, likewise
CARRION_COWARDICE = 1.0  # a carrion-eater's least chance of breaking when struck, at the highest carrion trait, likewise
ALERT_JOY = 0.1        # pleasure of alerting its herd: to a hunter, for a grazer; to a fresh kill, for a hunter
ALARM_REACH = 6        # an alarmed animal knows where the hunter is within this many steps
# Calls (Brain.py): one carries this many steps times a half and its caller's size (a share of its range), at least
# one, and costs its caller this much hunger, as any call does, the alert among them.
CALL_REACH = 16
# Volume (the user's design): 1, each call whispered (heard by none but itself, costing nothing, a word whispered still
# kept by habit), spoken (SPEAK_REACH steps, to those beside it) or shouted (its full reach, hunters among the hearers),
# as its brain chooses, or screamed, unbidden, crying out in fear or pain. 0: all shouted. As the C++ version's.
VOLUME = 1.0
SPEAK_REACH = 1
# The self-model (the user's milestone; see SELF_FORESIGHT): what the world does anyway foreseen, and agency sensed
# (AGENCY); itself foreseen, its choice, surprise and focus (SELF_FORESIGHT); its whisper heard by itself (INNER_VOICE);
# imagining trusted the less the more surprised it foresees it will be (CERTAINTY_TRUST); the choice of the nearest it
# knows foreseen (OTHER_FORESIGHT); and its focus, the kinds of thing it did not turn to sensed dimmer (FOCUS_DIM).
# As the C++ version's.
AGENCY = 1.0
SELF_FORESIGHT = 1.0
INNER_VOICE = 0.5
CERTAINTY_TRUST = 0.5
OTHER_FORESIGHT = 1.0
FOCUS_DIM = 0.25
GAZE_SENSE = 1.0  # gaze, body language: the kind the nearest in sight looked at last turn, and whether at it; as the C++ version's
GAZE_RANGE = 4  # how many steps away gaze is read
GAZE_WARNING = 0.3  # a blow from one seen looking at the struck the turn before is this much likelier to miss
# Self-awareness pressures (see the C++ version's): hidden stores, the schema as a forecast, reflections, startles.
CACHE_SPOIL = 0.25
SCHEMA_FORECAST = 1.0
SCHEMA_LESION = 0.0  # for a test on a copy: 0 its schema sensed, 1 none, 2 scrambled kind to kind; as the C++ version's
# Attention capture (see the C++ version's): unsensed pulls of each kind take its focus past a threshold unless it holds it.
CAPTURE_RATE = 0.0
CAPTURE_THRESHOLD = 1.0
CAPTURE_NOISE = 0.2
HOLD_COST = 0.25
REFLECTION = 0.5
STARTLE_RATE = 0.05
# Initiative (see the C++ version's): pleasures got used to per action, joy in errors falling, the surge.
REWARD_ADAPTATION = 0.5
ADAPT_RATE = 0.05
PROGRESS_JOY = 0.2
PROGRESS_FAST = 0.1
PROGRESS_SLOW = 0.01
SURGE_THRESHOLD = 2.5
SURGE_BASELINE = 0.02  # how fast its usual gap and spread move
SURGE_SPREAD_FLOOR = 0.05  # the least spread a gap is judged by
SURGE_DECAY = 0.8
SURGE_LEARN = 1.0
SURGE_BOLD = 0.5
SURGE_PERSIST = 0.3
OTHER_FOCUS_FORESIGHT = 1.0  # how fast, of its foresight learning, it learns the focus the one whose gaze it sees turns to
FOCUS_BOREDOM = 0.5  # each kind loses FOCUS_TIRE_STEP of value per unit of its tiredness, per unit, by restlessness; as the C++ version's
FOCUS_TIRE_STEP = 0.1
FOCUS_RECOVERY = 0.02  # the kind turned to gains 1 of tiredness, each other kind loses this share of its own; as the C++ version's
FOCUS_FATIGUE = 0.05  # its focus sensed this much dimmer each turn held past the first, up to FOCUS_DIM; as the C++ version's
CALL_COST = 0.0  # hunger for each sound of a call: two sounds cost twice as much as one (0.3 until 3.214)
CALL_EFFORT = 0.05  # each call taught this much less for its effort, felt not paid; as the C++ version's
# Learning a word (the user's idea, the action learn): one spoken to alone may say the sounds back to the speaker,
# pointing at what it guesses they mean, offered with a chance of the higher of its curiosity and intellect. A right
# guess is worth LEARN_GAIN times what the learner understood of it, at least LEARN_MATCH, to both. As the C++ version's.
LEARN_GAIN = 3.0
LEARN_MATCH = 0.1
# A wrong guess, corrected by the speaker saying the word and pointing again, is worth LEARN_CORRECTED of the least
# right guess, taught as the right pairing; and with chance LEARN_INSIGHT x intellect a learner reads the meaning at
# once. As the C++ version's.
LEARN_CORRECTED = 0.5
LEARN_INSIGHT = 1.0


def minds_met(listener, speaker) -> float:
    """What two minds bring to a word learnt between them: each one's intellect, 0..7, at least 1, multiplied (1 to 49)."""
    return float(max(1, int(listener.mind["intellect"])) * max(1, int(speaker.mind["intellect"])))


# Trying again (the user's idea): a word said to one alone, two turns on not answered with a right guess, may be said
# again with the same point, up to ADDRESS_RETRIES times: offered, and with a chance of its sociability compelled.
ADDRESS_RETRIES = 3
# Goals (the user's design, in longing's place): needs, what eases each learnt from its own life, and a goal held with
# rising urgency till reached, given up or let go. As the C++ version's: see GOAL_JOY there.
NEEDS = 6
NEED_HUNGER, NEED_FATIGUE, NEED_PAIN, NEED_FEAR, NEED_LONELINESS, NEED_DISCOMFORT = range(NEEDS)
NO_GOAL, GOAL_FOR_THING, GOAL_FOR_ONE, GOAL_FOR_DEED = range(4)
RELIEF_RATE = 0.05
RELIEF_INHERIT = 0.5
RELIEF_ONES = 6
GOAL_MIN_RELIEF = 0.01
GOAL_RISE = 0.05
GOAL_STUBBORNNESS = 0.5
GOAL_PATIENCE = 48
GOAL_UNEASE = 0.1
GOAL_JOY = 1.0
GOAL_GIVE_UP = 0.2
GOAL_PROGRESS = 0.05
GOAL_SATED = 0.05
GOAL_URGENCY_MAX = 2.0
# Desire (the user's design): what felt good after nearing each thing or companion, or doing each deed, learnt at
# WANTING_RATE (WANTING_INHERIT of the parents' at birth); a cue (in sight, seen done, or heard, HEARD_CUE) sparks it,
# times a half and curiosity (things, deeds) or sociability (companions), lingering DESIRE_LINGER a turn; the strongest
# spark, if DESIRE_MIN, against the worst need: the greater pull is the goal. Reached, pleasure in it fades by
# PLEASURE_FADE, returning PLEASURE_RETURN a turn. As the C++ version's: see DESIRE there.
DESIRE = 1.0
WANTING_RATE = 0.05
WANTING_INHERIT = 0.5
HEARD_CUE = 0.5
DESIRE_LINGER = 0.7
DESIRE_MIN = 0.01
PLEASURE_FADE = 0.3
PLEASURE_RETURN = 0.02
# Remembered places (desire's option A): where it stood when a thing was close (CLOSE_SEEN), where it last saw each
# companion; out of sight, a remembered place wakes desire REMEMBERED_CUE as strongly as sight, fading over PLACE_MEMORY
# turns, forgotten when found empty; a goal's way is sensed toward it. As the C++ version's.
REMEMBERED_CUE = 0.3
PLACE_MEMORY = 500
CLOSE_SEEN = 0.75
# What woke a desire's spark (for the probe): nothing, seen, its remembered place, another seen doing the deed, heard.
CUE_NONE, CUE_SEEN, CUE_REMEMBERED, CUE_SEEN_DONE, CUE_HEARD = range(5)
# Ingenuity (see OPENS_RATE): what opens what, learnt; steps toward a goal shut to it, as deep as patience and curiosity
# allow. As the C++ version's.
OPENS_RATE = 0.05
OPENS_INHERIT = 0.5
OPENS_MIN = 0.1
PLAN_DEPTH = 3.0
OPENS_LINKS = 24
# Asking (see HELPED_JOY): a stuck goal (shut to it) coming free within HELP_WINDOW turns after it called while stuck,
# one of its kind beside it, is HELPED_JOY times its sociability; coming beside one of its kind it heard call while
# stuck, HELPING_JOY times its sociability. As the C++ version's.
_SITUATION = np.array([sense for sense in range(SENSES.index("heard_first_1")) if not SENSES.index("heard_call_1") <= sense < SENSES.index("memory_1") + MEMORY_NEURONS])  # see _keep_habit
HELP_WINDOW = 3
HELPED_JOY = 1.0  # and the call it made while stuck is taught it (as CALL_HARM); brains sense their goal stuck
HELPING_JOY = 0.2
HELP_WITNESS = 0.5  # useful help only (see HELPED_JOY in the C++ version): its witnesses' share of the joy
HELP_GAVE, HELP_DROPPED, HELP_DEFENDED, HELP_LED = range(4)
# Values (see VALUE_KINDS in the C++ version): what each kind of joy is worth to it, inherited and taught.
TRADE_VALUE, HELP_VALUE, GIFT_VALUE, GLORY_VALUE, TALK_VALUE, GOAL_VALUE, LIKING_VALUE, TEACHABLE_VALUE = range(8)
VALUE_KINDS, VALUE_MAX = 8, 3.0
VALUE_MUTATION = 0.05
VALUE_INHERIT = 0.5
VALUE_TEACH = 0.1
LIKING = 0.5
HAWK_WINDOW = 20  # hawking (see HAWK_JOY in the C++ version): turns from the owner's call and the buyer's move to the deal
HAWK_JOY = 1.0
HAWK_BUYER = 1
WOO_WINDOW = 20  # wooing (see WOO_JOY in the C++ version): turns from the caller's call and the comer's move to the mating
WOO_JOY = 1.0
WOO_COMER = 1
CONVERSE_WINDOW = 3  # conversation (see CONVERSE_JOY in the C++ version): a reply to one that lately replied
CONVERSE_JOY = 0.3
CONCEPTS_SIZE = 1  # concept-words (see CONCEPTS_SIZE in the C++ version): words for aims and values
INFLUENCE_JOY = 0.5  # influence (see INFLUENCE_JOY in the C++ version): how far a call moved its hearers' choices
INFLUENCE_LESSON = 1.0
INFLUENCE_HEARERS = 3
INFLUENCE_SAMPLE = 1.0
INFLUENCE_USEFUL = 0
DEAF = 0  # for experiments: no animal hears another's call
MESSAGE_UNITS = 4  # messages (see MESSAGE_UNITS in the C++ version): units a call may go on with after its words
ORDER_SAMPLE = 0.1
# Order agreement (the user's choice): each animal remembers which way round it has heard each pair of word kinds; a
# hearer judges a message's mixed word pairs against that (the way heard more 1, the other -1, else 0), and the mean is
# credited to the caller the next turn as influence is: added to the call's lesson at ORDER_LESSON, felt at ORDER_JOY
# times its sociability and talk value. Which way round is not said. As the C++ version's. 0 for none.
ORDER_JOY = 0.5
ORDER_LESSON = 1.0
# Terrain (the user's design): ridges and thickets grown once in a world's life on its land (TERRAIN_RIDGES and
# TERRAIN_THICKETS percent of it) by a draw of their own; both block sight through them (LINE_OF_SIGHT), though one on a
# ridge sees over all; calls are heard through them. A step onto a ridge costs RIDGE_CLIMB times a step's effort, one into
# a thicket THICKET_SLOW steps of its pace; RIDGE_CAVES percent of ridge squares hold a cave, a shelter. As the C++ version's.
LINE_OF_SIGHT = 1
TERRAIN_RIDGES = 3.0
TERRAIN_THICKETS = 8.0
RIDGE_CAVES = 5.0
RIDGE_CLIMB = 2.0
THICKET_SLOW = 2
# Told places: one attending to a finger pointed at a pile it does not itself see knows where that pile lies for
# TOLD_MEMORY turns, sensed and sought as one in sight. 0 for none.
TOLD_MEMORY = 10
# Windfalls: about once in WINDFALL_DAYS days a fruiting tree drops WINDFALL_FRUIT portions of fruit, or a carcass leaves
# WINDFALL_MEAT of meat, only deep in a thicket (most neighbours ridge or thicket), where fewest animals see it;
# with no thicket, none falls. 0 days for none.
WINDFALL_DAYS = 90.0
WINDFALL_FRUIT = 40
WINDFALL_MEAT = 10
# Disasters (the user's design, 2026-12-25; droughts a month from 2026-12-27), crevasses lasting a year, droughts a month,
# tremors a day. Each comes about once in its *_YEARS years by a draw of its own, apart from the world's (0: never by
# chance), or when asked for, where what is not given is drawn the same way. A drought, a month long (a twelfth of the
# year), parches dry land only: land within WATERED_REACH of the sea or a river, in any zone, grows and sprouts as ever.
# On dry land its share (10% to 90%, fixed at its start) of the grass that would grow does not, that share of the seeds
# that would sprout lie waiting for the rain, and that share of the plants wither, each at its own turn of the month. (A year without grass anywhere
# starved every world it came to.) A crevasse: the land splits along a wandering
# north-south line, 25% to 100% of the map's height (the sea stays sea); all on it are lost; none can cross it but
# flyers; it fills with water over a year and is then a river, crossed slowly (a step into it takes RIVER_SLOW steps of
# its pace), its banks watered land as the sea's are (WATERED_REACH). A tremor, a day long: every crevasse and river
# closes at once, and all in them are lost; and a share of the plants (10% to 90%, fixed at its start) are uprooted,
# each at its own turn of the day, falling as wood and fruit. As the C++ version's.
DROUGHT_YEARS = 20.0
CREVASSE_YEARS = 20.0
TREMOR_YEARS = 20.0
RIVER_SLOW = 2
_MASK = 0xFFFFFFFFFFFFFFFF


class _DisasterStream:
    """splitmix64, as the windfalls draw."""

    def __init__(self, state: int) -> None:
        self.state = state & _MASK

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
        return z ^ (z >> 31)

    def unit(self) -> float:
        return (self.next() >> 11) / 9007199254740992.0

    def below(self, n: int) -> int:
        return 0 if n <= 0 else self.next() % n


def _checked_share(share: float | None, draw: _DisasterStream, what: str) -> float:
    drawn = 0.1 + 0.8 * draw.unit()
    if share is None:
        return drawn
    if not 0.1 <= share <= 0.9:
        raise ValueError(f"{what}: share must be 0.1 to 0.9")
    return float(share)
TOLD_PILES = {"meat_pile_closeness": "meat", "fruit_pile_closeness": "fruit", "stone_pile_closeness": "stone",
              "bone_pile_closeness": "bone", "wood_pile_closeness": "wood"}


def _empty_units():
    return [[UNIT_STOP, -1, -1, -1] for _ in range(MAX_UNITS)]  # each: unit, call, its later two sounds


def scrambled(senses, seed: int):
    """What it heard, its content drawn anew, the same length. As the C++ version's."""
    out = np.array(senses, dtype=float, copy=True)
    order = list(range(CALL_COUNT))
    for at in range(CALL_COUNT - 1, 0, -1):
        other = min(at, int(whim(seed ^ (0x5C00 + at), 7) * (at + 1)))
        order[at], order[other] = order[other], order[at]
    heard_at = SENSES.index("heard_call_1")
    for call in range(CALL_COUNT):
        for part in range(4):
            out[heard_at + 4 * order[call] + part] = senses[heard_at + 4 * call + part]
    draw = 0
    for sense_of in (utterance_sense, utterance2_sense):
        for place in range(MAX_SOUNDS):
            sounded = any(senses[sense_of(place, sound)] != 0.0 for sound in range(CALL_COUNT))
            for sound in range(CALL_COUNT):
                out[sense_of(place, sound)] = 0.0
            if sounded:
                out[sense_of(place, int(whim(seed ^ (0x5C20 + draw), 7) * CALL_COUNT) % CALL_COUNT)] = 1.0
                draw += 1
    for place in range(MAX_UNITS):
        sounded = any(senses[heard_unit_sense(place, kind)] != 0.0 for kind in range(UNIT_KINDS))
        for kind in range(UNIT_KINDS):
            out[heard_unit_sense(place, kind)] = 0.0
        if sounded:
            out[heard_unit_sense(place, int(whim(seed ^ (0x5C40 + place), 7) * CALL_COUNT) % CALL_COUNT)] = 1.0
    out[MEANT_SENSE:MEANT_SENSE + 2] = 0.0
    out[NAMED_SENSE:NAMED_SENSE + 4] = 0.0
    out[MEANT_DEED_SENSE:MEANT_DEED_SENSE + len(ACTIONS)] = 0.0
    out[HEARD_WISH_SENSE:HEARD_WISH_SENSE + len(WISHES)] = 0.0
    return out


def reversed_units(senses, count: int):
    out = np.array(senses, dtype=float, copy=True)
    count = max(0, min(MAX_UNITS, count))
    for place in range(count):
        for kind in range(UNIT_KINDS):
            out[heard_unit_sense(place, kind)] = senses[heard_unit_sense(count - 1 - place, kind)]
    return out


def with_said(senses, units, count: int):
    out = np.array(senses, dtype=float, copy=True)
    out[said_sense(0, 0):said_sense(0, 0) + MAX_UNITS * UNIT_KINDS] = 0.0
    for place in range(min(count, MAX_UNITS)):
        unit = units[place][0]
        if UNIT_STOP < unit < UNIT_KINDS + 1:
            out[said_sense(place, unit - 1)] = 1.0
    return out
_DEAF_SENSES = None  # the senses of hearing, found once


GOAL_URGENCY_SENSE = SENSES.index("goal_urgency")
HEARD_CALL_SENSES = tuple(SENSES.index(f"heard_call_{sound}") for sound in range(1, CALL_COUNT + 1))


def word_key(call: int, sounds) -> int:
    """A call as one number (see WISH_WORDS): its first sound and the two after it; -1 for silence. As the C++ version's."""
    if call < FIRST_CALL:
        return -1
    key, stopped = call - FIRST_CALL, False
    for sound in list(sounds)[:2]:
        stopped = stopped or sound < 0
        key = key * 6 + (0 if stopped else sound + 1)
    return key


# Voices (the user's design): each species says the five sounds in its own voice, so the same sounds from another
# species are another word. A word is [call, sound, sound, thing, regard, uses] and, if heard in another species'
# voice, that species' number (as the C++ Species: grazer 1, omnivore 2, predator 3); it says every word in its own
# voice. A wish-word key heard from another species is the key plus WORD_KEYS times that number. As the C++ version's.
WORD_KEYS = 180
VOICE_NUMBER = {"grazer": 1, "omnivore": 2, "predator": 3}


def voice_of(word) -> int:
    """The voice a held word was heard in: -1 its holder's own species', else that species' number."""
    return word[6] if len(word) > 6 else -1


def heard_voice(hearer, speaker) -> int:
    """The voice a word heard from `speaker` is held in by `hearer`."""
    return -1 if speaker.species == hearer.species else VOICE_NUMBER.get(speaker.species, -1)


def heard_key(hearer, caller, key: int) -> int:
    """A wish-word key as `hearer` hears it from `caller`: in the caller's voice."""
    return key if key < 0 or caller.species == hearer.species else key + WORD_KEYS * VOICE_NUMBER.get(caller.species, 0)


def voiced(word: list, voice: int) -> list:
    """A word as held, with its voice if another species'."""
    return list(word[:6]) + ([voice] if voice >= 0 else [])


def learn_wish_word(agent, wish: int, key: int, rate: float) -> None:
    """Its word for the wish made the surer, or, if another call, weakened and replaced once gone; one call is one
    wish's word: held for another wish it is weakened there, and not taken while held there more surely. As the C++ version's."""
    if wish < 0 or wish >= len(agent.wish_word) or key < 0 or rate <= 0:
        return
    here = agent.wish_sure[wish] if agent.wish_word[wish] == key else 0.0
    outheld = False
    for other in range(len(agent.wish_word)):
        if other == wish or agent.wish_word[other] != key:
            continue
        outheld = outheld or agent.wish_sure[other] > here
        agent.wish_sure[other] -= rate
        if agent.wish_sure[other] <= 0:
            agent.wish_sure[other], agent.wish_word[other] = 0.0, -1
    if outheld:
        return
    if agent.wish_word[wish] == key:
        agent.wish_sure[wish] += rate * (1.0 - agent.wish_sure[wish])
    elif agent.wish_word[wish] < 0 or agent.wish_sure[wish] <= rate:
        agent.wish_word[wish], agent.wish_sure[wish] = key, rate
    else:
        agent.wish_sure[wish] -= rate


def deafened(senses):
    """Its senses with all it heard this turn taken out (see INFLUENCE_JOY). As the C++ version's."""
    global _DEAF_SENSES
    if _DEAF_SENSES is None:
        from tools.Brain import SENSES as _names
        heard = ("heard_call_", "heard_first_", "heard_second_", "heard_third_", "heard_fourth_", "heard_fifth_", "heard_sixth_", "voice_", "named", "heard_wish_")
        _DEAF_SENSES = [i for i, n in enumerate(_names) if n.startswith(heard) or n in ("caller_known", "caller_regard", "pointed", "pointed_closeness",
                                                                                          "addressed", "meant", "meant_closeness") or n.startswith("meant_") and n != "meant_closeness"]
    deaf = np.array(senses, dtype=float, copy=True)
    deaf[_DEAF_SENSES] = 0.0
    return deaf
_HELP_KINDS = {**{a: HELP_GAVE for a in ("give", "offer", "tutor", "feed_young")},
               **{a: HELP_DROPPED for a in ("drop_meat", "drop_fruit", "drop_stone", "drop_bone", "drop_wood")},
               **{a: HELP_DEFENDED for a in ("attack", "defend", "hunt", "shoot")},
               **{a: HELP_LED for a in ("go_north", "go_south", "go_east", "go_west", "walk_north", "walk_south", "walk_east", "walk_west", "revisit")}}
# Projects (see PROJECT_PULL in the C++ version): long aims about a site, a group, its kin, itself or a concept, learnt
# from its own life, held as one project, raised or lowered; leaders instruct by sign or word; CONFIDE shares a plan.
SITE_BUILT, SITE_ROADS, SITE_FIRES, SITE_STORES, SITE_KIND, GROUP_FOES, GROUP_OWN, GROUP_PEACE, KIN_FAMILY, SELF_GEAR, SELF_SKILLS, \
    SELF_STANDING, CONCEPT_CRAFT, CONCEPT_WORD, CONCEPT_CUSTOM = range(15)
PROJECT_AIMS = 15
TARGET_SITE, TARGET_GROUP, TARGET_KIN, TARGET_SELF, TARGET_CONCEPT = range(5)
AIM_TARGET = (0, 0, 0, 0, 0, 1, 1, 1, 2, 3, 3, 3, 4, 4, 4)
AIM_SCALE = (5, 10, 3, 10, 10, 50, 50, 1, 5, 4, 6, 10, 10, 10, 10)
PROJECT_REACH = 3
PROJECT_RATE = 0.05
PROJECT_EVERY = 24
PROJECT_MIN = 0.02
PROJECT_CONSISTENCY = 0.3  # how surely an aim moved its way with good felt, to be taken up
PROJECT_PROGRESS = 0.2
PROJECT_PATIENCE = 480
PROJECT_PULL = 0.4
PROJECT_RESOLVE = 2.0
PROJECT_INHERIT = 0.5
INSTRUCTED_PULL = 0.5
CONFIDE_SHARE = 0.5
CONFIDE_STEPS = 1  # one that takes up a plan confided takes up what moves its aim (see the C++ version)
GOSSIP = 0.5  # a share of the caller's regard for one it names, taken on by the hearer (see the C++ version)
CONFIDE_WORDS = 1  # confiding shares the words its plan and goal need (see the C++ version)
# Vendetta and challenges (see VENDETTA and CHALLENGE_GLORY in the C++ version). As the C++ version's.
ENEMIES = 4
VENDETTA = 1.0
VENDETTA_RATE = 0.05
VENDETTA_MEMORY = 1000
ENEMY_STRUCK, ENEMY_KIN_KILLED, ENEMY_GROUP_KILLED = 0.3, 1.0, 0.5
CHALLENGE_GLORY, CHALLENGE_LOSS, CHALLENGE_ESTEEM, CHALLENGE_SHAME = 1.0, 2.0, 1.0, 2.0
CHALLENGE_HUMBLED = 500
CHALLENGE_FIGHT = -2  # a fight's possession when it is a challenge
# The lexicon (the user's design): words settled by accord, a right guess or a corrected one, each with the thing it
# means and the regard for the one it was settled with; LEXICON_SIZE for each point of intellect and one more, the
# least used forgotten when full; changed only by a friend or family member regarded more (family at least
# LEXICON_FAMILY); spoken when pointing at its thing (LEXICON_SPEAK x sociability); sensed when heard; taken up by
# onlookers of its kind (LEXICON_WITNESS) and, LEXICON_INHERIT of each parent's, by the newborn. As the C++ version's.
LEXICON_SIZE = 4
LEXICON_SPEAK = 1.0
LEXICON_FAMILY = 0.5
LEXICON_WITNESS = 1.0
LEXICON_INHERIT = 0.5
# Heeding a word (the user's idea): nearer the thing a word heard means by the next turn, LEXICON_HEED; and LEXICON_ACT
# for each fitting way: nearer a thing its own life found good to near (or further from one found bad), learnt at
# LEXICON_WORTH_RATE, and doing what the speaker did. As the C++ version's.
LEXICON_HEED = 0.1
LEXICON_ACT = 0.2
LEXICON_WORTH_RATE = 0.05
# Blind breeding (see BLIND_BREEDING in the C++ version): none senses whether another is ready to breed; a try beside any
# willing adult of its kind comes to pass only if both are, else it is refused and the one asked thinks REFUSED_REGARD less
# of the asker.
BLIND_BREEDING = 1.0
REFUSED_REGARD = 0.5
# Cue desire (an experiment, off): hearing a sound, it wants the deed that has most often paid just after it (see the C++).
CUE_DESIRE = 0.0
CUE_KEEP = 0.9
CUE_BLIND = 0.0
# Sense of duty (the user's idea), hidden, 0..7: TRAIT_MAX times the mean of loyalty, kinship and sociability, times one
# less dominance. Told by family or one it regards well, the teller's deed is its duty to DUTY_SWAY times as likely (1
# chance, 0 shuns it), and its LEXICON_ACT for that deed is felt times 1 plus DUTY_FELT times its duty less 1. As the C++ version's.
DUTY_SWAY = 1.0
DUTY_FELT = 0.5
# Names (the user's design): words each for one animal, NAMES_SIZE for each point of intellect and one more, given by
# its mother at birth and settled by accord pointing at that one; the dead forgotten first. As the C++ version's.
NAMES_SIZE = 4
# Deed-words (the user's design): words each for a deed, DEEDS_SIZE for each point of intellect and one more; said
# pointing at itself, learnt by saying the word back while doing a guess. As the C++ version's.
DEEDS_SIZE = 4
# A second word (the user's design): a call may go on to a second word, chosen sound by sound by its brain; a call
# holding a name the hearer has for another is an order for that one. 1 for a single word. As the C++ version's.
CALL_WORDS = 2
MAP_BLIND = 0  # for experiments: 1 withholds the mental map senses and revisit
# Dialects (the user's design): words are shared within a species, but each lineage speaks with its own colour, its
# social background (the ring) heard in its voice. A word from one of its species whose ring differs from the hearer's
# by more than DIALECT_DIFFERENCE is the same word in another dialect: felt DIALECT_HEED as much, and a wish-word
# learnt from it learnt DIALECT_LEARN as fast. As the C++ version's.
DIALECT_DIFFERENCE = 0.1  # twice FACTION_WIDTH: a lineage apart
DIALECT_HEED = 0.7
DIALECT_LEARN = 0.5
# Trust in speakers (the user's design): each hearer keeps, for the last TRUST_SLOTS speakers whose wish-words it held,
# how often what they said was what it took them to mean, moving TRUST_RATE of the way, from 0.5 for a stranger; words
# from a speaker are felt 1 + TRUST_WEIGHT x (2 x trust - 1) as much. TRUST_WEIGHT 0 for none.
TRUST_SLOTS = 6
TRUST_RATE = 0.2
TRUST_WEIGHT = 0.5
# Kept word, misjudged fights, its own store and knowing what it does not know (the user's design): as the C++ version's
# PROMISE_TURNS, WORD_KEPT_RATE, FIGHT_DEFEAT, FIGHTS_WON_RATE, STASH_MEMORY and UNSURE_HEED.
PROMISE_TURNS = 10
WORD_KEPT_RATE = 0.1
FIGHT_DEFEAT = 1.0
FIGHTS_WON_RATE = 0.2
STASH_MEMORY = 2000
UNSURE_HEED = 1.0


def own_to_do(wish: int) -> bool:
    """A wish that is the wisher's own to do, so a word given (see PROMISE_TURNS)."""
    return wish in (WISH_FLEE, WISH_REST, WISH_EAT, WISH_TRADE, WISH_FIGHT, WISH_BUILD, WISH_ATTACK_THAT, WISH_DEFEND)


def other_dialect(hearer, speaker) -> bool:
    """Whether a speaker of the hearer's species speaks another dialect (see DIALECT_DIFFERENCE)."""
    return speaker.species == hearer.species and ring_difference(hearer.dna, speaker.dna) > DIALECT_DIFFERENCE


def trust_in(hearer, speaker: int) -> float:
    """The hearer's trust in a speaker, 0.5 for one it hasn't judged."""
    for slot, who in enumerate(hearer.trust_who):
        if who == speaker:
            return hearer.trust[slot]
    return 0.5


def judge_speaker(hearer, speaker: int, truthful: bool) -> None:
    """The hearer judges one's word true or false; a new one takes an empty slot, else the least judged's."""
    at = hearer.trust_who.index(speaker) if speaker in hearer.trust_who else -1
    if at < 0:
        at = 0
        for slot, who in enumerate(hearer.trust_who):
            if who < 0:
                at = slot
                break
            if hearer.trust_seen[slot] < hearer.trust_seen[at]:
                at = slot
        hearer.trust_seen = [seen // 2 for seen in hearer.trust_seen]  # so the long gone give way in time
        hearer.trust_who[at], hearer.trust[at], hearer.trust_seen[at] = speaker, 0.5, 0
    hearer.trust[at] += TRUST_RATE * ((1.0 if truthful else 0.0) - hearer.trust[at])
    hearer.trust_seen[at] = min(hearer.trust_seen[at] + 1, 1000000)


def word_weight(hearer, speaker) -> float:
    """How much a speaker's words are felt by a hearer: its dialect and the hearer's trust in it."""
    dialect = DIALECT_HEED if other_dialect(hearer, speaker) else 1.0
    return dialect * (1.0 + TRUST_WEIGHT * (2.0 * trust_in(hearer, speaker.identifier) - 1.0))


CALL_FATIGUE = 0.5  # stamina for each sound of a call, as listed fatigue (an action is ACTION_FATIGUE)
# Chatter (the user's design), as the C++ version's: see HOARSE, TUNE_OUT, ANNOYANCE and HUNTERS_HEAR there.
CHATTER_FADE = 0.8
HOARSE = 1.0
TUNE_OUT = 1.0
ANNOYANCE = 0.05
HUNTERS_HEAR = 1
# Initiative (the user's design), as the C++ version's: see BABBLE, BABBLE_AGE and ANSWERED_JOY there.
BABBLE = 0.3
BABBLE_AGE = 24
ANSWERED_JOY = 0.2
ANSWERS_A_TURN = 3


def attention(chatter: float) -> float:
    """How far a chatterer is heeded (see TUNE_OUT)."""
    return 1.0 / (1.0 + TUNE_OUT * chatter)
TUTOR_COST = 0.3  # hunger a lesson costs its tutor (once as dear as a call)
CALL_LENGTH = 3  # the most sounds a call may run to, 1 to 3 (Brain.py's MAX_SOUNDS)
# What a caller feels of what its call did to those of its kind who heard it: whether their next turn went better or
# worse than each expected, weighed by its care for each (kin wholly, a friend by its regard, any other a quarter), the
# mean, times its empathy and this, added to what the call teaches it, a turn late. 0 for none. As the C++ version's.
CALL_EMPATHY = 1.0
# Habit: each animal remembers its last CALL_HABITS calls with what it sensed; calling, it is pleased (CALL_HABIT times how
# far) when its call matches those it made where it sensed most alike (the HABIT_NEIGHBOURS nearest, by its own senses)
# more than its calls at large. Which call goes with what is never given. It teaches the call alone. As the C++ version's.
CALL_HABIT = 0.5
# Silence, rarely chosen by a caller, would never learn its worth: each call also teaches it what keeping quiet would have
# brought, at this share of the learning rate (the same turn, less the call's habit pleasure, without its hunger). 0 none.
SILENCE_LESSON = 1.0
# Baseline: what a call (or silence) is taught, as the C++ version's (see there): at 0 the whole turn, as any choice; at 1
# only the call's own part beyond keeping quiet (its pleasures, habit and empathy, less its cost; silence's nothing).
CALL_BASELINE = 1.0
# How loosely a brain picks among silence and calls, and each later sound.
CALL_TEMPERATURE = 0.1
# Foresight of the outside: each turn a brain learns, of one of the hunter, prey and meat in turn, how near it now senses
# it, from what it sensed the turn before (picturing nothing), at this times its foresight's learning rate. No reward is
# in it. 0 for none. As the C++ version's.
OUTSIDE_FORESIGHT = 10.0
# Speak as heard: each call also teaches its caller how much nearer its own foresight of the outside, hearing that call as
# one who heard it would (not seeing what it saw), comes to what it saw than on the mean of hearing nothing or any one
# sound, times this; and silence, taught beside each call, the same for hearing nothing, so calling in itself gains
# nothing. Which call means what is left to them. 0 for none. As the C++ version's.
# Echo, speak as heard with the odds held: as the C++ version's ECHO. 0 for none.
ECHO = 0.0  # 2 until 1.166: on the call bench it halved what calls tell in a cluttered world
# Intent: a caller's wishes, learnt at WISH_LEARNING of its learning rate from how its own turn went as its hearers did
# each deed; its intent the wish it valued most as it called, and its call taught INTENT times the share of its hearers
# who then did that. As the C++ version's. 0 for none.
INTENT = 1.0
WISH_LEARNING = 1.0
LISTEN_INTENT = 0.1
SOCIAL_SCALE = 1.0
LISTEN_INTENT_REGARD = 1.0
# Heeded (see HEEDED_JOY in the C++ version): a caller one of whose hearers did what it wished is pleased, by their social
# scale, its care for the hearer and how it values talk, for up to INFLUENCE_HEARERS a call; a wish to breed only when ready.
HEEDED_JOY = 0.1
WISHED_MATING_JOY = 1.0  # a wish to breed met and a mating within WOO_WINDOW: the caller's wish and sounds, the hearer's deed taught
BREED_WISH_READY = 1.0  # 1: coming nearer meets a wish to breed only when the one coming is ready itself
HEED_RESPECT = 2.0  # a respected caller's pull on each action's value multiplied by 1 + this times the respect
GOAL_YIELD = 0.5  # and its goal's urgency and desire felt this much less, times the respect
HEED_REGARD = 2.0  # its herd and those it knows respected wholly; regard (family full) lifts the pull by this times it
UNREADY_BREED_CALL = 0.25  # the pain of calling wishing to breed when it cannot
INSTINCT_INTELLECT = 2  # intellect this or less: calls by instinct when struck, panicked, starving or ready (-1 for none)
WISH_WORDS = 1.0  # wish-words (see WISH_WORDS in the C++ version)
WISH_HABIT = 0.03  # 0.05 till 1.207: habit-said words went empty
WISH_ADOPT = 0.3
WISH_SPEAK = 1.0
WISH_SENSE = 1.0  # ablation: heard_wish senses scaled by this; 0 cuts them
WISH_HABIT_KEEP = 1.0  # 1: habit only strengthens a held word, never gives one
WISH_FIT = 1.0  # chance a wish word is withheld when its deed does not fit the wish (see the C++ version)
WISH_THING = 1.0  # a wish word said while pointing at a thing it has a word for may take that word after it (see the C++ version)
WISH_WINDOW = 3
CALL_PRICE = 0.5  # each call taught this much less, and a regarding hearer that ignores it pained; as the C++ version's
# Pointing: as it calls, a caller points at one of the 21 outside things it foresees, by its Point outputs' odds; its
# hearers sense how close that thing is to them, not what it is; each Point output is taught, at POINTING of its learning
# rate, by how much less surprised by that thing its hearers then were, and the call UNDERSTOOD times it. As the C++
# version's. 0 for none.
POINTING = 1.0
UNDERSTOOD = 4.0
# Attention: a finger is seen in two steps. Hearing a call, or seeing one point though it heard none, it chooses by its
# brain's odds whether to attend to that one; only the turn after, attending, does it see that one's finger, the thing
# pointed at kept clear while all else outside is dimmed by ATTENTION. Whether to attend is taught, at ATTEND_LEARNING of
# its learning rate, by what came of its turn. As the C++ version's.
ATTENTION = 0.5
ATTEND_LEARNING = 1.0
# The curious lean to attend, the incurious to ignore; what an attending animal is shown is taught to its foresight once
# more (SHOWN_LEARNING), that and whether to attend the more the more willing it is to learn from another; and a caller
# that knows it is watched repeats its call and point (WATCHED_REPEAT). As the C++ version's.
ATTEND_CURIOSITY = 0.1
SHOWN_LEARNING = 1.0
WATCHED_REPEAT = 1.0
# One it knows (an acquaintance, a parent or its young) calling or pointing, it attends unbidden, untaught, with chance
# KNOWN_ATTEND times its sociability. As the C++ version's.
KNOWN_ATTEND = 1.0
ATTEND_REGARD = 0.5
ATTEND_FORCED = 2  # not an output: attended unbidden
# The arena, for experiments only: sense only the first ARENA_THINGS outside things in ARENA_ORDER (grass, plant, herd,
# then threat, then the rest); with chance ARENA_BLIND one that heard a call senses none that turn. As the C++ version's.
ARENA_THINGS = 0
ARENA_BLIND = 0.0
ARENA_PAYOFF = 0.0  # a blinded listener's surprise taught whole to the call it heard. As the C++ version's.
# Getting used to things: each outside thing sensed by how much nearer it is than it has lately been (a running mean moving
# HABITUATION_RATE each turn), weighed HABITUATION against its plain nearness. As the C++ version's.
HABITUATION = 0.8
HABITUATION_RATE = 0.1
# Harm after calling: struck within CALL_HARM_TURNS turns after it last called, its call is taught the harm, CALL_HARM
# below nothing, against what it sensed as it called (its last call habit). As the C++ version's.
CALL_HARM = 1.0
CALL_HARM_TURNS = 5
# Hushing: a young one that calls with a parent in sight is taught, of that call, how much its parent now prefers quiet
# to its best sound, PARENT_HUSH times, as a child's lesson. As the C++ version's.
PARENT_HUSH = 1.0
ARENA_ORDER = (4, 5, 7, 0, 1, 2, 3, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
SPEAK_AS_HEARD = 15.0
# Cues and cries (CUES 1): each animal links each action to one of the five sounds, its cue for it, at first by chance,
# and takes on another's, with chance CUE_COPY, when it hears and sees one of its kind call as it acts. Pain (struck
# this turn or last) and panic make it cry out, a sound inherited from its mother that drifts with chance CRY_DRIFT at
# birth, whatever its mind. Otherwise, by its intellect, it acts by instinct or by choice: the dullest always by
# instinct, the brightest always by choice. By instinct, it voices the cue of what it does with chance CUE_URGE, or
# keeps silent, its brain having no say; by choice, its brain picks its call, the cue's sound favoured by CUE_FAVOUR and
# by CUE_SOCIABILITY times its sociability less a half, so the sociable lean to voicing it and the solitary to not.
CUES = 0
CUE_URGE = 0.3
CUE_FAVOUR = 0.05
CUE_SOCIABILITY = 0.1
CUE_COPY = 0.1
CRY_DRIFT = 0.02
# Naming, the urge to tell (NAMING): with its herd near, an animal itches to tell when the world surprises it: when what
# it senses of the outside is far from what it foresaw last turn. No one tells it what it tells of. The itch builds by its
# greatest surprise and fades by NAMING_KEEP a turn, and lifts every sound alike over silence by NAMING x itch x its
# intelligence x (a half + its sociability). Speak as heard judges such a call by the things that surprised it, each
# weighed by how much. When one who heard it is then less surprised than it was, the caller is relieved: its call is
# taught NAMING_RELIEF more and the itch passes. 0 for none. As the C++ version's.
NAMING = 1.0
NAMING_KEEP = 0.8
NAMING_RELIEF = 1.0
# The alert: 1, a grazer seeing a hunter, or a hunter a fresh kill, may alert its herd to it; 0, only the five calls.
ALERTS = 0
# Copying a call: 1, a child or a reader of body language learns to make the call where it was itself, by its own senses;
# 0, where the caller was, by the caller's senses.
COPY_OWN_SENSES = 1
CALL_HABITS = 12
HABIT_NEIGHBOURS = 3
# A call that helps pays its caller, as the C++ version's (see there): one of its kind that heard it and then got away
# or, hungry, ate gives it joy (CALL_PAYOFF, three a turn at most) and thinks the better of it (HEEDED_REGARD).
CALL_PAYOFF, HEEDED_REGARD = 0.0, 0.0  # none by default: what a call earns is left to what it does
CALL_PAYOFFS_A_TURN = 3
COMMUNICATION_JOY = 0.5  # a call answered within a day by a deed good for both: each takes this share of its own gain
# Memory (Brain.py): how many choices back a lesson's error is carried to the memory gates that wrote what the brain
# read, 0 for none (what it keeps is then only what it was born to), up to MAX_MEMORY_STEPS; and how fast they learn,
# times the brain's learning rate.
MEMORY_STEPS = 1
MEMORY_LEARNING = 1.0
# The mental map: an animal remembers up to Map places of the MAP_PATCH-square patches it has been in (none at 0), the
# one it was last in longest ago forgotten for a new one; each visit moves what it remembers of a place in that season
# toward what it finds there by Map learning (the first sets it). Among places as good, it heeds the nearer, by
# MAP_NEARNESS a patch away. As the C++ version's.
MAP_PATCH = 8
MAP_PLACES = 16
MAP_LEARNING = 0.2
MAP_NEARNESS = 0.01
# Those it knows: an animal remembers up to Acquaintances others (none at 0) by what they did to it, the one it dealt
# with longest ago forgotten for a new one; each deed moves its regard for the doer toward the deed's worth by Regard
# learning (the first sets it): a blow -1, being fed or nursed as an infant 1, an alert it heeded or a mating a half.
# As the C++ version's.
ACQUAINTANCES = 8
REGARD_LEARNING = 0.3
# A child is held, by one that has not yet judged it by its own deeds, at INHERITED_REGARD of how that one holds its
# parents (those of the two it knows, averaged): their regard, and their reputation for danger and skill.
INHERITED_REGARD = 0.5
# Regard of REGARD_STRONG or more either way makes a friend or an enemy, each effect half plus a trait. As the C++ version's.
REGARD_STRONG = 0.5
# Factions: up to FACTIONS body colours, each moved by FACTION_SHARE of every deed; a stranger is taken at its colour's
# worth, within FACTION_WIDTH on the body ring. As the C++ version's.
FACTIONS, FACTION_SHARE, FACTION_WIDTH = 8, 0.25, 0.05
REGARD_COMFORT, GRUDGE_JOY, FRIEND_JOY = 0.5, 1.0, 1.0
EAVESDROP_SHARE = 0.1  # see _deed_seen: a friend's treatment of another, seen, colours the watcher's view of that other
WITNESS_SHARE = 0.25  # how much a deed only seen counts, a blow only if the victim is of the witness's species
# A deed of skill seen counts SKILL_WITNESS of its weight toward how skilled the doer is held, as the C++ version's.
SKILL_WITNESS = 1.0
# The diary: up to Diary entries (none at 0) of an animal's most vivid experiences, by how much came of them, fading by
# Diary fading each turn since; each turn it re-learns from one, in turn. As the C++ version's.
DIARY_ENTRIES = 8
DIARY_FADING = 0.999
BLOW_DEED, FEEDING_DEED, ALERT_DEED, MATING_DEED, TEACHING_DEED, CRAFT_DEED, FIRE_DEED = -1.0, 1.0, 0.5, 0.5, 1.0, 0.5, 0.5
# Shared moments: a fire enjoyed together, and a herd-mate defended. Each moves regard as a deed of these worths, at
# SHARED_BOND of a deed's weight between those who share it; the one defended takes its defender's deed at full weight.
HEARTH_DEED, DEFENCE_DEED = 1.0, 1.0
HEARTH_REACH = 2  # steps from a fire to share it
HEARTH_COMPANY = 6  # the most at one fire who bond, the first in the turn's order
SHARED_BOND = 0.2
FIRE_FEED_JOY = 1.0  # the satisfaction of feeding a fire, so it burns on


@dataclass
class Faction:
    """A colour it has a view of: the body word, how well it regards that kind, -1 to 1, and the turn of the last deed."""
    ring: int
    regard: float
    last: int
    danger: float = 0.0
    skill: float = 0.0


@dataclass
class Realm:
    """A colour group (see LAND_SIZE): its species, colour (the mean of its members' body words), members as of the
    last count, and the land squares it claims (kept from the lands, not saved)."""
    identifier: int
    species: str
    ring: int
    members: int = 0
    patches: list[int] = field(default_factory=list)


@dataclass
class Acquaintance:
    """One it knows: who, how well it regards them, -1 to 1, and the turn they last dealt with it."""
    identifier: int
    regard: float
    last: int
    danger: float = 0.0  # its reputation with this one, 0 to 1: a blow raises danger, any other deed lowers it
    skill: float = 0.0   # crafting, teaching and lighting a fire raise it
    garb: float = 0.0    # the regard its garb has won from this one
    liar: bool = False   # seen fleeing a fight in a garb, so its garb wins nothing more


@dataclass
class MapPlace:
    """A patch of the mental map: which (its column and row of patches), the turn it was last there, and, for each
    season, whether it has been there then and what it found: food (grass and plants for a grazer, prey, kills and
    carrion for a predator, either for an omnivore, by how close), danger (a hunter close, or a blow), and comfort (the
    weather's), 0..1."""
    column: int
    row: int
    last: int
    seen: list[bool] = field(default_factory=lambda: [False] * 4)
    food: list[float] = field(default_factory=lambda: [0.0] * 4)
    danger: list[float] = field(default_factory=lambda: [0.0] * 4)
    comfort: list[float] = field(default_factory=lambda: [0.0] * 4)
ADDRESS_LOUDNESS = 0.5  # a call said to one alone, as a call with a reach of one, from beside it
MAX_CALL_REACH = 45  # the farthest a call may carry: the largest caller's at the most Call reach
SIGHT_PER_TRAIT = 3  # each step of the sight trait lets an animal see this many cells further
PREDATOR_SIGHT = 3  # predators see prey this many cells further than they otherwise see, up to MAX_PREDATOR_SIGHT
MAX_PREDATOR_SIGHT = 3
HUNT_STEPS = 1      # and chase it this many more steps a turn
PRIMAL_FEAR = 1.0
PREDATOR_INTELLIGENCE = 2.0  # a predator's intellect counts this many times over in all it does, up to the full range
BRAIN_LAYER_COST = 0.05  # the share of its neurons a layer its genes add costs, the first layer in full
BRAIN_COST = 0.05  # an animal's hunger burns this much faster at the highest inborn intellect, in proportion below
PREDATOR_BRAIN_COST = 0.5  # the share of that brain cost a predator pays: meat affords a big brain
# Life history (evolving brains, step 2): a bigger inborn brain buys a longer, more teachable childhood and pays for it
# in slower breeding, each in proportion to inborn intellect, the brightest at the full amount, 0 turning it off.
BRAIN_CHILDHOOD = 2.0  # the brightest's infancy (nursed, herding, feeble, not yet breeding) lasts this much longer again
CHILD_PLASTICITY = 2.0  # an infant learns this much faster again at the brightest, a share of it at less
BRAIN_GESTATION = 0.25  # the brightest mother carries her young this much longer again
BRAIN_LITTER = 0.25  # and the brightest parents' litters are this share smaller
PREDATOR_FEAR = 0.5  # a predator feels this share of its fear's effects: dread, panic, keeping close to its herd
PREDATOR_LOOMS = 2   # sizing up a fight for primal fear, a predator counts as this many steps larger and stronger
PRIMAL_FEAR_PREDATORS = 0.0  # predators are never overcome
PRIMAL_FREEZE = 1.0
PANIC = (0.3, 1.0)     # chance a fully fearful animal breaks when struck, unhurt and near death;
                       # its current fear scales it, so the fearless never break
COWARDLY_OMNIVORES = 1  # 1: an omnivore struck always breaks and flees, whatever its fear; 0: it checks its morale
INFANT_THORNS = 0.25  # an infant pricked by a plant's thorns takes this share of what a grown animal would
THORN_FORCE = 15       # a plant's counterblow at full weapons and size, before the defender's toughness
THORN_SIZE_SHARE = 0.2  # share of that from the plant's size; the rest is its weapons, and strength counts for nothing
# For each territorial species: how many rivals it tolerates from the least to the most
# empathetic, and how strongly overcrowding moves it (its rivalry at most). Omnivores are less
# territorial, and their empathy counts for more. Who counts as a rival is _rival_weight's to say.
TERRITORY = {
    "predator": ((1, 5), 1.0),
    "omnivore": ((2, 10), 0.5),
}
PACK_RIVALRY = 0.0     # how much a predator's pack-mates count as rivals crowding its territory: its pack is no rival
TERRITORY_RAMP = 3     # each rival past that limit adds a third of the species' strength to rivalry
RIVAL_UNEASE = 0.3     # discomfort of a fully overcrowded territory, less for the tolerant
RIVALRY_WEAR = 0.5     # how much an overcrowded territory wears down a hunter's reluctance to kill its own species
RIVAL_KILL_JOY = 0.5   # relief at killing a predator in an overcrowded territory
HOSTILITY_IN_WANT = 1  # hostility to its own only while its home band holds too little food to breed (see the C++ version)
# Herding: an animal's herd instinct is the lower of its current empathy and patience, 0..1, and
# scales every effect below. Its herd-mates are animals of its species, and for predators its kind,
# that it would accept as mates (tolerance widens that).
HERD_SPREAD = 3        # how far from its herd's middle a fearless animal is content; the fearful want the middle
HERD_JOY = 0.15        # pleasure of being among three or more herd-mates
HERD_LONELINESS = 0.1  # unease at having no herd-mate in range
SOLITARY_OMNIVORES = 1  # 1: omnivores live alone, in neither herd nor pack; 0: they herd with their own kind


def solitary(species: str) -> bool:
    """Whether a species lives alone, with no herd or pack: plants, and omnivores while SOLITARY_OMNIVORES."""
    return species == "plant" or (species == "omnivore" and bool(SOLITARY_OMNIVORES))
HERD_SAFETY = 0.6      # how much three herd-mates close by calm fear and steady morale
HERD_DEFEND_JOY = 0.5  # pleasure of striking back at whatever struck a herd-mate alongside
PACK_BONUS = 0.5       # extra force of a blow at prey for each herd-mate also alongside, up to PACK_MATES
PACK_MATES = 3
# Pack tactics: an animal senses how many of its pack are already beside the one it would strike, prey it would strike
# or is after, else its opponent in a fight, else a rival it would take from (prey flanked), and any blow struck
# alongside one is a pleasure (JOINED_HUNT_JOY, times a half and its herd instinct), as it is harder (PACK_BONUS).
JOINED_HUNT_JOY = 0.5
# Predators whose ring colours differ by no more than this are one kind: they hunt together, and breed
# together as readily as other animals do with this much less difference.
KIND_DIFFERENCE = 0.25
# Breeding responsibly: before breeding, an animal weighs the food it eats within FORAGE_RADIUS
# against the mouths that share it, itself included. Below FOOD_NEEDED meals a mouth it doesn't
# breed; between that and twice that, its litter shrinks in proportion.
FORAGE_RADIUS = 6
FOOD_NEEDED = 0.0  # 0: no limit, and litters don't follow food
UPROOT_SORROW = 0.5  # a grazer's sorrow at tearing into a plant, times a half plus its empathy
UPROOT_FOOD = 3.0  # a starving grazer uproots a plant only with fewer meals a mouth than this about it
BREED_COOLDOWN = 1.0  # grazers' and omnivores' share of the usual rest after breeding, 20 turns for the least fertile to 5 for the most
PREDATOR_BREED_COOLDOWN = 0.5  # the same for predators: a short rest
PREDATOR_FOOD_NEEDED = 0.0  # the same for predators: none, so the food about them never stops them breeding
# Plants each grazer needs in its home band, the climate band of its home temperature nearest it, shared
# among the grazers at home there, to breed; between this and twice this its litter shrinks. 0: no limit.
PLANTS_PER_GRAZER = 0.1
# The same for predators: the prey in its home band (the grazers and omnivores there, what it lives on), shared among
# the predators at home there. Below this a predator doesn't breed; between this and twice this its litter shrinks.
PREY_PER_PREDATOR = 2.0
PLANT_MEALS = 2.0      # meals a plant is worth to a full-efficiency browser
PREY_MEALS = 10.0      # meals a prey animal is worth: meat fills about ten times what grass does
SHARED_DIET = 0.5      # how much an animal of another species eating some of the same food counts as a mouth
# Prey switching: a hunter goes after a kind of prey only while it makes up at least SWITCH_SHARE
# of the food it weighs within FORAGE_RADIUS (for omnivores, grazers against plants; for predators,
# grazers against omnivores), so a scarce prey is left alone to recover.
SWITCH_SHARE = 0.5
OMNIVORE_PREDATOR_FOOD = 0  # an omnivore hunts predators only while no more of its other food (grazers, plants and
                            # grassy cells) is within FORAGE_RADIUS; a predator's infant with a grown one of its kind
                            # within NURSING_REACH is guarded, and no prey to anyone
STRIKE_EFFORT = 0.2    # food burned for each point of damage a blow deals
STRIKE_FORCE = 3.5     # scales every blow: the best-armed, mightiest predator kills the largest, best-armoured grazer in three
GRAZER_DEFENCE_WEAPONS = 0.5    # share of its weapons a grazer brings to defence: striking back, and its spines
OMNIVORE_DEFENCE_WEAPONS = 0.75  # the same for an omnivore; a predator defends with all of its weapons
PREDATOR_WEAPONS = 3.0  # a predator's natural weapons count this many times over, striking and stinging;
# an omnivore's three quarters of that and a grazer's half
GRAZER_DEFENCE_STRENGTH = 5  # a grazer can strike back only with strength above this
# A grazer may attack any animal within reach it holds a foe, at GRAZER_FORCE of the base force of a blow (before
# weapons, gear and other bonuses), and gains no meal by it.
GRAZER_FORCE = 0.5
FEAST_JOY = 1.5        # a predator's pleasure in feasting on a fresh kill
SATED_JOY = 1.0        # pleasure in hunger relieved by eating, hunting, feasting or scavenging, per its full range
ATTACK_JOY = 0.1       # a predator's pleasure in a blow it lives through
KILL_MEAL = 185                # hunger a kill sates, plus up to KILL_MEAL_FOR_SIZE for the largest prey
KILL_MEAL_FOR_SIZE = 200  # meat is about ten times as filling as grass, and five times plants
CARRION_MEAT = 30      # meat a well-fed corpse leaves, plus up to CARRION_MEAT_FOR_SIZE for the largest;
CARRION_MEAT_FOR_SIZE = 50  # a hungrier body leaves less, and a starved one nothing
GRAZER_SPEED = 1.5     # grazers move this many times as far a step, rounded half up
# Separate niches: grazers are the specialists, getting more from grass and plants than anyone;
# omnivores live on meat, getting only three quarters of the food in plants and half of grass.
GRAZING = {"grazer": 1.25, "omnivore": 0.5}   # share of the food in grass each species gets
BROWSING = {"grazer": 1.25, "omnivore": 0.75}  # share of the food in plants
FLEE_RANGE = 3         # a hunter is only worth fleeing within this many steps, unless the herd raised the alarm
HERD_VIGILANCE = 0.5   # how far three herd-mates close by, at full herd instinct, shrink that range
GRASS_OUTLOOK = 450    # judging grass before breeding, an animal counts what will regrow in this many turns
STANDING_GRASS = 0.25  # and this share of the grass standing now
GRASS_MEAL = 18        # hunger a tuft of grass sates: about a tenth of a middle-sized kill
# A plant is eaten in portions, a bite each: every bite sates PLANT_MEAL hunger (and PLANT_MEAL_FOR_SIZE more for the
# largest, none by default) and takes PLANT_BITE of its health, so a plant's food is in proportion to its size.
PLANT_MEAL = 70
WOOD_LASTS = 10.0  # times as long as a pile of food a pile of wood or bone lasts
# What an animal may wield and wear: a tool of bone or wood breaks after GEAR_USES, a stone axe never; a stone carried
# and nothing else wielded strikes STONE_FORCE times as hard, an axe or club WEAPON_FORCE. A bone axe or club can't go
# with armour. Armour counts as at least ARMOUR_LEAST of the trait's points, doubled.
NO_WEAPON, BONE_AXE, CLUB, STONE_AXE = 0, 1, 2, 3
NO_ARMOUR, BONE_ARMOUR, WOOD_ARMOUR = 0, 1, 2
GEAR_KINDS = ("bone_axe", "club", "stone_axe", "bone_armour", "wood_armour", "bow")  # the bow last, carried apart from the rest
GEAR_USES = 7
FIRE_TURNS = 24  # a day, and another for each wood fed to it; a club lights one, a fire cooks what is carried, and cooked food never spoils
FIRE_PANIC = 0.25  # the chance an animal panics, seeing a fire not its own or its herd's
FIRE_JOY = 2.0  # the sense of accomplishment in lighting a fire
FIRE_COMFORT = 0.3  # the comfort of seeing a fire that is its own or its herd's, as an unfamiliar one frightens
COOKED_FOOD = 2.0  # times as nourishing as raw
CARRIED_SPOIL = 0.02  # the chance each turn a raw portion carried goes off; cooked food keeps
# The taste for cooked food: each cooked portion eaten adds a third to its taste for it (cooked_known, 0 to 1), and is a
# delight (COOKED_JOY, times a half and the taste). Once it knows that taste, a raw portion, from a pile or carried, is
# a letdown (RAW_DISTASTE times the taste), and cooking a pleasure (COOK_JOY, times a half and the taste). Cooked food,
# and a fire cooked on within the day, are smelt SMELL_REACH times as far as it sees; cooked food smelt is food sought,
# and in sight it is taken before raw.
COOKED_TASTE = 1.0 / 3
COOKED_JOY, RAW_DISTASTE, COOK_JOY, SMELL_REACH = 1.0, 0.5, 1.0, 3.0
# A sense of taste, inborn: a cooked portion is tasty (TASTE_JOY, times its appetite), a raw portion, from a pile or
# carried, as much the opposite, over and above the taste it learns.
TASTE_JOY = 1.0
# Gluttony, 0..1: a half, plus half its appetite, less half its kinship. A meal eaten while less than GLUTTONY_HUNGER
# hungry is an unease of GLUTTONY_UNEASE times what it lacks of gluttony, fading from the whole of it when it is not
# hungry at all to none at GLUTTONY_HUNGER: none to the wholly gluttonous.
GLUTTONY_UNEASE = 1.0
GLUTTONY_HUNGER = 50.0
SITE_TURNS = 100  # an unfinished shelter left this long falls in, leaving its stone and wood in piles
SHELTER_UNITS = 7  # of stone or wood, any mix, to finish a shelter; until then each takes a space of the square
FIRE_REACH = 2  # squares off, a fire shelters an animal from the cold
# A craft must first be discovered, the more likely each turn the cleverer the animal holding its materials, and then
# made to work: the chance rises with each try to certainty at CRAFT_TRIES, the sooner the cleverer. A failure spends
# nothing, and is a small thrill of discovery to the curious.
CRAFTS = ("make_bone_axe", "make_bone_armour", "make_club", "make_wood_armour", "make_stone_axe", "make_bow", "make_wagon")
# Crafting at hand: a craft takes its materials from the pack first, then the work begun on its square, then piles on
# its square and those beside it, then the packs of friends within a step, each of whom shares in the making (a try
# at the craft, if it knows it, and the sharing's joy or unease, SHARE_JOY times its generosity by its share). One who
# knows a bow or a wagon but lacks a part or the tool puts what it carries of one into work on its square (BUILD_THRILL
# by its share of the parts, times curiosity), for any who knows the craft to finish; work left SITE_TURNS untouched
# falls apart, its stone, bone and wood in piles there, its hide lost. What each craft needs, as CRAFTS run (stone,
# bone, wood, hide); a stone axe, a stone and a bone or wood.
CRAFT_NEEDS = ((0, 1, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 2, 1), (2, 0, 3, 0))
AT_HAND = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))  # its square, then those beside it
DISCOVERY_CHANCE = 0.0005  # rare: a find is news, and a taught recipe spreads it
DISCOVERY_JOY = 5.0  # the joy of first discovering a craft (times curiosity), so its finder comes to prize the materials
CRAFT_TRIES = 10
CRAFT_THRILL = 1.0
CRAFT_JOY = 1.0  # a craft that works: a weapon's in full, armour's in half (half plus curiosity)
TOOL_JOY = 2.0  # the harm a weapon added to a blow, as a share of its victim's health
ARMOUR_JOY = 2.0  # the harm its armour took off a blow, as a share of its health
GEAR_EASE = 0.15  # the ease, each turn, of a weapon or bow in hand, and as much again of armour worn
GEAR_COURAGE = 0.25  # the share of fear's effects a weapon or bow in hand takes off, and as much again armour worn

def _tool_worth(kind: int) -> float:
    return 1.0 if kind == STONE_AXE else 0.5 if kind else 0.0


def _tools_worth(agent) -> float:
    """In hand and carried."""
    return _tool_worth(agent.weapon) + sum(_tool_worth(tool[0]) for tool in agent.spare_tools)


def _hides_worth(agent) -> float:
    """Worn and carried."""
    return agent.hide / 3 + sum(hide[0] / 3 for hide in agent.spare_hides)


DON_JOY = 0.25  # gaining a weapon or bow is TOOL_JOY times this a joy, and armour ARMOUR_JOY times this; dropping one as much a loss
GEAR_DESIRE = 0.05  # desire for a kind of gear stirred by seeing it pay off, up to 1; envy counts that gear 1 + desire times
DESIRE_FADE = 0.999  # the share of a desire for gear kept each turn, so it fades without fresh sights
WEAPON_DESIRE, ARMOUR_DESIRE, BOW_DESIRE = 0, 1, 2
# A wagon: made of WAGON_STONE stones and WAGON_WOOD wood with an axe, kept; hitched, it follows its hitcher, holds
# SHELTER_UNITS more of its load, shelters it as a shelter does, and makes each step WAGON_DRAG more tiring.
WAGON_STONE, WAGON_WOOD = 2, 3
WAGON_DRAG = 0.5
READY_JOY = 0.3  # for each part of a set it holds for what it knows how to make (half plus mostly patience)
BUILD_THRILL = 1.0  # each stage of a shelter, k of SHELTER_UNITS, thrills BUILD_THRILL * k / SHELTER_UNITS; finishing it, twice BUILD_THRILL (times curiosity, plus SHELTER_LONGING times its shelter memory)
# A finished shelter keeps the weather off whoever stands in it, hot or cold. Resting inside is a comfort
# (SHELTER_COMFORT, half standing in one), and each turn of it is remembered, to a full memory after a day, so that
# one who has known a shelter longs to build one (SHELTER_LONGING). Whatever keeps the weather off, a shelter, a
# fire, or an infant's parent close by, is felt as relief, by as much unease as it spares (PROTECTION_JOY).
SHELTER_COMFORT = 0.3
SHELTER_LONGING = 1.0
# Roads, as the C++ version's: one with a stone axe lays a section of road on its square in ROAD_TURNS turns of hard work
# (ROAD_FATIGUE each), clearing it of grass, plants and worked land. Each turn thrills as building does (ROAD_THRILL),
# a section joining two shelters by road more (ROAD_LINK_JOY). A step from a road square costs ROAD_EASE of one, is
# remembered to a full memory after a day of them, and pleases the more (ROAD_JOY), as laying more does (ROAD_LONGING).
ROAD_TURNS = 3
ROAD_STONES = 2  # carried stones a section needs to be worked on, laid into it when it is finished
ROAD_FATIGUE = 60.0
ROAD_THRILL = 1.0
ROAD_LINK_JOY = 3.0
ROAD_EASE = 0.5
ROAD_JOY = 0.3
ROAD_LONGING = 1.0
PROTECTION_JOY = 1.0
# Leadership, as the C++ version's. One it holds skilled close by is a comfort (SKILL_COMFORT, more if curious), and a
# craft seen done by one of its kind it holds no foe may be learnt from the watching (WATCH_LEARNING). A student within
# ELDER_REACH steps of the elder who taught it is glad of it (ELDER_COMFORT, more if trusting). With danger in sight, a
# friend or one it holds skilled within FOLLOW_REACH steps spares it FOLLOW_SAFETY of its dread, felt as relief.
SKILL_HELD = 0.5  # the skill at which another is held skilled
SKILL_COMFORT = 0.5
WATCH_LEARNING = 0.25
# A child that hears its parent call learns, at this share of its own learning, to make that call where the parent
# made it, and, hearing it, what the parent then did; 0, not at all.
CHILD_CALL_LEARNING = 1.0
# Body language: one that sees the caller of its kind it hears may read what it meant, a chance of BODY_LANGUAGE for
# each point of its intellect (none at 0): it learns, as a child its parent's call, to make that call where the caller
# made it and, hearing it, what the caller then did. Unseen, or not read, a call is only what its own turns teach it.
BODY_LANGUAGE = 0.6
ELDER_COMFORT = 0.5
ELDER_REACH = 3
FOLLOW_SAFETY = 0.5
FOLLOW_REACH = 2
# Agriculture: raw fruit eaten leaves a seed, eaten or planted in worked land; digging works only the medium zone. As the C++ version's.
SEED_FOOD, PLANTING_JOY = 0.1, 1.0
# Harvest: a fruit picked from a plant without uprooting it is a small gladness (HARVEST_JOY), and its picker, seeing
# the plant bear fruit again, is glad of it (REGROWTH_JOY for each fruit it bears), once for the last picking of it.
HARVEST_JOY, REGROWTH_JOY = 0.1, 0.5
# Farming: a plant on worked land bears ARABLE_FRUIT times as much fruit each morning, and, the land fed bone,
# FERTILIZED_FRUIT times that again, the bone spent on it.
ARABLE_FRUIT, FERTILIZED_FRUIT = 2, 2
# Worked land no one tends (digs, sows, feeds bone or picks fruit on) for FALLOW_YEARS goes wild, its bone with it; 0, never.
FALLOW_YEARS = 1.0
# Bone crushed, as the C++ version's: with a stone carried, a club or a stone axe, a bone it carries or one from a pile on
# its square; a scavenger eats its marrow, a portion of meat as from a pile, or, on worked land, it is fed to the soil,
# which sprouts the next seed there in half PLANT_GESTATION, a pleasure as planting is (FERTILIZING_JOY, times curiosity).
# Each marrow meal edges a grazer MARROW_LEAN toward meat; at the full of it, it gives in: an omnivore, in its genes
# too, so its young are born omnivores.
FERTILIZING_JOY, MARROW_LEAN = 1.0, 0.05
# Cooked food (the user's rules): a grazer eating cooked meat, or a predator cooked fruit, leans toward omnivore as a
# grazer does from marrow, COOKED_LEAN as much a meal. A predator cannot eat raw fruit, but cooked it feeds it
# PREDATOR_COOKED_FRUIT of what it feeds an omnivore. As the C++ version's.
COOKED_LEAN = 0.5
PREDATOR_COOKED_FRUIT = 0.5
# Clothing, as the C++ version's: with a bone or stone axe, one skins a fresh body for the better of its own hide and any it
# wore, if better than its own (SKINNING_JOY). A hide keeps out HIDE_WARMTH steps of cold and adds HIDE_ARMOUR_SHARE of its
# body's armour. An omnivore's hide is a warrior's garb, a predator's a mark of prestige: each turn all who see it move
# their regard toward WARRIOR_GARB or PRESTIGE_GARB at GARB_REGARD of a deed's weight; a wearer seen fleeing a fight
# loses what its garb won, and LIE_DISREGARD times as much again. The moody or dominant (above ENVY_LEVEL) envy better
# possessions: uneasy at them (ENVY_UNEASE), glad of gaining better (ENVY_JOY), and drawn to the best-provided mate.
SKINNING_JOY, HIDE_WARMTH, HIDE_ARMOUR_SHARE = 1.0, 1.0, 0.5
WARRIOR_GARB, PRESTIGE_GARB, GARB_REGARD, LIE_DISREGARD = 0.5, 1.0, 0.05, 1.0
ENVY_LEVEL, ENVY_UNEASE, ENVY_JOY = 0.75, 0.5, 1.0  # the levels are shares of its kind, ranked each turn
# The raw gear test (see the C++ version's /probe/gear_compare): 0 envy, as ever; 1 raw, no envy sensed or felt, one beside
# it with anything to claim from, and the bare facts sensed (its own weapon and armour, the claimed-from's weapon, armour
# and hide), any comparing left to its brain; 2 neither, no envy and no facts.
GEAR_SENSE = 0
# Foes, victory, cowardice, gifts and theft, as the C++ version's (see there). A fight over a possession lasts until one
# flees or falls to half its health; those who see it hold the taker a foe meanwhile, or a friend if its victim is theirs.
FOE_LEVEL, VICTORY_REGARD, FOE_DEFEAT_REGARD, COWARD_DISREGARD = 0.5, 0.3, 0.3, 0.3
# Cultures: what each species esteems, seen done by one of its own kind, over and above the deed's own worth, by
# CULTURE_REGARD, twice it from family (parent, child or sibling) and, for a predator, from its pack. Predators esteem
# victories; omnivores, crafting and building (shelters and roads); grazers, sowing and fruit picked from a plant
# without uprooting it.
CULTURE_REGARD = 0.3
CULTURES = {"predator": "victory", "omnivore": "craft", "grazer": "sowing"}
GIVE_LEVEL, GIVE_JOY, TAKE_LEVEL, THEFT_DISREGARD = 0.75, 0.5, 0.75, 0.5
# Offers, as the C++ version's (see there): any animal may offer one beside it, not a foe, a good of its own (a hide,
# weapon or armour, or a portion of carried meat or fruit) for one of the other's, each judging the deal's worth,
# misjudged by up to TRADE_MISJUDGE times one less its intelligence, and choosing through a misjudgement of its own
# of each kind of good, the same each time (trade_bias). Accepted, each side that truly gained takes it as a kindness
# (TRADE_REGARD) and a joy (TRADE_JOY), and one that truly lost as a wrong; an offer from one its owner thinks ill of
# seems the worse (TRADE_WARINESS). A refusal is nothing.
TRADE_MISJUDGE, TRADE_REGARD, TRADE_JOY, TRADE_WARINESS = 0.2, 0.5, 0.5, 0.5


def trade_bias(identifier: int, good: int) -> float:
    """An animal's own misjudgement of a kind of good, -1 to 1, the same every time: a hash of the two."""
    value = ((identifier * 2654435761) & 0xFFFFFFFF) ^ (((good + 1) * 2246822519) & 0xFFFFFFFF)
    value ^= value >> 15
    value = (value * 2654435761) & 0xFFFFFFFF
    value ^= value >> 13
    return value / 4294967295.0 * 2.0 - 1.0
# Leaders, as the C++ version's (see there): recognised at each count by LEADER_FOLLOWERS or more of its colour group
# holding it their standout, kept until fewer than half as many do. Its followers yield to its demands, judge its
# offers the kinder (LEADER_DEFERENCE), rally in its sight (LEADER_RALLY) and defend it; it is glad of them
# (LEADER_JOY), courted first, and a joy to breed with (LEADER_ALLURE). LEADER_FOLLOWERS 0 for no leaders.
LEADER_FOLLOWERS = 5
# Ambition and welcome, as the C++ version's (see there): drawn to stay in a disliked group's land and uneasy in a
# liked one's (LAND_AMBITION) unless welcome; a group whose members think well enough of a colour group, on average
# (WELCOME_LEVEL), welcomes it as guests who neither trespass nor contest its land.
LAND_AMBITION, WELCOME_LEVEL = 0.1, 0.5
LEADER_DEFERENCE, LEADER_RALLY, LEADER_JOY, LEADER_ALLURE = 0.5, 0.5, 0.3, 0.5
# Ranks: a leader no leader follows is a chief; one a leader of rank r follows is of rank r + 1, up to MAX_RANK. Each rank
# above chief makes its leader's bonuses RANK_BONUS the stronger, and each who sees a titled leader and holds it no foe
# esteems it TITLE_REGARD times its rank the more, each turn. As the C++ version.
KING_RANK, EMPEROR_RANK = 6, 7
MAX_RANK = EMPEROR_RANK
TITLES = ("none", "chief", "lord", "baron", "count", "duke", "king", "emperor")
RANK_BONUS, TITLE_REGARD = 0.25, 0.01
MEAT_GOOD, FRUIT_GOOD, WAGON_GOOD, GOODS = 4, 5, 6, 7  # what may be offered: the possessions, then food, then a wagon
# Marks of the victor, as the C++ version's: defeating an omnivore earns the mark of the warrior, a predator the mark of
# prestige, kept for life; each turn all who see it and don't hold it a foe move their regard toward WARRIOR_MARK or
# PRESTIGE_MARK at MARK_REGARD of a deed's weight, and a foe holds it the more dangerous and dreads it (MARK_DREAD).
NO_MARK, WARRIOR_MARK_KIND, PRESTIGE_MARK_KIND = 0, 1, 2
WARRIOR_MARK, PRESTIGE_MARK, MARK_REGARD, MARK_DREAD = 0.5, 1.0, 0.05, 0.3
# Lands, as the C++ version's (see there): colour groups of LAND_SIZE or more claim the squares of LAND_PATCH cells they
# stand in, counted every LAND_TURNS turns; in its own land an animal heals, defends and herds better, rallies, and is at
# ease; trespassers are thought the worse of, the more each turn; two claimants make war.
LAND_PATCH, LAND_SIZE, LAND_HOLD, LAND_MEMORY, LAND_TURNS, WAR_KILLS = 8, 12, 3, 5, 24, 3
LAND_HEALING, LAND_DEFENCE, LAND_HERD, LAND_COMFORT, TRESPASS_REGARD = 1.0, 0.25, 0.5, 0.1, 0.02
TRESPASS_GROWTH, LAND_RALLY, WAR_ENMITY, WAR_MORALE, WAR_NERVE = 0.25, 0.75, 0.1, 0.1, 0.25
WAR_FADE = 0.1
# Standing, as the C++ version's: no one is made a leader. An animal is glad of how many about it hold it a friend
# (STANDING_JOY), and at ease near its standout, the member of its own group in sight it esteems most (FOLLOW_COMFORT).
STANDING_JOY, FOLLOW_COMFORT = 0.2, 0.2
HIDE_POSSESSION, WEAPON_POSSESSION, ARMOUR_POSSESSION, BOW_POSSESSION = 0, 1, 2, 3
DIG_CHANCE = 0.1  # that a dig finds a stone
WEAPON_FORCE, STONE_FORCE, ARMOUR_FORCE = 2.0, 1.5, 2.0
# Archery, as the C++ version's (see there): a bow of BOW_WOOD wood and the worn hide, with a stone axe kept, carried apart,
# shooting BOW_USES times as far as the archer sees, as hard as a carried stone; practice on plants harms nothing; every
# shot teaches (ARCHERY_LEARNING); a hit pleases (ARCHERY_JOY) and wins the respect of all who see it (ARCHERY_REGARD).
BOW_WOOD, BOW_USES = 2, 20
# Arrows: one who knows the bow makes a bow's worth of arrows from a wood at hand (see _at_hand), for its own bow not yet
# full, else for the bow of one beside it it holds no foe: the bow shoots BOW_USES times again; a bow whose arrows
# are spent is kept, empty, for more. It is a craft (CRAFT_JOY) and a step toward mastering the bow; one given arrows
# thinks the better of their maker, as of a gift.
ARCHERY_JOY, ARCHERY_REGARD, ARCHERY_LEARNING = 1.0, 0.1, 0.05
ARCHERY_LEAST = 0.2  # the chance of a hit at the archer's feet, unsteady and unskilled
ARMOUR_LEAST = 2
STONE_SCATTER_PER = 100  # one stone to this many squares, scattered once in a world's life
# An animal may carry food off rather than eat it, up to its size + 1 portions, and drop it in a pile any may take
# from or eat from. Eaten from a pile, a portion sates this much hunger, by the eater's gut: a middle-sized feast of
# meat (times its digestion) and a bite of a plant's fruit (times its share of the food in plants).
MEAT_PORTION = 855
FRUIT_PORTION = 70
PILE_LASTS = 3.0  # times as long as a corpse a pile lasts, since food was last dropped on it
PLANT_MEAL_FOR_SIZE = 0
PLANT_BITE = 15        # health a plant loses to each bite
PLANT_REGROWTH = 0.02  # share of its health pool a plant regrows each turn
PLANT_RECOVERY = 24    # turns after it is uprooted from before a plant can be torn into again: a day
# Fruit: a plant holds a fruit for each PLANT_BITE of its health pool (at least one). Picking or browsing one leaves the
# plant unhurt; it may be picked while it has any, and from the morning after it is no longer full it grows one back
# each morning, until full.
# A desperate grazer, starving with food scarce about it, may uproot a plant beside it: it eats this
# many times a bite's meal, and tears this much of the plant's health away, recovering or not.
UPROOT_HUNGER = 80     # starving: hunger at least this
UPROOT_MEALS = 0.5     # share of a feast on a body of the plant's size an uprooting grazer eats
UPROOT_BITE = 45
SEED_CHANCE = (0.03, 0.10)  # a well-fed plant's chance each turn of seeding, from least to most fertile
SEED_COST = 20         # hunger seeding costs a plant
SEED_HUNGER = 40       # a plant hungrier than this doesn't seed
SEEDLING_HUNGER = 50
SEED_REACH = 5         # how far, in cells, a seed may land from its plant
LIGHT_RADIUS = 3       # plants compete for light with the plants within this many cells
LIGHT_LIMIT = 3        # each such plant cuts a plant's chance of seeding by this share, to none at this many
PLANT_CROWDING = 3     # a seed doesn't take where more than this many plants grow within two cells
TEMPERAMENT_RELAPSE = 0.0005  # share of the gap back to the inborn value closed each turn
# Climate. The map is banded into zones across its height: ARCTIC_SHARE at the top and at the
# bottom is arctic, cold; a strip of EQUATOR_SHARE across the middle is the equator, hot; the rest
# is temperate, medium. Every YEAR_LENGTH turns is a year, starting mild. Through its second quarter
# the north, from the top down to and through the equator, is a step colder; through its fourth the
# south, from the bottom up to and through the equator, is; but the arctic's outermost POLAR_SHARE, the polar caps,
# is very cold all year, and a strip of WINTER_EQUATOR_SHARE at the equator's end away from the winter stays hot
# through it (the south end in the north's winter, the north end in the south's), the hot equator narrowing from its winter side. Every Bitzkey has a home temperature,
# and may tolerate heat or cold, suffering HARDINESS of its penalties, and FRAILTY of the other's; plants tolerate nothing, and a plant
# spawned at the start is at home in its zone's usual temperature.
# Days: every DAY_LENGTH turns is a day, and a new world's year is 360 of them. Night covers half the map, its
# columns from the top to the bottom, and moves west round it once a day. With SLEEP, an animal rests through its
# night, the dark for the diurnal and the light for the nocturnal (see the activity gene): it may only rest, but for
# fleeing a hunter or striking back at what struck it, startled awake, and a flyer over the sea, which can't rest.
DAY_LENGTH = 24  # a turn is an hour
FORESIGHT_DAY = 8  # the day the Mind rules' discounts and trace decays are set for (see Simulation._discount)
SLEEP = 1
SHELTER_REACH = 2  # an infant within this many squares of a living parent is sheltered: the climate's extra hunger and harm pass it by
DAYS_IN_YEAR = 360
DEFAULT_YEAR_LENGTH = 24 * DAYS_IN_YEAR  # a new world's, unless its settings say otherwise
YEAR_LENGTH = DEFAULT_YEAR_LENGTH  # each world sets it from its year length setting
ARCTIC_SHARE = 0.2
EQUATOR_SHARE = 0.2
POLAR_SHARE = 0.025  # at the top and again at the bottom: 5% of the map in all
WINTER_EQUATOR_SHARE = 0.05
CLIMATE_HUNGER = 2.0   # an animal a step or more from home, or a plant too hot, needs this many times the food
RESTING_EXPOSURE = 2.0  # times the weather's harm to an animal that chose to rest out of its temperature
WEATHER_GRACE = 4.0  # days an animal endures out of its temperature, uneasy but unharmed, before the weather harms it; half as long for the least resilient, half as long again for the most; twice as long weather it is hardy to
CLIMATE_DAMAGE = 0.025  # for each step from home, a Bitzkey loses this share of its full health a turn; plants from two
PLANT_CLIMATE_YIELD = 0.0  # a plant out of its temperature gives this share of its food
GRASS_DIEBACK = 60     # where it isn't medium, a cell's grass loses a tuft every this many turns
# The weather turns in waves, one in each climate zone, all setting off together, so no zone waits on
# another. In each, a winter washes in from the side toward its hemisphere's edge toward the equator
# over the first SEASON_TURNING of its season, stays through the middle, and ebbs back the way it came
# over the last SEASON_TURNING (at most half each). The wave moves in bands of WAVE_BAND rows; at its
# front, WAVE_FRONT bands stand part way between the old weather and the new, in even steps, so the
# change comes as a staircase. The climate's effects move with it.
SEASON_TURNING = 0.4
WAVE_BAND = 2
WAVE_FRONT = 4
# A dead animal is a fresh kill, not yet carrion, through the turn it died and FRESH_KILL_TURNS more;
# then it starts to rot. A predator or omnivore may eat a fresh kill of what it lives on whole,
# FRESH_KILL_MEALS times the meal of making the kill, and nothing is left.
FRESH_KILL_TURNS = 9
FRESH_KILL_MEALS = 3.0
SEED_VIABILITY = 0.75  # years a seed that falls where it can't grow stays able to germinate
PLANT_GESTATION = 30  # turns a seed lies in the ground before it can sprout
# The spans above as they were counted in turns when a day was eight of them, for the older tests' figures.
EIGHT_TURN_DAYS = dict(CORPSE_TURNS=30, GESTATION=(10, 50), FRESH_KILL_TURNS=3, PLANT_GESTATION=10, PLANT_RECOVERY=8,
                       GRASS_DIEBACK=20, GRASS_OUTLOOK=150, MEMORY_TURNS=100, SOCIAL_MEMORY=0.8,
                       WEATHER_GRACE=0.0, LEARNING_FLOOR=0.0)  # and the weather harming at once, the dullest learning nothing, as when they were written
STARTING_TOLERANCE = 0.1  # the chance a random starting genome carries each tolerance flag
HARDINESS = 0.5  # the share of exposure's extra hunger and damage an animal tolerant of it suffers
FRAILTY = 2.0    # the share an animal tolerant of the other extreme suffers
HOT, MEDIUM, COLD, VERY_COLD = range(len(TEMPERATURES))
SEASONS = ("mild", "northern winter", "mild", "southern winter")  # by quarter of the year

# How experiences reshape temperament, in shares of a trait's full range before scaling by
# plasticity.
EXPERIENCES = {
    "kill": {"aggression": 0.04, "fear": -0.02, "intellect": 0.004},
    "hit": {"aggression": 0.0067},
    "stung": {"aggression": -0.0133, "fear": 0.0133},
    "wounded": {"fear": 0.0333, "aggression": -0.0067, "intellect": -0.002},
    "wounded_alone": {"sociability": 0.02},
    "bred": {"libido": 0.02, "sociability": 0.0133, "intellect": 0.002},
    "bred_into_hunger": {"libido": -0.0533},
    "starving": {"appetite": 0.0033, "patience": -0.0033, "intellect": -0.0005},
    "foraged_meal": {"patience": 0.0067},
    "discovery": {"curiosity": 0.01, "intellect": 0.002},
    "ambushed": {"curiosity": -0.02, "fear": 0.0133},
    "defended": {"fear": -0.0133, "aggression": 0.0067, "intellect": 0.002},
    "panicked": {"fear": 0.0067, "intellect": -0.001},
    "lesson": {},  # a choice that turned out well, learnt from: it no longer sharpens the mind
}

# Setting off in a direction: the step in x and y, whether it is a walk of a single cell (else it goes
# as far as its speed allows), and what it then says it did. The top and bottom of the map are
# barriers; east and west wrap round.
HEADINGS = {"go_north": (0, -1, False, "went north"), "go_south": (0, 1, False, "went south"),
            "go_east": (1, 0, False, "went east"), "go_west": (-1, 0, False, "went west"),
            "walk_north": (0, -1, True, "walked north"), "walk_south": (0, 1, True, "walked south"),
            "walk_east": (1, 0, True, "walked east"), "walk_west": (-1, 0, True, "walked west")}
TRAVELLED = {went for *_, went in HEADINGS.values()}
GRASS_SEEN = SENSES.index("grass_seen")
HUNT, ATTACK = ACTIONS.index("hunt"), ACTIONS.index("attack")
FEAST, SCAVENGE, COURT, BREED = (ACTIONS.index("feast"), ACTIONS.index("scavenge"), ACTIONS.index("court"),
                                 ACTIONS.index("breed"))
EAT, UPROOT, FEAST = ACTIONS.index("eat"), ACTIONS.index("uproot"), ACTIONS.index("feast")
HERD = ACTIONS.index("herd")
FEED_YOUNG = ACTIONS.index("feed_young")
FED = {"ate", "browsed", "uprooted", "feasted", "scavenged", "ate from a pile", "ate what it carried"}  # what it did when it fed, to remember where
MEALS = FED | {"ate a seed", "ate marrow"}  # all it may eat, for gluttony
MAX_SIGHT = 2 + SIGHT_PER_TRAIT * TRAIT_MAX + MAX_PREDATOR_SIGHT  # the furthest anything is seen: a predator's sight for prey
SIGHT_OFFSETS = sorted(
    ((dx, dy) for dx in range(-MAX_SIGHT, MAX_SIGHT + 1) for dy in range(-MAX_SIGHT, MAX_SIGHT + 1)
     if 0 < abs(dx) + abs(dy) <= MAX_SIGHT),
    key=lambda offset: (abs(offset[0]) + abs(offset[1]), offset),
)
SEEN_OFFSETS = [(0, 0), *SIGHT_OFFSETS]
# The same offsets cut off at each distance, so scans need no distance checks.
SIGHT_WITHIN = [[offset for offset in SIGHT_OFFSETS if abs(offset[0]) + abs(offset[1]) <= reach]
                for reach in range(MAX_SIGHT + 1)]
SEEN_WITHIN = [[(0, 0), *offsets] for offsets in SIGHT_WITHIN]


def season(turn: int) -> int:
    """The quarter of the year a turn falls in, 0 to 3."""
    return turn % YEAR_LENGTH * 4 // YEAR_LENGTH


def year(turn: int) -> int:
    """The year a turn falls in, from 1."""
    return turn // YEAR_LENGTH + 1


def month(turn: int) -> int:
    """The month of its year a turn falls in, 1 to 12."""
    return turn % YEAR_LENGTH * 12 // YEAR_LENGTH + 1


def zone_temperature(y: int, height: int) -> int:
    """A row's temperature outside the winters: cold in the arctic, hot on the equator, medium
    between."""
    place = (y + 0.5) / height
    if place < POLAR_SHARE or place > 1 - POLAR_SHARE:
        return VERY_COLD
    if place < ARCTIC_SHARE or place > 1 - ARCTIC_SHARE:
        return COLD
    return HOT if abs(place - 0.5) < EQUATOR_SHARE / 2 else MEDIUM


def in_winter(y: int, height: int, quarter: int) -> bool:
    """Whether a row is in winter in a quarter of the year: the north and the equator in the second,
    the south and the equator in the fourth."""
    place = (y + 0.5) / height
    if place < POLAR_SHARE or place > 1 - POLAR_SHARE:
        return False  # the polar caps are very cold all year
    equator = abs(place - 0.5) < EQUATOR_SHARE / 2
    # The equator's hot strip keeps to the edge away from the winter's side: the southern end of the equator in the
    # north's winter, the northern end in the south's.
    if equator and quarter == 1 and place > 0.5 + EQUATOR_SHARE / 2 - WINTER_EQUATOR_SHARE:
        return False
    if equator and quarter == 3 and place < 0.5 - EQUATOR_SHARE / 2 + WINTER_EQUATOR_SHARE:
        return False
    return (quarter == 1 and (place < 0.5 or equator)) or (quarter == 3 and (place > 0.5 or equator))


def season_temperature(y: int, height: int, quarter: int) -> int:
    """A row's settled temperature in a quarter of the year: its zone's, a step colder in its
    hemisphere's winter."""
    return zone_temperature(y, height) + in_winter(y, height, quarter)


def zone_rows(y: int, height: int) -> tuple[int, int]:
    """The first and last rows of the climate zone a row lies in."""
    zone = zone_temperature(y, height)
    first, last = y, y
    while first > 0 and zone_temperature(first - 1, height) == zone:
        first -= 1
    while last < height - 1 and zone_temperature(last + 1, height) == zone:
        last += 1
    return first, last


def wave_band(y: int, height: int, quarter: int) -> tuple[int, int]:
    """As the weather turns into a quarter of the year, which band of its zone's wave a row is in,
    counted in the order the wave reaches them, and how many bands the wave crosses. Every zone's wave
    sets off at once. A winter washes in from the side toward its hemisphere's edge toward the
    equator (the second and fourth quarters), and ebbs back the other way (the third and first)."""
    north = quarter in (1, 2)
    first, last = zone_rows(y, height)
    if zone_temperature(y, height) == HOT:  # the equator's wave crosses only what turns, narrowing the hot strip
        winter = 1 if north else 3
        turning = [row for row in range(first, last + 1) if in_winter(row, height, winter)]
        if not turning:
            return 0, 1
        first, last = turning[0], turning[-1]
    inward = quarter in (1, 3)
    offset = y - first if north == inward else last - y
    return offset // WAVE_BAND, (last - first) // WAVE_BAND + 1


def _season_into(turn: int) -> float:
    """The share of its season gone, 0 to 1."""
    return (turn % YEAR_LENGTH * 4 - season(turn) * YEAR_LENGTH) / YEAR_LENGTH


def _turning() -> float:
    """SEASON_TURNING, at most half, so the wave in and the ebb never overlap."""
    return min(0.5, SEASON_TURNING)


def season_progress(turn: int) -> float:
    """How far a winter's wave has washed in: 0 as the winter begins, 1 once SEASON_TURNING of it has
    passed; always 1 in the mild seasons."""
    if season(turn) % 2 == 0 or _turning() <= 0:
        return 1.0
    return min(1.0, _season_into(turn) / _turning())


def temperature_at(y: int, height: int, turn: int) -> float:
    """A row's temperature on a turn, from 0 (hot) to 3 (very cold): its mild one, its winter's, or part
    way between the two while a winter's wave washes in or ebbs out across it."""
    quarter = season(turn)
    mild = zone_temperature(y, height)
    if not in_winter(y, height, quarter):
        return float(mild)
    winter = mild + 1
    into, turning = _season_into(turn), _turning()
    if turning <= 0 or turning <= into < 1 - turning:
        return float(winter)
    # Washing in, from the edge toward the equator, or ebbing back the way it came.
    ebbing = into >= 1 - turning
    progress = (into - (1 - turning)) / turning if ebbing else into / turning
    band, bands = wave_band(y, height, (quarter + 1) % 4 if ebbing else quarter)
    reach = progress * (bands + WAVE_FRONT)  # how far the front has come, in bands
    turned = min(1.0, max(0.0, (reach - band) / WAVE_FRONT))
    return winter - turned if ebbing else mild + turned


def per_turn(rate: float) -> float:
    """A rate set for a turn of a FORESIGHT_DAY-turn day, for a turn of this one: the same over the same span of days."""
    return rate ** (FORESIGHT_DAY / DAY_LENGTH)


def stamina_pace() -> float:
    """The share of the listed fatigue an action costs: the average animal spends its stamina over its active
    ACTIVE_SHARE of the day and gets it all back in its sleep."""
    return FULL_STAMINA / (TYPICAL_FATIGUE * max(1.0, DAY_LENGTH * ACTIVE_SHARE))


def rest_recovery() -> float:
    """Stamina a turn's rest restores: all of it back in a sleep, the 1 - ACTIVE_SHARE of the day."""
    return FULL_STAMINA / max(1.0, DAY_LENGTH * (1 - ACTIVE_SHARE))


def dieback_threshold(x: int, y: int) -> float:
    """A cell's fixed share, 0 to 1, below which a row's shortfall from medium makes its grass die back."""
    return (x * 7919 + y * 104729) % 1000 / 1000


@cache
def birth_offsets(reach: int) -> tuple[tuple[int, int], ...]:
    """Where young may be born around their mother, nearest first: the sides, then the corners, then
    each ring further out, up to `reach`, its nearest cells first."""
    further = sorted(((dx, dy) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)
                      if max(abs(dx), abs(dy)) > 1),
                     key=lambda offset: (max(abs(offset[0]), abs(offset[1])), offset[0] ** 2 + offset[1] ** 2,
                                         offset[1], offset[0]))
    return ((0, -1), (1, 0), (0, 1), (-1, 0), (1, -1), (1, 1), (-1, 1), (-1, -1), *further)


def thinking_intellect(intellect: int, species: str) -> int:
    """An inborn intellect as it counts for the brain's shape and how much it replays: a predator's
    PREDATOR_INTELLIGENCE times over, up to the full range."""
    return min(TRAIT_MAX, int(intellect * (PREDATOR_INTELLIGENCE if species == "predator" else 1.0)))


def brain_shape(dna: int) -> tuple[int, int]:
    """The depth and width of a genome's brain, by its thinking intellect (deeper up to MAX_DEPTH, then wider), then its
    brain genes, a layer and WIDTH_STEP neurons a step, from 1 to BRAIN_MAX_DEPTH deep and BRAIN_MIN_WIDTH to
    BRAIN_MAX_WIDTH wide."""
    intellect = thinking_intellect(decode_temperament(dna)["intellect"], decode_body(dna)["species"])
    depth_gene, width_gene = brain_genes(dna)
    return (max(1, min(BRAIN_MAX_DEPTH, depth_for(intellect) + depth_gene)),
            max(BRAIN_MIN_WIDTH, min(BRAIN_MAX_WIDTH, width_for(intellect) + WIDTH_STEP * width_gene)))


def brain_size_cost(dna: int) -> float:
    """What its brain genes add to (or take from) a genome's brain hunger, in the units where intellect 0 to 7 spans 1:
    the neurons its brain holds beyond intellect's own shape (a real brain's upkeep goes by its neurons, not its
    connections), each layer past the first counted at BRAIN_LAYER_COST of its neurons, over the neurons between the
    smallest and largest."""
    def weights(depth: int, width: int) -> float:
        return width * (1 + BRAIN_LAYER_COST * (depth - 1))
    plain = with_brain_genes(dna, 0, 0)
    return ((weights(*brain_shape(dna)) - weights(*brain_shape(plain)))
            / float(MAX_DEPTH * MAX_WIDTH - depth_for(0) * width_for(0)))


def evolved(parent: int, child: int) -> int:
    """A child's genome with its species moved along the chain of evolution, grazer, omnivore, predator,
    by a mutation of the species: a flip landing on predator makes any animal a predator; otherwise a flip
    of the species' lower bit moves it a step up the chain, and of its upper bit a step down. A step off
    the chain is undone, a plant stays a plant and an animal never becomes one; the rest of the genome is
    as it is."""
    shift = 32  # the species trait is the ring's first; the species is it mod 4
    before, after = (parent >> shift) & 0x3, (child >> shift) & 0x3
    plant, predator = 0, 3
    if after == before:
        return child
    if before == plant:
        species = plant
    elif after == predator:
        species = predator
    else:
        species = before + 1 if (before ^ after) & 0x1 else before - 1
        if not plant < species <= predator:
            species = before
    return (child & ~(0x3 << shift)) | (species << shift)


def predator_dna(dna: int) -> int:
    """The genome with its species trait made a predator's (3, or 7 where its top bit was set: the species is
    the trait mod 4), the rest unchanged."""
    shift = 32  # the species trait is the ring's first
    trait = (dna >> shift) & 0x7
    return (dna & ~(0x7 << shift)) | (((trait & 0x4) | 0x3) << shift)


def babble_urge(agent: Bitzkey) -> float:
    """The young and sociable, the more (see BABBLE)."""
    if BABBLE <= 0 or BABBLE_AGE <= 0:
        return 0.0
    return BABBLE * agent.feeling("sociability") * max(0.0, 1.0 - agent.age / BABBLE_AGE)


def call_reach(caller: Bitzkey) -> int:
    """How many steps its calls carry (Call reach): none but itself for a whisper, those beside it for speech (see VOLUME)."""
    if VOLUME > 0 and caller.volume == WHISPER:
        return 0
    if VOLUME > 0 and caller.volume == SPEAK:
        return max(1, SPEAK_REACH)
    return min(MAX_CALL_REACH, max(1, round(CALL_REACH * (0.5 + caller.physique("size")))))


def _wanting(agent) -> bool:
    """Hostile to its own: in want of food enough to breed, or the rule off (see HOSTILITY_IN_WANT)."""
    return not HOSTILITY_IN_WANT or agent.in_want


def gestation(size: int) -> int:
    """Turns an animal of this body size carries its young."""
    shortest, longest = GESTATION
    return shortest + int((longest - shortest) * size / TRAIT_MAX + 0.5)


@cache
def nearby_offsets(radius: int) -> tuple[tuple[int, int], ...]:
    """The offsets within `radius` steps, the animal's own cell among them, column by column."""
    return tuple((dx, dy) for dx in range(-radius, radius + 1)
                 for dy in range(-(radius - abs(dx)), radius - abs(dx) + 1))


@lru_cache(maxsize=1 << 16)
def looks_apart(first: int, second: int) -> tuple[float, float, float]:
    """How far two genomes' ring, dot and social background colours are apart, each from 0 to 1.
    Groups share genomes, so the same pairs come up again and again."""
    return ring_difference(first, second), dot_difference(first, second), social_difference(first, second)
SEED_OFFSETS = sum(abs(dx) + abs(dy) <= SEED_REACH for dx, dy in SIGHT_OFFSETS)  # the first offsets: those a seed reaches


@cache
def seed_offsets(reach: int) -> int:
    """How many of the first sight offsets a seed reaches from this far."""
    return sum(abs(dx) + abs(dy) <= reach for dx, dy in SIGHT_OFFSETS)


def _metabolism(size: float) -> float:
    """Metabolic rate for a size, as a share of its range: fast in small bodies, slow in large ones."""
    fastest, slowest = METABOLISM
    return fastest + (slowest - fastest) * size


@dataclass
class Bitzkey:
    identifier: int
    dna: int
    x: int
    y: int
    hunger: float = 0.0
    health: float = 100.0
    stamina: float = FULL_STAMINA  # spent by acting, restored by resting (see ACTIVE_SHARE)
    wet: bool = False  # in the sea, as the world keeps it while it moves
    age: int = 0
    cooldown: int = 0
    fruit: int = -1  # a plant's fruit left to pick; below 0 while it is full (see fruit_left)
    picked_by: int = -1  # a plant's last picker, glad to see it bear again (REGROWTH_JOY); -1 for none
    last_action: str = "new"
    brain: Brain | None = None
    generation: int = 0
    children: int = 0
    infant_taught: bool = False  # whether a parent has given it its brain, its first chance
    taught_by: int = -1  # the elder whose brain it was given, once in its life; -1 while it has none
    carried_meat: int = 0  # the portions it carries
    carried_fruit: int = 0
    cooked_meat: int = 0  # the cooked portions, which never spoil
    cooked_fruit: int = 0
    carried_stone: int = 0  # and the materials
    carried_bone: int = 0
    carried_wood: int = 0
    boredom: float = 0.0  # see BOREDOM_RISE
    habit: dict = field(default_factory=dict)  # by action, the reward it has lately brought (see REWARD_ADAPTATION)
    error_fast: list = field(default_factory=lambda: [0.0] * 4)  # its foresight's error lately (see PROGRESS_JOY)
    error_slow: list = field(default_factory=lambda: [0.0] * 4)  # and long since
    progress: float = 0.0
    surge: float = 0.0  # see SURGE_THRESHOLD
    gap_mean: float = 0.0  # its usual gap and spread (see SURGE_THRESHOLD); spread 0 until its first
    gap_spread: float = 0.0
    surge_turn: int = -1000
    choice_kind: int = 0  # 1 the same as before, 2 new, 3 kept by a surge
    shelter_known: float = 0.0  # its memory of resting in a shelter, 0 to 1 after a day of it (see SHELTER_LONGING)
    road_known: float = 0.0  # its memory of going by road, 0 to 1 after a day of it (see ROAD_LONGING)
    hide: int = 0  # the hide it wears, by the index of the species it came from, 0 none; a body keeps it
    hide_armour: float = 0.0  # the armour the hide adds
    spare_tools: list[list[int]] = field(default_factory=list)  # [kind, uses] of each tool carried beside the one in hand
    spare_hides: list[list] = field(default_factory=list)  # [kind, armour] of each hide carried beside the one worn
    wagon: int = -1  # the wagon it drags, by its place among the world's, or -1
    skinned: bool = False  # a body whose hide has been taken
    regarded: float = 0.0  # how well those who know it regard it, on average, as of this turn
    thefts: int = 0  # possessions it has stolen
    mark: int = 0  # the best mark of the victor it has earned
    realm: int = -1  # its colour group, as of the last count; -1 for none yet
    standout: int = -1  # the member of its colour group in sight it esteems most, as last sensed; -1 for none
    follows: int = -1  # its standout as of the last count, if that one was then recognised a leader; -1 for none
    followers: int = 0  # those whose standout it was at the last count
    leader: bool = False  # recognised a leader at the last count
    rank: int = 0  # and its rank then, by those under it: 0 none, 1 a chief, up to MAX_RANK (see TITLES)
    emperor: bool = False  # crowned its colour group's emperor, for life: a leader that follows none
    followed: float = 0.0  # a leader's followers in sight, as last sensed, a LEADER_FOLLOWERS-th each, to 1
    ambition: float = 0.0  # its dislike of the group whose land it stands in, uninvited, as last sensed
    trespass: int = 0  # turns it has stood in another group's land without a break
    plenty: float = 0.0  # the food about it as of its last survey (see FORAGE_RADIUS)
    plenty_known: float = -1.0  # its memory of that food, following it over about a day; below 0 before its first survey
    cooked_known: float = 0.0  # its taste for cooked food, a fifth for each cooked portion eaten, to 1 (see COOKED_JOY)
    meat_lean: float = 0.0  # a grazer's lean toward meat from marrow eaten, 0 to 1; at 1 it turns omnivore
    expected: list[float] | None = None  # what it foresaw of what it last chose, if it imagined it
    surprise: float = 0.0  # how far its last turn differed from what it foresaw, about 0..1
    # The self-model (see SELF_FORESIGHT), as the C++ version's:
    expected_plain: list[float] | None = None  # what it foresaw of its last turn with nothing pictured (see AGENCY)
    change_size: float = 0.0  # how far its last turn changed things, the surprise had it foreseen no change
    agency: float = 0.0  # how much better its own deed pictured foresaw what came than nothing pictured, -1..1, 0 unknown
    surprised_u: float = 0.0  # how surprised it was by its last turn, 0..1 (see CERTAINTY_TRUST)
    unsure: float = 0.0  # how surprised it foresaw, as it chose, it would be, 0..1
    own_guess: int = -1  # the choice it foresaw, as it chose, it would make; -1 none
    other_target: int = -1  # the one whose choice it foresaw (see OTHER_FORESIGHT), and that choice; -1 none
    other_guess: int = -1
    focus: int = -1  # where its brain turned its focus as it chose (see FOCUS_DIM), and when
    focus_turn: int = -1
    schema: list[float] = field(default_factory=lambda: [0.0] * 4)  # its focus as it modelled it as it chose, and when
    schema_turn: int = -1
    inner_heard_turn: int = -1  # the turn it last heard its own whisper (see INNER_VOICE)
    surprised_turn: int = -1  # the turn its surprise was last judged
    prior_focus: int = -1  # the focus it took before its last
    focus_held: int = 0  # the turns in a row it has held its focus, 1 just turned (see FOCUS_FATIGUE)
    focus_tired: list[float] = field(default_factory=lambda: [0.0] * 4)  # its tiredness of each kind of focus (see FOCUS_RECOVERY)
    focus_pull: list[float] = field(default_factory=lambda: [0.0] * 4)  # its unsensed pull of each kind (see CAPTURE_RATE)
    hold_choice: int = -1  # its last choice to hold its focus or not, when, and when a pull last took or was held off
    hold_turn: int = -1
    captured_turn: int = -1
    resisted_turn: int = -1
    gazer: int = -1  # the one whose gaze it last saw, when, the kind it looked to, and whether at it (see GAZE_SENSE)
    gazer_turn: int = -1
    gazer_focus: int = -1
    gazed_at: bool = False
    other_focus: list = field(default_factory=lambda: [0.0] * 4)  # that one's focus as it foresaw it (see OTHER_FOCUS_FORESIGHT)
    other_focus_turn: int = -1
    reflected: bool = False  # the gaze it saw was its own (see REFLECTION)
    forecast: list = field(default_factory=lambda: [0.0] * 4)  # its schema of the turn before (see SCHEMA_FORECAST)
    forecast_turn: int = -1
    forecast_senses: object = None
    forecast_senses_turn: int = -1
    last_senses_turn: int = -1
    cache_watched: bool = False  # see CACHE_SPOIL
    dug_watched_turn: int = -1
    startle_turn: int = -1  # see STARTLE_RATE
    startle_east: float = 0.0
    startle_south: float = 0.0
    last_tried: dict = field(default_factory=dict)  # the turn after it last chose each action
    carried_seed: int = 0  # kept from raw fruit it ate, up to its capacity, and no weight to it
    crafts: int = 0  # a bit for each craft it has discovered
    craft_tries: list[int] = field(default_factory=lambda: [0] * 7)  # how often it has tried each
    bow: bool = False  # whether it carries a bow, kept when its arrows are spent, awaiting more
    bow_uses: int = 0  # shots left in it
    archery: float = 0.0  # its skill at hitting with a bow, 0..1, from its shots
    desire: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])  # for a weapon, armour and a bow, 0..1, from seeing each pay off
    tutored_turn: int = -1  # the turn it last had a lesson from a tutor; -1 never
    weapon: int = 0  # what it wields and wears, and how often each has been used
    armour_worn: int = 0
    weapon_uses: int = 0
    armour_uses: int = 0
    in_heat: bool = True  # in heat now, and so fertile: kept turn by turn (see Simulation.heat)
    mother: int = -1  # its parents' identifiers; -1 for one spawned, imported or deployed
    father: int = -1
    died_turn: int | None = None
    assailant: int | None = None  # the animal that struck it since it last acted, which it may defend against
    panicked: bool = False  # failed a morale check when struck, so it will flee its assailant
    primal_fear: bool = False  # overcome by a stronger hunter: it panics, or freezes, while one is in sight
    rivalry: float = 0.0    # hunters: how overcrowded its territory was with rivals when it last looked
    hunts_grazers: bool = True    # hunters: whether grazers were common enough to hunt when it last looked
    hunts_omnivores: bool = True  # predators: the same for omnivores
    hunts_predators: bool = True  # omnivores: whether its other food was scarce enough to hunt predators
    guarded: bool = False  # a predator's infant: whether a grown one of its kind was close by as the turn began
    own_rivalry: float = 0.0  # the same, counting only its own species: what wears down its reluctance
    in_want: bool = False  # its home band holds too little food for it to breed (see HOSTILITY_IN_WANT)
    alarm: int | None = None  # what struck a herd-mate close by since it last acted, or a herd-mate alerted it to
    kill_alert: tuple[int, int] | None = None  # where a pack-mate alerted it to a fresh kill since it last acted
    call: int = SILENT  # what it called alongside its last action (Brain.py's CALLS), heard the turn after
    call_turn: int = -1  # the turn it called it
    heard_from: int = -1  # the loudest caller of its kind it heard when it last chose, -1 none
    heard_call: int = -1  # and its call
    chatter: float = 0.0  # its calls of late, each fading by CHATTER_FADE a turn
    repeat_from: int = -1  # the last call it heard of its kind, and who made it (see ANNOYANCE)
    repeat_call: int = -1
    repeat_sounds: list = field(default_factory=lambda: [-1, -1])
    word_from: int = -1  # who said the word or name it last heard (see ANSWERED_JOY)
    answered_turn: int = -1  # the turn it was last answered, and by how many then
    answered_count: int = 0
    heed_answer: int = -1  # whom it answered this turn by doing as told (transient)
    heard_turn: int = -1  # that turn
    heard_hunger: float = 0.0  # its hunger then
    heard_danger: bool = False  # and whether a hunter was in sight
    answer_to: int = -1  # the last caller of any kind it heard, its call and when, till answered or a day passes
    answer_call: int = -1
    answer_turn: int = -1
    struck_turn: int = -1  # the last turn it was struck
    voiced_turn: int = -1  # the last turn it made a call (not silence)
    address_turn: int = NEVER_ADDRESSED  # the last turn it addressed one (see address): its call that turn was for that one alone
    address_to: int = -1  # whom, if it stood beside it as it spoke; -1: it hadn't come near, so none heard
    learn_turn: int = -1  # the last turn it said a word back to learn it (see learn)
    learn_from: int = -1  # to whom: the one who had said it
    learn_correct: bool = False  # whether it then pointed at what that one had pointed at
    learn_gain: float = 0.0  # what a right guess was worth, taught with its own call (see LEARN_GAIN)
    learn_call: int = -1  # the word's first sound it said back, as a call
    corrected_gain: float = 0.0  # this turn: its wrong guess corrected, what that was worth (see LEARN_CORRECTED)
    corrected_thing: int = -1  # and the thing the speaker meant
    corrected_one: int = -1  # and, a name, the one named
    learn_bonus: float = 0.0  # this turn: what right guesses of its words were worth, taught with its call
    word_understood: float = 0.0  # this turn: how much less surprised it is by what the one it heard pointed at
    held_learn: float = 0.0  # with its held call: what its guess was worth, said back right
    word_turn: int = -1  # the last turn it addressed one with a word and a point (see ADDRESS_RETRIES)
    word_call: int = -1  # that word's first sound, as a call
    word_sounds: list = field(default_factory=lambda: [-1, -1])  # and its later sounds
    word_point: int = -1  # what it pointed at
    word_one: int = -1  # and, pointing at one animal, which
    word_tries: int = 0  # how many times it has said it again, unanswered
    learn_thing: int = -1  # the thing the one it said a word back to had pointed at
    learn_one: int = -1  # and, pointing at one animal, which
    learn_sounds: list = field(default_factory=lambda: [-1, -1])  # and the later sounds of the word it said back
    lexicon: list = field(default_factory=list)  # the words it has settled, each [call, sound, sound, thing, regard, uses]
    lexicon_spoke_turn: int = -1  # the last turn it said a word from its lexicon
    names: list = field(default_factory=list)  # its names, each [call, sound, sound, the one named, regard, uses] (see NAMES_SIZE)
    deeds: list = field(default_factory=list)  # its deed-words, each [call, sound, sound, action, regard, uses] (see DEEDS_SIZE)
    deed_spoke_turn: int = -1
    concepts: list = field(default_factory=list)  # concept-words (see CONCEPTS_SIZE): [call, s1, s2, idea, regard, uses]
    concept_spoke_turn: int = -1
    concept_heard_turn: int = -1
    replied_to: int = -1  # see CONVERSE_JOY
    replied_turn: int = -1
    talk_calls: int = 0  # talk in its life, for the probe
    idle_calls: int = 0
    said_things: int = 0
    said_deeds: int = 0
    said_names: int = 0
    said_concepts: int = 0
    heard_concepts: int = 0
    exchanges: int = 0
    influence_given: float = 0.0  # influence (see INFLUENCE_JOY): as a hearer, how far a call moved its choice, and when
    influence_turn: int = -1
    influence_kind: int = 0
    influence_sound: int = -1
    influence_credit: float = 0.0  # as a caller
    influence_hearers: int = 0
    influence_life: float = 0.0
    influence_moved: int = 0
    units: list = field(default_factory=_empty_units)  # a message (see MESSAGE_UNITS)
    unit_count: int = 0
    units_turn: int = -1
    units_stopped: bool = False
    held_units: list = field(default_factory=_empty_units)
    held_unit_count: int = 0
    held_units_stopped: bool = False
    heard_unit_count: int = 0
    heard_orders: list = field(default_factory=lambda: [[0] * 4 for _ in range(4)])  # see ORDER_JOY
    order_agreed: float = 0.0
    order_turn: int = -1
    order_from: int = -1
    order_credit: float = 0.0
    order_hearers: int = 0
    told_place: tuple = ("", 0, 0, -1)  # a told pile's kind, square and last turn remembered (see TOLD_MEMORY)
    told_follow: tuple = (-1, 0, False)  # measured only: steps away when told (-1: not followed), nearest since, a windfall
    meant_by_deed: bool = False  # whether the word last heard was a deed-word, meant_deed its deed
    judged_by_deed: bool = False
    echo_turn: int = -1  # the last turn it said a deed-word back, doing its guess
    call2: int = -1  # its call's second word (see CALL_WORDS): first sound as a call, -1 none, and later sounds
    sounds2: list = field(default_factory=lambda: [-1, -1])
    last_call2: int = -1
    last_sounds2: list = field(default_factory=lambda: [-1, -1])
    call2_outputs: list = field(default_factory=lambda: [-1, -1, -1])
    meant_for_me: bool = False  # the call it last heard held its own name; a name it has for another
    meant_for_other: bool = False
    judged_for_me: bool = False
    own_call: int = -1  # its own name, given at birth
    own_sounds: list = field(default_factory=lambda: [-1, -1])
    name_spoke_turn: int = -1
    called_turn: int = -1  # the last turn it heard a name it holds, of whom, how close that one was
    called_one: int = -1
    called_close: float = 0.0
    called_me_turn: int = -1
    name_judged_turn: int = -1
    name_heeded: bool = False
    name_reward: float = 0.0
    nearer_comfort: list = field(default_factory=lambda: [0.0] * 21)  # how it felt the turn after going nearer each thing
    farther_comfort: list = field(default_factory=lambda: [0.0] * 21)  # and further (see LEXICON_ACT)
    was_close: list = field(default_factory=lambda: [0.0] * 21)  # how close each was as it last sensed
    moved: list = field(default_factory=lambda: [0] * 21)  # and whether it had then come nearer (1), gone further (-1)
    close_turn: int = -1
    meant_turn: int = -1  # the last turn it heard a word it holds, what it means, how close that was, the speaker's deed
    meant_thing: int = -1
    meant_close: float = 0.0
    meant_deed: int = -1
    judged_turn: int = -1  # the last turn it was judged on a word heard, and how (see LEXICON_HEED)
    heeded: bool = False
    acted_good: bool = False
    acted_same: bool = False
    word_reward: float = 0.0
    judged_thing: int = -1  # the thing and the speaker's deed it was judged on
    judged_deed: int = -1
    meant_liked: bool = False  # whether the speaker was family or regarded well (see DUTY_SWAY)
    judged_liked: bool = False
    unknown_turn: int = -1  # for the probe's chance near a speaker: a call heard that was no word it holds, the
    unknown_deed: int = -1  # caller's deed then, and whether it did the same next turn. As the C++ version's.
    unknown_judged_turn: int = -1
    unknown_same: bool = False
    # Goals (see GOAL_JOY): its needs last turn and their usual drift; what eased each need, nearer each thing, beside each
    # companion ([id, closeness last turn, relief for each need]), doing each deed; its goal; and goals in its life.
    has_needs: bool = False
    needs: list = field(default_factory=lambda: [0.0] * 6)
    need_drift: list = field(default_factory=lambda: [0.0] * 6)
    relief_things: list = field(default_factory=lambda: [[0.0] * 21 for _ in range(6)])
    relief_deeds: list = field(default_factory=lambda: [[0.0] * len(ACTIONS) for _ in range(6)])
    relief_ones: list = field(default_factory=list)
    goal_kind: int = 0
    goal_target: int = -1
    goal_need: int = -1
    goal_turn: int = -1
    goal_urgency: float = 0.0
    goal_close: float = -1.0
    goals_formed: int = 0
    goals_reached: int = 0
    goals_abandoned: int = 0
    goals_switched: int = 0
    goals_dropped: int = 0
    goal_reach_turns: int = 0
    # Desire (see DESIRE): the good after nearing each thing or doing each deed, each one's spark, pleasure in each faded;
    # the good it usually feels; its reward as it chose; whether its goal is a desire; desires formed and reached in life.
    want_things: list = field(default_factory=lambda: [0.0] * 21)
    spark_things: list = field(default_factory=lambda: [0.0] * 21)
    fade_things: list = field(default_factory=lambda: [0.0] * 21)
    want_deeds: list = field(default_factory=lambda: [0.0] * len(ACTIONS))
    spark_deeds: list = field(default_factory=lambda: [0.0] * len(ACTIONS))
    fade_deeds: list = field(default_factory=lambda: [0.0] * len(ACTIONS))
    good_drift: float = 0.0
    joy_mark: float = 0.0
    goal_desire: bool = False
    goal_remembered: bool = False  # its goal out of sight, sought at a remembered place (PLACE_MEMORY)
    place_x: list = field(default_factory=lambda: [-1] * 21)  # where each thing was last close, and when
    place_y: list = field(default_factory=lambda: [-1] * 21)
    place_turn: list = field(default_factory=lambda: [-1] * 21)
    desires_formed: int = 0
    spark_from_things: list = field(default_factory=lambda: [0] * 21)  # what woke each spark (CUE_SEEN...)
    spark_from_deeds: list = field(default_factory=lambda: [0] * len(ACTIONS))
    desires_by_cue: list = field(default_factory=lambda: [0] * 5)  # desires formed, by what woke them
    desires_reached: int = 0
    desire_reach_turns: int = 0
    # Ingenuity (see OPENS_RATE): links [from, to, strength, used], nodes a thing's index or 21 plus a deed's; what was open
    # last turn; the steps sought, the last its present one; since when, for which goal, whether spent; and in its life,
    # chains begun, steps reached, chains given up, steps reached by a link followed the first time.
    opens: list = field(default_factory=list)
    was_open: list = field(default_factory=lambda: [False] * (21 + len(ACTIONS)))
    has_open: bool = False
    goal_steps: list = field(default_factory=list)
    step_turn: int = -1
    chain_goal_turn: int = -1
    failed_links: list = field(default_factory=list)  # links given up as steps toward its present goal [from, to]
    chains_begun: int = 0
    steps_reached: int = 0
    steps_given_up: int = 0
    chains_unfinished: int = 0  # goals that ended, reached or not, with steps still open
    stuck: bool = False  # asking (see HELPED_JOY): its goal stuck, for which goal, when it last called while stuck
    stuck_goal_turn: int = -1
    help_call_turn: int = -1
    helped_turn: int = -1  # when last helped, and when that was last taught its call
    help_to: int = -1  # help it tried (see HELPED_JOY): to whom, which deed and kind, when, held, for which goal, what it sensed
    help_deed: int = -1
    help_kind: int = -1
    help_turn: int = -1
    help_goal_turn: int = -1
    help_pending: bool = False
    help_senses: list | None = None
    help_given: list = field(default_factory=lambda: [0] * 4)
    hawk_call_turn: int = -1  # hawking (see HAWK_JOY): as the C++ version's
    values: list = field(default_factory=lambda: [1.0] * 8)  # see VALUE_KINDS
    taught: list = field(default_factory=lambda: [0.0] * 8)
    liked: float = 0.0
    liked_by_cue: list = field(default_factory=lambda: [0.0] * 5)
    value_lessons: int = 0
    hawk_to: int = -1
    hawk_deed: int = -1
    hawk_move_turn: int = -1
    hawk_far: int = 0
    hawk_senses: list | None = None
    sold_turn: int = -1
    bought_turn: int = -1
    sold_taught_turn: int = -1
    bought_taught_turn: int = -1
    sold_gain: float = 0.0
    bought_gain: float = 0.0
    sold_call: tuple | None = None  # (senses, said) of the call that drew the buyer
    hawked_sales: int = 0
    hawked_buys: int = 0
    woo_call_turn: int = -1  # wooing (see WOO_JOY): as the C++ version's
    acted_on: int = -1  # whom its last deed was done to, for its callers' wishes (see deeds_of)
    # Wished into a mating (see WISHED_MATING_JOY): as hearer, the caller whose wish to breed it met, when, the deed and
    # what it sensed; as caller, what it sensed and the sounds it made with that wish; the turns a mating came of it, and was taught.
    breed_wish_from: int = -1
    breed_wish_turn: int = -1
    wished_mating_turn: int = -1
    wished_mating_taught_turn: int = -1
    breed_wish_senses: object = None
    breed_wish_outputs: list = field(default_factory=lambda: [-1, -1, -1])
    breed_come_deed: int = -1
    wished_came_turn: int = -1
    wished_came_taught_turn: int = -1
    breed_come_senses: object = None
    # Wish-words (see WISH_WORDS): for each wish its word (a word_key, -1 none) and how surely; and the last wish heard.
    wish_word: list = field(default_factory=lambda: [-1] * 12)
    wish_sure: list = field(default_factory=lambda: [0.0] * 12)
    wish_heard_from: int = -1
    wish_heard_turn: int = -1
    wish_heard_wish: int = -1
    wish_heard_word: int = -1
    wish_met_turn: int = -1
    wish_heard_group: int = 0  # whose the call last heard with a wish was: 0 its dialect, 1 another dialect, 2 another species
    # Trust in speakers (see TRUST_WEIGHT): whom, -1 none, its trust in them and how often judged; saved.
    trust_who: list = field(default_factory=lambda: [-1] * 6)
    trust: list = field(default_factory=lambda: [0.0] * 6)
    trust_seen: list = field(default_factory=lambda: [0] * 6)
    # Kept word (see PROMISE_TURNS): the wish given (-1 none), when, 0 pending / 1 kept / 2 broken, its record (saved);
    # as a hearer, whose word it holds and from when. And its record of winning fights (see FIGHT_DEFEAT; saved).
    promise_wish: int = -1
    promise_turn: int = -1
    promise_state: int = 0
    word_kept: float = 0.5
    heard_promise_from: int = -1
    heard_promise_turn: int = -1
    fights_won: float = 0.5
    wish_recognised: bool = False
    wish_said_turn: int = -1  # see WISH_THING
    pair_turn: int = -1
    pair_call: int = -1
    pair_thing: int = -1
    pair_sounds: list = field(default_factory=lambda: [-1, -1])
    pair_heard_turn: int = -1
    pair_heard_call: int = -1
    pair_heard_thing: int = -1
    pair_heard_sounds: list = field(default_factory=lambda: [-1, -1])
    pair_known: bool = False
    cue_tally: list | None = None  # see CUE_DESIRE: by sound heard, how often each deed then paid
    cue_sound: int = -1
    cue_wanted: int = -1
    cue_want: float = 0.0
    woo_to: int = -1
    woo_deed: int = -1
    woo_move_turn: int = -1
    woo_far: int = 0
    woo_senses: list | None = None
    wooed_turn: int = -1
    came_turn: int = -1
    wooed_taught_turn: int = -1
    came_taught_turn: int = -1
    wooed_call: tuple | None = None  # (senses, said) of the call that drew the comer
    matings: int = 0
    wooed_count: int = 0
    came_count: int = 0
    wooed_far_total: int = 0
    woo_calls: list = field(default_factory=lambda: [0] * 5)
    aim_value: list = field(default_factory=lambda: [0.0] * 15)  # projects (see PROJECT_PULL): each aim's worth to it
    aim_last: list = field(default_factory=lambda: [0.0] * 15)
    aim_agree: list = field(default_factory=lambda: [0.0] * 15)
    aim_sampled: bool = False
    aim_good: float = 0.0
    aim_good_drift: float = 0.0
    project_aim: int = -1
    project_dir: int = 0
    project_turn: int = -1
    project_progress_turn: int = -1
    project_x: int = -1
    project_y: int = -1
    project_group: int = -1
    project_concept: int = -1
    project_from: int = -1
    project_waited: int = 0
    project_last: float = 0.0
    project_confided: bool = False
    project_deeds: list = field(default_factory=lambda: [0.0] * len(ACTIONS))
    project_things: list = field(default_factory=lambda: [0.0] * 21)
    goal_project: bool = False
    goal_instructed: bool = False
    instructed_by: int = -1
    shown_step: int = -1
    shown_turn: int = -1
    plan_open: bool = False
    projects_taken: int = 0
    projects_given_up: int = 0
    project_progress_turns: int = 0
    instructions_taken: int = 0
    confided: int = 0
    confided_to: int = 0
    enemies: list = field(default_factory=list)  # each [one, grudge, spark, seen x, y, turn, settled] (see VENDETTA)
    goal_vendetta: bool = False
    humbled_until: int = -1
    vendettas_formed: int = 0
    vendettas_settled: int = 0
    vendettas_ended: int = 0
    challenges_made: int = 0
    challenges_won: int = 0
    challenges_faced: int = 0
    challenges_held: int = 0
    project_stuck_turns: int = 0
    project_stuck_calls: int = 0
    project_unstuck_after_call: int = 0
    project_unstuck_silent: int = 0
    instructed_by_sign: int = 0
    instructed_by_word: int = 0
    help_taught_turn: int = -1
    stuck_turns: int = 0
    free_turns: int = 0
    stuck_calls: int = 0
    free_calls: int = 0
    unstuck_after_call: int = 0
    unstuck_silent: int = 0
    helped: int = 0
    helping: int = 0
    links_first_followed: int = 0
    harm_taught_turn: int = -1  # the last strike whose harm it taught its call (see CALL_HARM)
    quiet_wish: float = 0.0  # as it last chose: how much its brain preferred silence to its best sound (PARENT_HUSH)
    last_call: int = -1  # its last choice of call, to learn from with its action; -1 for none of its own
    cues: list[int] = field(default_factory=lambda: [-1] * len(ACTIONS))  # its cue for each action, -1: its first, by chance
    cry: int = -1  # the sound it cries out in pain or panic; -1: its first, by chance
    call_kind: int = 0  # how it came by this turn's call: 0 by its brain (CUES 0), 1 a cry, 2 by instinct, 3 by choice
    itch: float = 0.0  # its urge to tell of what drives it (Naming), 0 to 1
    named: int = -1  # as it last told: the thing that most surprised it (for the probe alone), -1 none
    named_turn: int = -1
    relieved: bool = False  # one who heard that call was then less surprised
    has_foresaw: bool = False  # its foresight of the outside, as it chose last turn
    foresaw: list = field(default_factory=lambda: [0.0] * len(OUTSIDE_SENSES))
    surprised: list = field(default_factory=lambda: [0.0] * len(OUTSIDE_SENSES))  # how much each thing surprised it as it last told
    outside_surprise: float = 0.0  # its mean surprise at the outside this turn
    told_by: int = -1  # the teller it last heard, and when
    told_turn: int = -1
    told_surprise: float = 0.0
    # Echo: for each outside thing, the call heard just before it most surprised it, sound by sound, 1 + each (0 none)
    echo_of: list = field(default_factory=lambda: [[0] * MAX_SOUNDS for _ in range(len(OUTSIDE_SENSES))])
    call_urgency: float = 0.0  # how stirred it was as it last called, carried in its call's tag
    sounds: list[int] = field(default_factory=lambda: [-1, -1])  # the sounds its call ran on to after the first (0..4), -1 where it stopped
    last_sounds: list[int] = field(default_factory=lambda: [-1, -1])  # likewise of its last choice of call, to learn from
    chosen_value: float = 0.0  # what its brain valued its last choice at, to judge how the turn went against it
    chosen_turn: int = -1  # and the turn it chose it
    call_heeded: int = -1  # the caller of its kind it heard as it last chose, whose call shares in how that went
    # Its last call's lesson, held a turn for what it then did to those who heard it (Call empathy).
    call_senses: list[float] | None = None
    call_outputs: list[int] = field(default_factory=lambda: [-1, -1, -1])
    held_call_target: float = 0.0
    call_held: bool = False
    # Intent: the wish it valued most as it last called (-1 none), and as its held call was made; and, as its hearers' turn
    # is judged, which deeds they did (a bit for each wish), how many did its intent, and how its own turn went.
    intent: int = -1
    held_intent: int = -1
    wishes_done: int = 0
    intent_met: int = 0
    intent_scale_sum: float = 0.0
    wish_advantage: float = 0.0
    wish_judged: bool = False
    # Pointing (see POINTING): what it pointed at as it last called and the turn, and the call before; as its held call
    # was made; as a hearer, the finger it last read and how surprised by that thing it then was; as a caller, how much
    # less surprised its hearers were, summed, and how many.
    point: int = -1
    point_turn: int = -1
    prior_point: int = -1
    prior_point_turn: int = -1
    point_one: int = -1  # the animal pointed at, when the point is POINT_ONE_THING
    prior_point_one: int = -1
    held_point: int = -1
    pointed_by: int = -1
    pointed_thing: int = -1
    pointed_turn: int = -1
    pointed_off: float = -1.0
    understood_sum: float = 0.0
    understood_count: int = 0
    attending: int = -1  # whom it turned its attention to, and the turn (see ATTENTION)
    attend_turn: int = -1
    attend_choice: int = -1  # whether it chose to attend as it last could, ATTEND_YES or ATTEND_NO, -1 none
    volume: int = SHOUT  # how loud its last call was (see VOLUME)
    volume_choice: int = -1  # the volume its brain chose for it, to be taught; -1 none (screamed, or no call)
    habits: list[tuple] = field(default_factory=list)  # its last calls (see CALL_HABIT): (senses a byte each, the call by sounds)
    habit_pull: float = 0.0  # how well its last call kept to its habits, beyond chance, -1..1
    call_pleasure: float = 0.0  # the pleasures of its call since it last chose (an alert heeded, being understood)
    call_whole: float = 0.0  # what its call would be taught as the whole turn (worked out as it learns)
    call_part: float = 0.0  # and its call's own part beyond silence (see CALL_BASELINE), which those copying it take
    call_understood: float = 0.0  # how far its own foresight, hearing its last call, came nearer what it saw (SPEAK_AS_HEARD)
    silence_understood: float = 0.0  # and hearing nothing, as silence is taught it, so that calling gains nothing in itself
    call_credit: float = 0.0  # its listeners' surprise this turn, each weighed by its care for it
    call_listeners: int = 0  # and how many they were
    blinded_turn: int = -1  # the arena (see ARENA_PAYOFF): the turn it was last blinded; not saved
    arena_credit: float = 0.0  # as a caller, its blinded listeners' surprise this turn, unweighed
    arena_listeners: int = 0
    used_to: list[float] = field(default_factory=lambda: [0.0] * len(OUTSIDE_SENSES))  # how near each outside thing has lately been (saved)
    held: list[float] = field(default_factory=lambda: [0.0] * MEMORY_NEURONS)  # what its memory neurons hold (Brain.py)
    # Its senses at the choices before its last, most recent first, back to the first its memory wasn't written at, and
    # no more than Memory steps: what learning back in time goes over. Whether its memory was written at its last choice.
    past: list[list[float]] = field(default_factory=list)
    last_wrote: bool = False
    places: list[MapPlace] = field(default_factory=list)  # its mental map, in the order it first came to each place
    factions: list[Faction] = field(default_factory=list)  # the colours it has a view of
    known: list[Acquaintance] = field(default_factory=list)  # those it knows, in the order it came to know them
    seen_success: float = 0.0  # a herd-mate's success it saw, fading turn by turn
    seen_failure: float = 0.0  # a herd-mate's failure it saw, the same
    weathered: float = 0.0  # turns endured out of its temperature, one regained each turn back in it; the weather harms it once past its grace
    herd_assailant: int | None = None  # what struck a herd-mate close by, from alongside it: it may defend against it
    food_memory: tuple[int, int, int] | None = None    # where it last fed, and the turn: (x, y, turn)
    danger_memory: tuple[int, int, int] | None = None  # where it was last struck, and the turn
    meat: float = 0.0  # a corpse's meat left for scavengers
    meat_fill: float = 0.0  # how much of its fullness is meat, which it digests more slowly
    population: int = 0  # how many of its species live, as of the turn's start: its awareness of its own numbers
    cost_share: float = 1.0  # the share of its breeding cost its species' scarcity leaves it, as of the turn's start
    glut: float = 0.0  # for a predator, what drives it to hunt other predators: 1 for other kinds fully, 2 its own kind
    rot: float = 0.0   # meat lost to rot each turn
    portions: int = 0  # a body's portions left to eat, feasting or scavenging: one for each size class
    trail: list[tuple[int, int]] = field(default_factory=list)  # the cells it passed through this turn, for the map
    # Its most recent experiences, each (senses, choice, target), newest last, to re-learn from.
    memories: list[tuple] = field(default_factory=list)
    diary: list[list] = field(default_factory=list)  # each [(senses, choice, target, weight), vividness, turn]
    # The young it carries, conceived at mating, each (dna, mind, brain, energy, generation), and the
    # turn they are born.
    womb: list[tuple] = field(default_factory=list)
    due_turn: int | None = None
    # Current temperament, mind and social traits: starts at the inborn values and is reshaped by experience.
    mind: dict[str, float] = field(default_factory=dict)
    # The last decision, kept until the next one so the brain can learn from how it turned out.
    last_senses: list[float] | None = None
    last_choice: int = 0
    prior_choice: int = 0  # the decision before last_choice
    last_forced: bool = False  # whether it had no choice but last_choice
    last_panicked: bool = False  # whether that was a panicked flight, which teaches though it was no choice
    last_wellbeing: float = 0.0
    reward: float = 0.0
    last_comfort: float = 0.0  # how comfortable it felt at its last decision
    odds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.mind:
            self.mind = {trait: float(value) for trait, value in self.inborn.items()}

    @property
    def spoke_alone(self) -> bool:
        """Whether its last call was said to one alone (see address)."""
        return self.address_turn == self.call_turn

    def pointed_at(self, turn: int) -> int:
        """What it pointed at as it called on `turn`, -1 none (see POINTING)."""
        return self.point if self.point_turn == turn else self.prior_point if self.prior_point_turn == turn else -1

    def pointed_one_at(self, turn: int) -> int:
        """The animal it pointed at as it called on `turn`, -1 none."""
        meaning = (POINT_ONE_THING, POINT_SELF_THING)
        if self.point_turn == turn:
            return self.point_one if self.point in meaning else -1
        return self.prior_point_one if self.prior_point_turn == turn and self.prior_point in meaning else -1

    @cached_property
    def inborn(self) -> dict[str, int]:
        return decode_temperament(self.dna)

    @cached_property
    def body(self) -> dict[str, int | str]:
        return decode_body(self.dna)

    def looks_apart(self, other: Bitzkey) -> tuple[float, float, float]:
        """How far its ring, dot and social background colours are from another's, each from 0 to 1."""
        return looks_apart(self.dna, other.dna)

    @cached_property
    def species(self) -> str:
        return str(self.body["species"])

    @cached_property
    def terrain(self) -> str:
        return decode_terrain(self.dna)

    @cached_property
    def nocturnal(self) -> bool:
        """Active by night, resting by day; else the other way round."""
        return decode_nocturnal(self.dna)

    def can_be(self, sea: bool) -> bool:
        """Whether it may be in the sea, or on the land, by its terrain."""
        return fits(self.terrain, sea)

    @property
    def capacity(self) -> int:
        """The portions it can carry, the more with a wagon."""
        return self.trait("size") + 1 + (SHELTER_UNITS if self.wagon >= 0 else 0)

    @property
    def load(self) -> int:
        return (self.carried_meat + self.carried_fruit + self.cooked_meat + self.cooked_fruit + self.carried_stone + self.carried_bone + self.carried_wood
                + len(self.spare_tools) + len(self.spare_hides))

    @property
    def exhausted(self) -> bool:
        """With no stamina left, it can only rest."""
        return self.species != "plant" and self.stamina <= 0

    @property
    def aloft_at_sea(self) -> bool:
        """A flyer over the sea, where it can't rest."""
        return self.terrain == "avian" and self.species != "plant" and self.wet

    def fatigue(self, cost: float) -> float:
        """What tiring by `cost` takes from it: at the day's pace, and an amphibious animal's AMPHIBIOUS_FATIGUE
        times as much."""
        cost *= stamina_pace()
        return cost * AMPHIBIOUS_FATIGUE if self.terrain == "amphibious" else cost

    @cached_property
    def climate(self) -> tuple[int, bool, bool]:
        """Its home temperature, and whether it tolerates heat and cold."""
        return decode_climate(self.dna)

    def climate_steps(self, here: float) -> float:
        """How many steps a temperature is from home, part steps while the weather turns; a hide keeps out HIDE_WARMTH of cold."""
        if self.hide and here > self.climate[0]:
            return max(0.0, here - self.climate[0] - HIDE_WARMTH)
        return abs(here - self.climate[0])

    def exposure_share(self, here: float) -> float:
        """The share of exposure's penalties it suffers here: HARDINESS for an animal tolerant of
        heat where it is hotter than home, or of cold where it is colder; FRAILTY for one tolerant
        of the other; otherwise all of them. Plants tolerate nothing."""
        home, heat, cold = self.climate
        if self.species == "plant" or here == home:
            return 1.0
        if (cold if here > home else heat):
            return HARDINESS
        if (heat if here > home else cold):
            return FRAILTY
        return 1.0

    @property
    def profile(self) -> dict[str, float]:
        """Current temperament and physical traits, keyed by trait name."""
        return {**self.mind, **{trait: float(value) for trait, value in self.body.items()
                                if trait != "species"}}

    @property
    def feeble(self) -> bool:
        """In its infancy, the first FEEBLE_YOUTH of its lifespan, or its old age, past AGEING of it, an animal
        is feeble: its body traits and health are at FEEBLE_SHARE. Plants never are."""
        if self.species == "plant":
            return False
        return self.age < self.infancy or self.age > AGEING * self.lifespan

    @property
    def infancy(self) -> float:
        """How long its infancy lasts, in turns: FEEBLE_YOUTH of its lifespan (a predator's PREDATOR_INFANCY as long, a
        grazer's GRAZER_INFANCY), the smallest SMALL_MATURITY of that, the larger more of it."""
        maturity = SMALL_MATURITY + (1 - SMALL_MATURITY) * share(int(self.body["size"]))
        part = {"predator": PREDATOR_INFANCY, "grazer": GRAZER_INFANCY, "omnivore": OMNIVORE_INFANCY}.get(self.species, 1.0)
        childhood = 1 + BRAIN_CHILDHOOD * self.inborn["intellect"] / TRAIT_MAX  # a bigger brain's longer childhood
        return FEEBLE_YOUTH * part * maturity * self.lifespan * childhood

    @property
    def infant(self) -> bool:
        """Whether it is an animal in its infancy: the first FEEBLE_YOUTH of its lifespan, a predator's PREDATOR_INFANCY
        as long."""
        if self.species == "plant":
            return False
        return self.age < self.infancy

    def trait(self, name: str) -> int:
        """A body trait as it is now: its genes' value, or FEEBLE_SHARE of it while feeble; an avian animal's size,
        weapons and armour AVIAN_BODY of that."""
        value = int(self.body[name])
        if name == "species":
            return value
        value = int(value * FEEBLE_SHARE) if self.feeble else value
        if self.terrain == "avian" and self.species != "plant" and name in ("size", "weapons", "armour"):
            value = int(value * AVIAN_BODY)
        return value

    def physique(self, trait: str) -> float:
        """A body trait, as it is now, as a share of its full range."""
        return share(self.trait(trait))

    @property
    def intelligence(self) -> float:
        """Its intellect now, as a share of the full range, as it counts in all it does: a predator's
        PREDATOR_INTELLIGENCE times over, up to the full range."""
        return min(1.0, self.feeling("intellect") * (PREDATOR_INTELLIGENCE if self.species == "predator" else 1.0))

    @property
    def fearfulness(self) -> float:
        """Its fear, as its effects feel it: a predator's PREDATOR_FEAR as much, and less the hungrier it is; and
        GEAR_COURAGE the less for each of a weapon or bow in hand and armour worn."""
        return (self.feeling("fear") * (PREDATOR_FEAR * self.unafraid if self.species == "predator" else 1.0) *
                (1 - GEAR_COURAGE * self.gear_held))

    @property
    def rank_factor(self) -> float:
        """Its leader's bonuses, by its rank."""
        return 1 + RANK_BONUS * max(0, self.rank - 1)

    @property
    def wielding(self) -> bool:
        return bool(self.weapon) or self.bow_uses > 0

    @property
    def wearing(self) -> bool:
        return bool(self.armour_worn)

    @property
    def gear_held(self) -> int:
        """A weapon or bow in hand, and armour worn."""
        return int(self.wielding) + int(self.wearing)

    def has_tool(self, kind: int) -> bool:
        """In hand or carried: either serves for crafting."""
        return self.weapon == kind or any(tool[0] == kind for tool in self.spare_tools)

    @property
    def any_tool(self) -> bool:
        return bool(self.weapon) or bool(self.spare_tools)

    @property
    def any_hide(self) -> bool:
        return self.hide > 0 or bool(self.spare_hides)

    @property
    def unafraid(self) -> float:
        """The share of its fear's effects hunger leaves a predator: all when fed, falling with its hunger
        to none as it starves; any other animal feels them all."""
        return max(0.0, 1 - self.hunger / 100) if self.species == "predator" else 1.0

    @property
    def scavenger(self) -> float:
        """How much a carrion-eater it is: 0 up to the middle of its carrion trait's range, rising to 1 at the top."""
        return max(0.0, 2 * self.physique("carrion") - 1)

    @property
    def herd_instinct(self) -> float:
        """How strongly it herds: the lower of its current empathy and patience, 0 to 1."""
        return min(self.feeling("empathy"), self.feeling("patience"))

    def value(self, kind: int) -> float:
        """What a joy of that kind is worth to it, times (see VALUE_KINDS)."""
        return max(0.0, min(VALUE_MAX, self.values[kind] * (1.0 + self.taught[kind])))

    def feeling(self, trait: str) -> float:
        """A temperament trait, as it is now, as a share of its full range. The feeble are drawn out of themselves, the old
        thrice as patient and twice as curious and infants twice as curious, each of a half plus the trait, up to 1."""
        value = share(self.mind[trait])
        if trait == "fear" and self.surge > 0:  # emboldened (see SURGE_BOLD)
            return value * (1.0 - max(0.0, min(1.0, SURGE_BOLD * self.surge)))
        if trait == "curiosity" and self.feeble:
            return min(1.0, 2.0 * (0.5 + value))
        if trait == "patience" and self.feeble and not self.infant:
            return min(1.0, 3.0 * (0.5 + value))
        return value

    @property
    def max_health(self) -> float:
        """Its full health: by its size, and FEEBLE_SHARE of that while feeble."""
        return (60.0 + 90 * self.physique("size")) * (FEEBLE_SHARE if self.feeble else 1.0)

    @property
    def metabolism(self) -> float:
        """Metabolic rate: fast in small bodies, slow in large ones."""
        return _metabolism(self.physique("size"))

    @property
    def stomach(self) -> float:
        """How much food the body holds: hunger is a share of it, so food needs grow with size."""
        smallest, largest = STOMACH
        return smallest + (largest - smallest) * self.physique("size")

    @property
    def burn(self) -> float:
        """Hunger gained each turn, as a share of its stomach: a faster metabolism, and a stronger,
        faster, better-armed body, empty it sooner, and so does a cleverer animal's brain (Brain cost)."""
        body = self.metabolism * (0.45 + 0.18 * self.physique("strength") + 0.24 * self.physique("speed")
                                  + 0.12 * (self.physique("weapons") + self.physique("armour")))
        if self.species == "plant":
            return body
        body *= 1 + SIZE_HUNGER * self.physique("size") ** 2  # a large body is hungry work (Size hunger)
        cost = BRAIN_COST * (PREDATOR_BRAIN_COST if self.species == "predator" else 1.0)
        thinking = self.inborn["intellect"] / TRAIT_MAX
        if brain_genes(self.dna) != (0, 0):
            thinking += brain_size_cost(self.dna)  # a brain its genes made bigger or smaller
        burn = body * max(0.0, 1 + cost * thinking)
        return burn * (1 + FLIGHT_HUNGER) if self.terrain == "avian" else burn  # flight is hungry work

    @property
    def brain_load(self) -> float:
        """What its brain adds to its burn once grown, a share (Brain cost)."""
        if self.species == "plant":
            return 0.0
        thinking = self.inborn["intellect"] / TRAIT_MAX
        if brain_genes(self.dna) != (0, 0):
            thinking += brain_size_cost(self.dna)
        return BRAIN_COST * (PREDATOR_BRAIN_COST if self.species == "predator" else 1.0) * thinking

    def burn_now(self) -> float:
        """A turn's burn as it is now: an infant's brain is still growing, its cost rising from none at birth to the
        full amount at the end of its infancy."""
        load = self.brain_load
        if load == 0 or not self.infant:
            return self.burn
        grown = max(0.0, 1 + load)
        if grown == 0:
            return self.burn
        return self.burn * max(0.0, 1 + load * min(1.0, self.age / self.infancy)) / grown

    @property
    def might(self) -> float:
        """Fighting strength: its strength trait and, strongly, its size."""
        return (1 - SIZE_IN_MIGHT) * self.physique("strength") + SIZE_IN_MIGHT * self.physique("size")

    @property
    def toughness(self) -> float:
        """How well its body turns blows: its armour trait and, strongly, its size."""
        return (1 - SIZE_IN_MIGHT) * self.physique("armour") + SIZE_IN_MIGHT * self.physique("size")

    def nourish(self, food: float, meat: bool = False) -> None:
        """Eat: the same food fills a small stomach more than a large one. Meat is kept track of, as it
        lasts longer."""
        eased = self.relieve(food / self.stomach)
        if meat:
            self.meat_fill += eased

    def relieve(self, amount: float) -> float:
        """Ease its hunger by an amount, eating, and take SATED_JOY's pleasure in what was eased. Returns
        what was eased."""
        eased = min(self.hunger, amount)
        self.hunger -= eased
        self.reward += SATED_JOY * eased / 100
        return eased

    def digest(self, burn: float) -> float:
        """The hunger a turn's burn brings: the share of its fullness that is meat empties at MEAT_DIGESTION of
        the rate, so a meal of meat keeps it fed longer."""
        fullness = 100 - self.hunger
        self.meat_fill = min(self.meat_fill, max(0.0, fullness))
        meat = self.meat_fill / fullness if fullness > 0 else 0.0
        self.meat_fill = max(0.0, self.meat_fill - burn * meat * MEAT_DIGESTION)
        return burn * (1 - meat * (1 - MEAT_DIGESTION))

    @property
    def space(self) -> int:
        """The spaces of a square it takes: 1 + its size."""
        return 1 + self.trait("size")

    def heal(self, share: float) -> None:
        """Heal a share of the health pool, faster with a faster metabolism."""
        self.health = min(self.max_health, self.health + self.max_health * share * self.metabolism)

    @property
    def steps(self) -> int:
        """Cells moved a step from where it stands: 1 to 4 by speed, and half as many again for grazers; for the
        amphibious on land, AMPHIBIOUS_SPEED of that, at least one."""
        steps = 1 + self.trait("speed") * 3 // TRAIT_MAX
        steps = int(steps * GRAZER_SPEED + 0.5) if self.species == "grazer" else steps
        if self.terrain == "amphibious" and self.species != "plant" and not self.wet:
            steps = max(1, int(steps * AMPHIBIOUS_SPEED + 0.5))
        return steps

    @property
    def grazing(self) -> float:
        """How much of the food in grass nourishes it: grazers more than all, omnivores half."""
        return GRAZING.get(self.species, 0.0)

    @property
    def browsing(self) -> float:
        """How much of the food in plants nourishes it: grazers more than all, omnivores three quarters."""
        return BROWSING.get(self.species, 0.0)

    @property
    def sight(self) -> int:
        return 2 + SIGHT_PER_TRAIT * self.trait("sight")

    @cached_property
    def genes(self) -> dict[str, float]:
        """Its brain's inputs for its genome: its ring's and dot's traits and its climate genes."""
        return gene_senses(self.dna)

    @property
    def lifespan(self) -> float:
        """Expected turns of life, plant or animal: a slower metabolism, that is a larger body,
        lives longer. It is its genes' body that counts, feeble or not."""
        shortest, middle, longest = LIFESPAN_YEARS
        fastest, slowest = METABOLISM
        slowing = (fastest - _metabolism(share(int(self.body["size"])))) / (fastest - slowest)  # 0 at the fastest metabolism, 1 the slowest
        if slowing <= 0.5:
            years = shortest + (middle - shortest) * (2 * slowing)
        else:
            years = middle + (longest - middle) * (2 * slowing - 1)
        return years * YEAR_LENGTH

    @property
    def breeding_cost(self) -> float:
        """Hunger it pays to breed: less the more fertile it is, and HUNTER_BREEDING_COST of that for a hunter,
        GRAZER_BREEDING_COST for a grazer; less again while its species is scarce (cost_share)."""
        hunter = (HUNTER_BREEDING_COST if self.species in ("omnivore", "predator")
                  else GRAZER_BREEDING_COST if self.species == "grazer" else 1.0)
        return (BREEDING_COST_MOST - 15 * self.physique("fertility")) * hunter * self.cost_share

    @property
    def can_breed(self) -> bool:
        """In heat, not frail (neither an infant nor old: feeble), rested, not carrying young, and able to pay for breeding
        with energy to spare."""
        return (self.in_heat and not self.feeble and self.cooldown == 0 and not self.womb
                and self.hunger + self.breeding_cost <= 100 - BREED_RESERVE)

    @property
    def digestion(self) -> float:
        """How much of the meat in carrion nourishes it."""
        return 0.2 + 0.8 * self.physique("carrion")

    @property
    def alive(self) -> bool:
        """Full hunger doesn't kill at once: it wears its health away (STARVING_DAMAGE)."""
        return self.health > 0

    @property
    def dot_color(self) -> tuple[int, int, int]:
        return color_from_word(mind_word(self.dna))

    @property
    def ring_color(self) -> tuple[int, int, int]:
        return color_from_word(body_word(self.dna))

    @property
    def social_color(self) -> tuple[int, int, int]:
        return color_from_word(social_word(self.dna))

    @property
    def brain_bytes(self) -> int:
        """The memory its brain, and those of the young it carries, take."""
        return sum(brain.nbytes for brain in (self.brain, *(young[2] for young in self.womb)) if brain is not None)

    def copy(self) -> Bitzkey:
        return replace(self, brain=self.brain.copy() if self.brain else None, mind=self.mind.copy(),
                       trail=list(self.trail), memories=list(self.memories),
                       womb=[(dna, dict(mind), brain.copy() if brain else None, energy, generation, father)
                             for dna, mind, brain, energy, generation, father in self.womb])


def echo_odds(odds: dict, favoured: int, first: int, last: int) -> dict:
    """Echo: among the odds of `first` to `last` (the five sounds of a place), `favoured` made readier, as if valued ECHO
    higher, their share of the odds kept; the others' odds untouched. As the C++ version's."""
    boost = math.exp(min(50.0, ECHO / CALL_TEMPERATURE))
    mass = sum(chance for output, chance in odds.items() if first <= output <= last)
    raised = {output: chance * boost if output == favoured else chance for output, chance in odds.items()}
    total = sum(chance for output, chance in raised.items() if first <= output <= last)
    if total <= 0:
        return odds
    return {output: chance * mass / total if first <= output <= last else chance for output, chance in raised.items()}


def call_tag(caller: Bitzkey, hearer: Bitzkey) -> list[float]:
    """The tag a call carries, as a hearer reads it (VOICE_SENSES): how alike each of the caller's three colours (ring, dot,
    social background) is to the hearer's own, each as red, green and blue, 0 to 1, then its pitch (mostly its size, the
    larger the lower, shaded by its voice gene), harshness (half its aggression, half its hunger and hurt) and urgency (how
    stirred it was as it called). As the C++ version's."""
    words = (body_word(caller.dna), mind_word(caller.dna), social_word(caller.dna))
    own = (body_word(hearer.dna), mind_word(hearer.dna), social_word(hearer.dna))
    likeness = [1 - colour_difference(word, mine) for word, mine in zip(words, own)]
    colours = [part / 255 for word in words for part in color_from_word(word)]
    pitch = 0.75 * (1 - caller.physique("size")) + 0.25 * decode_voice(caller.dna) / VOICE_MAX
    condition = 0.5 * min(100.0, caller.hunger) / 100 + 0.5 * (1 - max(0.0, caller.health) / caller.max_health)
    harshness = max(0.0, min(1.0, 0.5 * caller.feeling("aggression") + 0.5 * condition))
    return [*likeness, *colours, pitch, harshness, caller.call_urgency]


def litter_size(parents: Sequence[tuple[int, int]]) -> int:
    """Young per birth, before space limits it, from each parent's (litter trait, size): a high
    litter trait and a small body both make for bigger litters, and the smallest bodies have
    SMALL_LITTERS times as many, falling evenly to the usual for the largest."""
    smallest, largest = LITTER_RANGE
    tendency = sum((1 - LITTER_SIZE_WEIGHT) * share(litter) + LITTER_SIZE_WEIGHT * (1 - share(size))
                   for litter, size in parents) / len(parents)
    litter = smallest + int(tendency * (largest - smallest) + 0.5)
    small = 1 - sum(share(size) for _, size in parents) / len(parents)
    litter = int(litter * (1 + (SMALL_LITTERS - 1) * small) + 0.5)
    return litter


def remove_stale_histories() -> None:
    """Clear away history folders that earlier versions left among the temporary files, once they are
    STALE_HISTORY_HOURS old, so they don't go on filling the disk."""
    cutoff = time.time() - STALE_HISTORY_HOURS * 3600
    for folder in Path(tempfile.gettempdir()).glob(HISTORY_PREFIX + "*"):
        try:
            if folder.is_dir() and folder.stat().st_mtime < cutoff:
                shutil.rmtree(folder, ignore_errors=True)
        except OSError:
            pass


class Death(NamedTuple):
    """A death: its cause, the dead Bitzkey's species and the turn, and, when something killed it, the killer's
    identifier and species and what the killer was doing (hunting, attacking, defending, browsing, uprooting, or
    spines: struck, its spines killed its attacker)."""
    cause: str
    species: str
    turn: int
    killer: int | None = None
    killer_species: str | None = None
    activity: str | None = None
    age_days: int = -1  # how many days it lived; -1 unknown


def hope_for_untried(agent: Bitzkey, valued: list[float], options: list[int]) -> list[float]:
    """Hope for what it has never done: an option it has never taken in its life valued at least at UNTRIED_HOPE of the
    average of those it has, since a brain learns an action's worth only by taking it, and one never taken stays valued at
    next to nothing. As the C++ version's."""
    if UNTRIED_HOPE <= 0:
        return valued
    tried = [valued[option] for option in options if agent.last_tried.get(ACTIONS[option], 0)]
    if not tried:  # nothing to hope by: all is new to it
        return valued
    total = 0.0
    for value in tried:  # summed in order, as the C++ version's
        total += value
    hoped = UNTRIED_HOPE * total / len(tried)
    valued = list(valued)
    for option in options:
        if not agent.last_tried.get(ACTIONS[option], 0):
            valued[option] = max(valued[option], hoped)
    return valued


def add_instincts(agent: Bitzkey, valued: list[float], options: list[int], hunger: float, hungriest_young: float) -> list[float]:
    """Its instincts, on top of what its brain values its `options` at: to hunt and feast, the mating call, a scavenger's
    craving, loyalty to its herd, an infant's to its kind, and a parent's to feed its young (the hungriest that hungry).
    As the C++ version's."""
    valued = list(valued)
    if agent.species == "predator":  # the instinct to hunt, on top of what its brain has learnt
        urge = HUNTING_INSTINCT * min(1.0, hunger / 100)
        valued = [value + urge if action in (HUNT, ATTACK) else value for action, value in enumerate(valued)]
        valued[FEAST] += BLOODLUST  # bloodlust: a fresh kill in sight is hard to pass by
    call = MATING_CALL if agent.species == "predator" else OMNIVORE_MATING_CALL if agent.species == "omnivore" else 0.0
    if agent.generation == 0:  # the first of a world, their brains untrained, have an instinct to breed besides
        call += FIRST_BREEDING_INSTINCT
    if call and agent.can_breed:  # the mating call: to breed if it can, else to court a mate it seeks
        if BREED in options or BLIND_BREEDING <= 0:  # blind: no seeking a mate it cannot see is ready
            valued[BREED if BREED in options else COURT] += call
    scavenger = agent.scavenger
    valued[SCAVENGE] += CARRION_CRAVING * scavenger  # a carrion-eater's craving
    valued[HUNT] -= CARRION_AVERSION * scavenger  # and its aversion to killing for itself
    valued[ATTACK] -= CARRION_AVERSION * scavenger
    valued[HERD] += LOYALTY_PULL * agent.feeling("loyalty")  # loyalty: keeping to its herd
    valued[ACTIONS.index("offer")] += SOCIABLE_TRADE * agent.feeling("sociability")  # sociability: trading
    if agent.infant:  # an infant keeps close to its kind
        valued[HERD] += INFANT_HERDING
    if FEED_YOUNG in options:
        # The instinct to feed its hungry young: closing on the best of its other options, however much those are worth.
        others = [valued[option] for option in options if option != FEED_YOUNG]
        gap = max(0.0, max(others) - valued[FEED_YOUNG]) if others else 0.0
        valued[FEED_YOUNG] += PARENTAL_INSTINCT * (0.5 + agent.feeling("empathy")) * hungriest_young / 100 * gap
    return valued


class Simulation:
    rift: dict = {}  # until a world sets its own, for what __init__ reads before it gets there (see DROUGHT_YEARS)
    _river_version = 0

    def __init__(self, width: int = GRID_SIZE, height: int = GRID_SIZE,
                 population: int = INITIAL_POPULATION, seed: int | None = None,
                 grass_density: float = GRASS_DENSITY, imported: Sequence[Imported] = (),
                 population_cap: int | None = None, mind_mutation: float = 100 * MIND_MUTATION_CHANCE,
                 body_mutation: float = 100 * BODY_MUTATION_CHANCE, year_length: int | None = None,
                 ocean: float = 0.0, pregrowth: int = 0):
        """Spawn `population` random Bitzkeys in groups sharing a genome, plus a group for each
        `imported` Bitzkey, whose members all start with copies of its saved brain if it has one.
        `population_cap` limits living animals; None leaves crowding alone to limit them.
        `mind_mutation` and `body_mutation` are the percent chances that a birth mutates the
        child's mind or body. `year_length` is the turns in a year, for the seasons and lifespans;
        like the advanced rules, it holds for the whole program while the world runs. `ocean` is the percent of the
        map under the sea, laid out by the seed; none unless asked for (a new world's setup offers DEFAULT_OCEAN)."""
        global YEAR_LENGTH
        year_length = DEFAULT_YEAR_LENGTH if year_length is None else year_length
        if year_length < 4:
            raise ValueError("A year must be at least 4 turns.")
        YEAR_LENGTH = self.year_length = year_length
        if width < 10 or height < 10:
            raise ValueError("World dimensions must both be at least 10 cells.")
        if population < 0:
            raise ValueError("Population cannot be negative.")
        if not 0 <= grass_density <= 100:
            raise ValueError("Grass density must be between 0 and 100 percent.")
        if not (0 <= mind_mutation <= 100 and 0 <= body_mutation <= 100):
            raise ValueError("Mutation chances must be between 0 and 100 percent.")
        if not 0 <= ocean <= 100:
            raise ValueError("The sea must cover between 0 and 100 percent.")
        self.width = width
        self.height = height
        self.random = random.Random(seed)
        self.ocean = ocean
        self.sea_map = bytearray()  # 1 for each square under the sea, row by row; empty without sea
        if ocean > 0:
            self._make_sea(ocean, random.SystemRandom().getrandbits(64) if seed is None else seed)
        self.insights = Insights()
        # Who was alive, over the last GRAPH_TURNS turns, for the colour graph.
        self.census = Census()
        # The genome of every Bitzkey spawned from lineage_first on, by identifier, so the graph can
        # colour and export Bitzkeys long gone; those before it are off the graph and forgotten.
        self.lineage: dict[int, int] = {}
        self.lineage_first = 0
        # Each death, by the dead Bitzkey's identifier: back to the graph's start, for the graph and the death report.
        self.death_records: dict[int, Death] = {}  # each death of the last RECENT_DEATH_TURNS turns
        self.death_tally = DeathTally()  # every death since the world began, counted
        self._death_order: deque[tuple[int, int]] = deque()  # (turn, identifier) of each death, oldest first
        self.turn = 0
        # Since the world began or was loaded: words taken into lexicons, and how (see LEXICON_SIZE).
        self.lexicon_tally = defaultdict(lambda: dict.fromkeys(("agreed", "witnessed", "inherited", "confirmed", "overridden", "refused", "confided"), 0))
        self.message_tally: dict = {}
        self.gossip_tally = defaultdict(lambda: dict.fromkeys(("heard", "ill", "hearsay", "shift"), 0))  # see GOSSIP
        self.deed_tally = defaultdict(lambda: dict.fromkeys(("agreed", "witnessed", "inherited", "confirmed", "overridden", "refused", "confided"), 0))
        self.initiative_tally = {}  # see BABBLE and ANSWERED_JOY
        self.name_tally = defaultdict(lambda: dict.fromkeys(("agreed", "witnessed", "inherited", "confirmed", "overridden", "refused", "named_at_birth"), 0))
        self.deaths = 0
        self.death_causes: dict[str, dict[str, int]] = {}  # every death so far, by species and then cause
        self.next_identifier = 0
        self.agents: list[Bitzkey] = []
        self._cells: dict[tuple[int, int], list[Bitzkey]] = {}
        self._carrion: dict[tuple[int, int], list[Bitzkey]] = {}
        self._kills: dict[tuple[int, int], list[Bitzkey]] = {}  # fresh kills, by cell
        self._population = 0
        self.population_cap = population_cap
        self.mind_mutation = mind_mutation / 100
        self.body_mutation = body_mutation / 100
        self._plants = 0
        # Seeds waiting where they fell for the temperature they can grow in: (x, y, genome,
        # generation, turn sown).
        self.seeds: list[tuple[int, int, int, int, int]] = []
        self.sowers: dict[tuple[int, int, int], int] = {}  # the animal that sowed each seed, by its x, y and turn sown
        self._climate: list[float] = []
        self._growth: list[float] = []      # each row's share of medium, where grass grows
        self._band_of_row: list[int] = []   # the climate band each row lies in, top to bottom
        self._home_band: list[list[int]] = []  # by home temperature and row: the home band nearest
        self._band_grass: list[float] = []  # the grass standing in each band, in tufts
        self._band_plants: list[int] = []   # the plants in each band, and the grazers at home there,
        self._band_grazers: list[int] = []  # as the cells were last indexed
        self._band_prey: list[int] = []       # the prey in each band, and the predators at home there, likewise
        self._band_predators: list[int] = []
        self._band_omnivores: list[int] = []       # the omnivores at home in each band, and what they hunt there:
        self._band_omnivore_prey: list[int] = []   # grazers and predators
        self._living: Counter[str] = Counter()  # the living of each species, as the cells were last indexed
        self._grass_rows: list[int] = []    # the rows where grass grows at all
        self._grass_reach: list[float] = []  # their growth added up, row by row, for sowing
        self._update_climate()
        self.grass: dict[tuple[int, int], int] = {}
        self.meat_piles: dict[tuple[int, int], int] = {}  # the portions lying on each square with any
        self.fruit_piles: dict[tuple[int, int], int] = {}
        self.stone_piles: dict[tuple[int, int], int] = {}  # materials, which never spoil
        self.bone_piles: dict[tuple[int, int], int] = {}
        self.wood_piles: dict[tuple[int, int], int] = {}
        self.stones_scattered = False
        self.sites: dict[tuple[int, int], int] = {}  # units in each unfinished shelter
        self.works: dict[tuple[int, int], list[int]] = {}  # each bow or wagon begun: [craft, stone, bone, wood, hide, turn last worked]
        self.shelters: set[tuple[int, int]] = set()
        self.relief: dict[tuple[int, int], int] = {}  # each ridge (1) and thicket (2) square (see TERRAIN_RIDGES)
        self.relief_grown = False
        # Disasters (see DROUGHT_YEARS): each crevasse or river square, the turn it opened; the turn a drought ends; its
        # doomed plants and a tremor's trees to fall, (identifier, turn), latest first; each disaster begun.
        self.rift: dict[tuple[int, int], int] = {}
        self.drought_ends = -1
        self.doomed: list[tuple[int, int]] = []
        self.toppling: list[tuple[int, int]] = []
        self.disasters: list[dict] = []
        self._river_version = 0
        self.caches: dict = {}  # hidden stores by square: meat, fruit, maker, turn, watched, watchers (see CACHE_SPOIL)
        self.windfalls: list[list] = []  # those lying: x, y, kind, turn, eaters, told eaters
        self.windfall_tally = {"made": 0, "gone": 0, "found": 0, "eaters": 0, "told_eaters": 0, "told": 0, "told_of_windfalls": 0}
        # How told places ended, since loaded (see _settle_told), as the C++ version's FollowTally.
        self.follow_tally = dict.fromkeys(("ended", "arrived", "gone_first", "lapsed", "replaced", "died", "came_nearer", "from_steps",
                                           "closest_steps", "windfall_ended", "windfall_arrived", "windfall_came_nearer"), 0)
        self.wagons: list[list] = []  # every wagon made: [x, y, its hitcher or -1, what it holds beyond its hitcher's own load]
        self.parked: dict[tuple[int, int], list[int]] = {}  # the wagons no one drags, by their squares
        self.arable: set[tuple[int, int]] = set()  # worked land
        self.tended: dict[tuple[int, int], int] = {}  # the turn each worked square was last tended
        self.roads: set[tuple[int, int]] = set()
        self.fertilized: set[tuple[int, int]] = set()  # worked land fed crushed bone, until a seed sprouts there
        self.fights: list[list] = []  # each [taker, owner, possession, taken], changed only between turns
        self.realms: dict[int, Realm] = {}  # the colour groups, by identifier
        self.lands: list[list[list]] = []  # each land square's two claims, [group, hold], row by row; empty with no lands
        self.land_patch, self.land_columns = 0, 0
        self.wars: list[list[int]] = []  # each [first, second, first_kills, second_kills, since]
        self.welcome: set[tuple[int, int]] = set()  # (owner, guest): groups an owner of land welcomes, as of the last count
        self._leaders = 0  # recognised at the last count
        self.next_realm = 0
        self._cuts: dict[str, tuple[float, float, float]] = {}  # each species' envy, take and give cuts, ranked each turn
        self._fights_begun: list[list] = []
        self.promise_tally: dict = {}  # words given, by the speaker's species: kept, broken, judged (see PROMISE_TURNS); since load
        self.road_work: dict[tuple[int, int], int] = {}  # turns laid on each unfinished road
        self.site_turns: dict[tuple[int, int], int] = {}  # the turn each site was last built on
        self.site_stone: dict[tuple[int, int], int] = {}  # how many of a site's units are stone, the rest wood
        self.cooked_meat_piles: dict[tuple[int, int], int] = {}
        self.cooked_fruit_piles: dict[tuple[int, int], int] = {}
        self.fires: dict[tuple[int, int], tuple[int, int]] = {}  # each lit square's: the turn it goes out, who lit it
        self.cooked_on: dict[tuple[int, int], int] = {}  # the turn each square's fire was last cooked on
        self.gear_piles: dict[str, dict[tuple[int, int], int]] = {kind: {} for kind in GEAR_KINDS}
        self.gear_wear: dict[tuple[int, int, str], int] = {}  # the wear in each pile, shared out as it is taken
        self._any_piles = False  # as last indexed, so that an empty map isn't searched
        self.pile_turns: dict[tuple[int, int, bool], int] = {}  # the turn of each pile's last drop: (x, y, is it meat)
        self._grazer_centres: list[tuple[int, int]] = []  # where a new world's grazer and hunter groups were centred
        self._hunter_centres: list[tuple[int, int]] = []
        initial_grass = round(width * height * grass_density / 100)
        self._initial_grass = initial_grass  # what grows back each turn is a share of it
        self.grass_regrowth = initial_grass * GRASS_REGROWTH
        self._sow(initial_grass)
        self.scatter_stones()
        if population > 0:
            self.grow_relief()  # a world to live in; a bare one, as in tests, has none unless set
        self._witnessed: list[tuple] = []
        if population > 0:  # the plants first, and `pregrowth` turns' head start, uncounted; then the animals
            self._spawn_biomes(plants=True)
            if pregrowth > 0:
                self._pregrow(pregrowth)
        species, sizes = self._starting_groups(population)  # animals: the plants start in the biomes
        for group, size in enumerate(sizes):
            self._spawn_group(make_dna(species[group], self.random), size, native=True)
        if population > 0:
            self._spawn_biomes(plants=False)
        for bitzkey in imported:
            self._spawn_group(bitzkey.dna, self.random.randint(*SPAWN_GROUP), bitzkey.brain, bitzkey.mind)
        for agent in self.agents:  # the first of a world are grown: just past their infancy, at full health
            if agent.species != "plant":
                agent.age = math.ceil(agent.infancy)
                agent.health = agent.max_health
        # What herd-mates saw this turn, to learn from at its end: (observer, senses, choice, outcome, rate).
        self._witnessed: list[tuple] = []
        self._take_census()

    def _make_sea(self, ocean: float, seed: int) -> None:
        """Lay out the sea over `ocean` percent of the map, from its own stream of `seed`, so the world's own draws
        are left as they were: value noise in octaves, each twice as fine and half as strong as the last, wrapping
        round east and west, and the lowest of it sea."""
        rng = random.Random(seed ^ 0x5EA5EA5EA5EA5EA5)
        width, height = self.width, self.height
        level = [0.0] * (width * height)
        columns = max(2, int(1 / CONTINENT_BREADTH + 0.5))
        rows = max(1, int(columns * height / width + 0.5))
        strength = 1.0
        for octave in range(4):
            across, down = columns << octave, rows << octave
            lattice = [rng.random() for _ in range(across * (down + 1))]
            for y in range(height):
                fy = (y + 0.5) / height * down
                j = min(down - 1, int(fy))
                t = fy - j
                ty = t * t * (3 - 2 * t)
                for x in range(width):
                    fx = (x + 0.5) / width * across
                    i = int(fx)
                    t = fx - i
                    tx = t * t * (3 - 2 * t)
                    a, b = lattice[j * across + i % across], lattice[j * across + (i + 1) % across]
                    c, d = lattice[(j + 1) * across + i % across], lattice[(j + 1) * across + (i + 1) % across]
                    top = a + (b - a) * tx
                    bottom = c + (d - c) * tx
                    level[y * width + x] += strength * (top + (bottom - top) * ty)
            strength /= 2
        order = sorted(range(width * height), key=lambda index: (level[index], index))
        self.sea_map = bytearray(width * height)
        for index in order[:min(round(width * height * ocean / 100), width * height)]:
            self.sea_map[index] = 1

    def night_start(self) -> int:
        """The westernmost column of the night, which runs east half the map's width from it."""
        return int(-(self.turn % DAY_LENGTH) * self.width / DAY_LENGTH) % self.width  # as the C++ version divides

    def _sight_now(self, agent: Bitzkey) -> int:
        """Its sight, less out of its own hours (OFF_HOURS_SIGHT)."""
        if agent.nocturnal == self.night(agent.x):  # in its own hours
            return agent.sight
        return max(1, round(agent.sight * OFF_HOURS_SIGHT))

    def night(self, x: int) -> bool:
        """Whether a column lies in the night now: half the map, moving west a whole turn round each day."""
        return (x - self.night_start()) % self.width < self.width // 2

    def dawn(self, x: int) -> bool:
        """Whether night ended at this column this turn."""
        before = int(-((self.turn - 1) % DAY_LENGTH) * self.width / DAY_LENGTH) % self.width
        return self.turn > 0 and (x - before) % self.width < self.width // 2 and not self.night(x)

    @staticmethod
    def fruit_capacity(plant: Bitzkey) -> int:
        return max(1, int(plant.max_health / max(1.0, PLANT_BITE)))

    @classmethod
    def fruit_left(cls, plant: Bitzkey) -> int:
        return cls.fruit_capacity(plant) if plant.fruit < 0 else plant.fruit

    def _known_senses(self, agent: Bitzkey, caller: Bitzkey | None, sight: int) -> dict[str, float]:
        """Those it knows: the nearest within its sight, and whether it knows the loudest caller, as the C++ version."""
        found: dict[str, float] = {}
        nearest, regard, danger, skill = None, 0.0, 0.0, 0.0
        for known in agent.known:
            other = self.find_agent(known.identifier)
            if caller is not None and known.identifier == caller.identifier:
                found.update(caller_known=1.0, caller_regard=known.regard)
            if other is None or not other.alive or abs(other.x - agent.x) + abs(other.y - agent.y) > sight:
                continue
            if nearest is None or (abs(other.x - agent.x) + abs(other.y - agent.y)
                                   < abs(nearest.x - agent.x) + abs(nearest.y - agent.y)):
                nearest, regard, danger, skill = other, known.regard, known.danger, known.skill
        if nearest is None and agent.factions:  # none it knows in sight: the nearest of a colour it has a view of
            for other in self._nearby(agent, sight):
                faction = self._faction_of(agent, other) if other is not agent and other.alive and other.brain is not None else None
                if faction and (nearest is None or abs(other.x - agent.x) + abs(other.y - agent.y)
                                < abs(nearest.x - agent.x) + abs(nearest.y - agent.y)):
                    nearest, regard, danger, skill = other, faction.regard, faction.danger, faction.skill
        if caller is not None and "caller_known" not in found:
            found.update(caller_regard=self._regard_for(agent, caller))
        if nearest is not None:
            found.update(known_closeness=self._closeness(agent, (nearest.x, nearest.y), sight), known_regard=regard, known_danger=danger, known_skill=skill,
                         known_steps=abs(nearest.x - agent.x) + abs(nearest.y - agent.y), known_one=nearest.identifier, known_east=max(-1.0, min(1.0, (nearest.x - agent.x) / sight)),
                         known_south=max(-1.0, min(1.0, (nearest.y - agent.y) / sight)))
        return found

    def _note_entry(self, agent: Bitzkey, memory: tuple, vividness: float) -> None:
        """An experience, kept in its diary if more vivid than the faintest there, now, or there is room."""
        def faded(entry: list) -> float:
            return entry[1] * DIARY_FADING ** (self.turn - entry[2])
        while len(agent.diary) > max(0, DIARY_ENTRIES):
            agent.diary.remove(min(agent.diary, key=faded))
        if DIARY_ENTRIES <= 0 or vividness <= 0:
            return
        if len(agent.diary) < DIARY_ENTRIES:
            agent.diary.append([memory, vividness, self.turn])
            return
        weakest = min(agent.diary, key=faded)
        if faded(weakest) < vividness:
            agent.diary[agent.diary.index(weakest)] = [memory, vividness, self.turn]

    @staticmethod
    def _note_reputation(one, kind: str, rate: float) -> None:
        one.danger += rate * ((1.0 if kind == "harm" else 0.0) - one.danger)
        if kind == "skill":
            one.skill += rate * (1 - one.skill)

    def _note_deed(self, agent: Bitzkey, other: Bitzkey, deed: float, weight: float = 1.0, kind: str = "plain", regarded: bool = True,
                   faction: bool = True) -> None:
        """What `other` did to `agent`, worth `deed`, -1 to 1, noted in its regard for them."""
        known = agent.known
        least = lambda one: (max(abs(one.regard), one.danger, one.skill), one.last)
        while len(known) > max(0, ACQUAINTANCES):
            known.remove(min(known, key=least))
        if agent is not other and faction:
            self._note_faction(agent, other, deed, weight, kind, regarded)
        if ACQUAINTANCES <= 0 or agent is other:
            return
        found = next((one for one in known if one.identifier == other.identifier), None)
        if found is None:
            held = self._inherited(agent, other, self.turn)  # a child first met as its parents' child
            if len(known) >= ACQUAINTANCES:
                known.remove(min(known, key=least))
            if held is None:
                known.append(Acquaintance(other.identifier, deed * weight if regarded else 0.0, self.turn))
                self._note_reputation(known[-1], kind, weight)
                return
            known.append(held)
            found = held
        if regarded:
            found.regard += REGARD_LEARNING * weight * (deed - found.regard)
        self._note_reputation(found, kind, REGARD_LEARNING * weight)
        found.last = self.turn

    @staticmethod
    def _faction_of(agent: Bitzkey, other: Bitzkey) -> Faction | None:
        return next((one for one in agent.factions if colour_difference(one.ring, body_word(other.dna)) <= FACTION_WIDTH), None)

    def _regard_for(self, agent: Bitzkey, other: Bitzkey) -> float:
        """While it fights to take from another, those who see the fight hold it a foe, or a friend if its victim is theirs."""
        fight = self._fight_of(other.identifier)
        if fight is not None and fight[0] == other.identifier and agent.identifier != fight[1]:
            victim = self.find_agent(fight[1])
            if victim is not None and victim.alive and abs(victim.x - agent.x) + abs(victim.y - agent.y) <= agent.sight:
                return 1.0 if self._raw_regard_for(agent, victim) <= -self._foe_level(agent) else -1.0
        return self._raw_regard_for(agent, other)

    @classmethod
    def _raw_regard_for(cls, agent: Bitzkey, other: Bitzkey) -> float:
        known = next((known for known in agent.known if known.identifier == other.identifier), None)
        if known is not None:
            return known.regard
        held = cls._inherited(agent, other)
        if held is not None:
            return held.regard
        faction = cls._faction_of(agent, other)
        return faction.regard if faction else 0.0

    @staticmethod
    def _inherited(agent: Bitzkey, other: Bitzkey, turn: int = 0) -> Acquaintance | None:
        """How it holds another through its parents, at INHERITED_REGARD of how it holds them; None if it knows neither."""
        if INHERITED_REGARD <= 0 or (other.mother < 0 and other.father < 0):
            return None
        parents = [known for known in agent.known if known.identifier in (other.mother, other.father)]
        if not parents:
            return None
        share = INHERITED_REGARD / len(parents)
        return Acquaintance(other.identifier, share * sum(one.regard for one in parents), turn,
                            danger=share * sum(one.danger for one in parents), skill=share * sum(one.skill for one in parents))

    def _fight_of(self, identifier: int) -> list | None:
        """The fight it is in, if any: [taker, owner, possession, taken]."""
        return next((fight for fight in self.fights if identifier in (fight[0], fight[1])), None)

    @staticmethod
    def _foe_level(agent: Bitzkey) -> float:
        return FOE_LEVEL * (0.5 + 0.5 * (agent.feeling("empathy") + agent.feeling("sociability")))

    def _is_friend(self, agent: Bitzkey, other: Bitzkey) -> bool:
        return self._regard_for(agent, other) >= REGARD_STRONG

    def _is_foe(self, agent: Bitzkey, other: Bitzkey) -> bool:
        return self._regard_for(agent, other) <= -self._foe_level(agent)

    @staticmethod
    def _value_of(agent: Bitzkey, possession: int) -> int:
        if possession == HIDE_POSSESSION:
            return agent.hide
        if possession == WEAPON_POSSESSION:
            return 2 if agent.weapon == STONE_AXE else 1 if agent.weapon else 0
        if possession == BOW_POSSESSION:
            return 1 if agent.bow else 0
        if possession == WAGON_GOOD:
            return 1 if agent.wagon >= 0 else 0
        return 1 if agent.armour_worn else 0

    @classmethod
    def _best_possession(cls, owner: Bitzkey) -> int | None:
        """The kind of possession owner has most worth having, on the game's own scale, if any."""
        best, most = None, 0
        for possession in (HIDE_POSSESSION, WEAPON_POSSESSION, ARMOUR_POSSESSION, BOW_POSSESSION, WAGON_GOOD):
            worth = cls._value_of(owner, possession)
            if worth > most:
                best, most = possession, worth
        return best

    @classmethod
    def _better_possession(cls, taker: Bitzkey, owner: Bitzkey) -> int | None:
        """The kind of possession owner has most better than taker's, if any."""
        best, most = None, 0
        for possession in (HIDE_POSSESSION, WEAPON_POSSESSION, ARMOUR_POSSESSION, BOW_POSSESSION, WAGON_GOOD):
            more = cls._value_of(owner, possession) - cls._value_of(taker, possession)
            if more > most:
                best, most = possession, more
        return best

    def _hand_over(self, giver: Bitzkey, taker: Bitzkey, possession: int) -> None:
        """What the taker had of it falls where it stands."""
        def drop_armour(one: Bitzkey) -> None:
            if one.armour_worn:
                self._drop_gear((one.x, one.y), GEAR_KINDS[one.armour_worn + 2], one.armour_uses)
            one.armour_worn, one.armour_uses = NO_ARMOUR, 0

        had_weapon, had_armour = taker.wielding, taker.wearing
        if possession == BOW_POSSESSION:
            if taker.bow:
                self._drop_gear((taker.x, taker.y), "bow", BOW_USES - taker.bow_uses)
            taker.bow, taker.bow_uses, giver.bow, giver.bow_uses = True, giver.bow_uses, False, 0
        elif possession == HIDE_POSSESSION:  # the one worn, to the taker's pack: each wears its best (see _arrange)
            taker.spare_hides.append([giver.hide, giver.hide_armour])
            giver.hide, giver.hide_armour = 0, 0.0
        elif possession == WEAPON_POSSESSION:  # the one in hand, likewise
            taker.spare_tools.append([giver.weapon, giver.weapon_uses])
            giver.weapon, giver.weapon_uses = NO_WEAPON, 0
        elif possession == WAGON_GOOD:  # the wagon, and what it holds beyond the giver's own load
            wagon = giver.wagon
            self._unhitch(giver)
            self._unhitch(taker)
            self._hitch(taker, wagon)
        else:
            drop_armour(taker)
            taker.armour_worn, taker.armour_uses = giver.armour_worn, giver.armour_uses
            giver.armour_worn, giver.armour_uses = NO_ARMOUR, 0
        self._arrange(taker)
        self._arrange(giver)
        self._donned(taker, had_weapon, had_armour)

    def _demand(self, agent: Bitzkey, owner: Bitzkey, possession: int) -> None:
        agent.last_action = "demanded"
        if self._value_of(owner, possession) <= self._value_of(agent, possession):
            return
        if not self._follows(owner, agent) and self.random.random() < max(owner.feeling("aggression"), owner.feeling("dominance")):  # it fights for it, unless it follows the one asking
            self._fights_begun.append([agent.identifier, owner.identifier, possession, False])
            agent.last_action = "began a fight"
            return
        self._hand_over(owner, agent, possession)
        agent.last_action = "was yielded"

    def _steal(self, agent: Bitzkey, owner: Bitzkey, possession: int) -> None:
        agent.last_action = "stole"
        if self._value_of(owner, possession) <= self._value_of(agent, possession):
            return
        self._hand_over(owner, agent, possession)
        agent.thefts += 1
        self._deed_seen(agent, 0.0, owner, "theft")
        self._note_deed(owner, agent, -1.0, 2 * THEFT_DISREGARD, "plain", True)  # twice the wrong, to its victim
        if self.random.random() < max(owner.feeling("aggression"), owner.feeling("dominance")):
            self._fights_begun.append([agent.identifier, owner.identifier, possession, True])

    def _give(self, agent: Bitzkey, friend: Bitzkey, possession: int) -> None:
        agent.last_action = "gave"
        if self._value_of(agent, possession) <= self._value_of(friend, possession):
            return
        self._hand_over(agent, friend, possession)
        self._note_deed(friend, agent, 1.0, 1.0, "plain", True)  # a gift, a kindness
        agent.reward += GIVE_JOY * (0.5 + max(agent.feeling("empathy"), agent.feeling("sociability"))) * agent.value(GIFT_VALUE)

    @staticmethod
    def _holds(holder: Bitzkey, good: int) -> bool:
        if good == MEAT_GOOD:
            return holder.carried_meat + holder.cooked_meat > 0
        if good == FRUIT_GOOD:
            return holder.carried_fruit + holder.cooked_fruit > 0
        return Simulation._value_of(holder, good) > 0

    def _good_worth(self, judge: Bitzkey, holder: Bitzkey, good: int) -> float:
        """The holder's good, to the judge: its quality, as worn as it is, times the judge's need."""
        if not self._holds(holder, good):
            return 0.0
        if good in (MEAT_GOOD, FRUIT_GOOD):  # a portion, the cooked first, by the hunger it would ease the judge
            meat = good == MEAT_GOOD
            cooked = (holder.cooked_meat if meat else holder.cooked_fruit) > 0
            food = (MEAT_PORTION * judge.digestion if meat else FRUIT_PORTION * judge.browsing) * (COOKED_FOOD if cooked else 1.0)
            return min(1.0, food / judge.stomach / 100) * (0.5 + judge.hunger / 100)
        if good == HIDE_POSSESSION:  # warmth, the more the colder than home, and the prestige of the body it came from
            cold = min(1.0, max(0.0, temperature_at(judge.y, self.height, self.turn) - judge.climate[0]))
            return 0.5 * (0.5 + cold) + 0.5 * self._garb_of(holder.hide)
        if good == WEAPON_POSSESSION:
            quality = 1.0 if holder.weapon == STONE_AXE else 0.5 * (1.0 - holder.weapon_uses / GEAR_USES)
            return quality * (0.5 + judge.feeling("aggression"))
        if good == WAGON_GOOD:  # a mobile shelter and store
            return 1.0
        if good == BOW_POSSESSION:  # shots left, to one who can use them
            return (holder.bow_uses / BOW_USES if BOW_USES > 0 else 0.0) * (0.5 + judge.archery)
        return 1.0 - holder.armour_uses / GEAR_USES

    def _trade_gain(self, judge: Bitzkey, other: Bitzkey, good: int) -> float:
        """The judge taking the other's good: what it has of it falls."""
        if not self._holds(other, good):
            return 0.0
        if good in (MEAT_GOOD, FRUIT_GOOD):
            return self._good_worth(judge, other, good) if judge.load < judge.capacity else 0.0
        return self._good_worth(judge, other, good) - self._good_worth(judge, judge, good)

    def _pass_good(self, giver: Bitzkey, taker: Bitzkey, good: int) -> None:
        if good < MEAT_GOOD or good == WAGON_GOOD:
            self._hand_over(giver, taker, good)
            return
        kind = "meat" if good == MEAT_GOOD else "fruit"
        if getattr(giver, f"cooked_{kind}") > 0:
            setattr(giver, f"cooked_{kind}", getattr(giver, f"cooked_{kind}") - 1)
            setattr(taker, f"cooked_{kind}", getattr(taker, f"cooked_{kind}") + 1)
        elif getattr(giver, f"carried_{kind}") > 0:
            setattr(giver, f"carried_{kind}", getattr(giver, f"carried_{kind}") - 1)
            setattr(taker, f"carried_{kind}", getattr(taker, f"carried_{kind}") + 1)

    def _offer(self, agent: Bitzkey, owner: Bitzkey, wanted: int, offered: int) -> None:
        agent.last_action = "offered"
        if not self._holds(owner, wanted) or not self._holds(agent, offered):
            return

        def judged(judge: Bitzkey, worth: float) -> float:
            return worth + TRADE_MISJUDGE * (1.0 - judge.intelligence) * self.random.uniform(-1.0, 1.0)

        if judged(agent, self._trade_gain(agent, owner, wanted)) <= judged(agent, self._good_worth(agent, agent, offered)):
            agent.last_action = "thought better of an offer"
        elif (judged(owner, self._trade_gain(owner, agent, offered)) + (LEADER_DEFERENCE * agent.rank_factor if self._follows(owner, agent) else 0.0)
              + TRADE_WARINESS * min(0.0, self._regard_for(owner, agent))  # warier of one it thinks ill of
              <= judged(owner, self._good_worth(owner, owner, wanted))):
            agent.last_action = "was refused"
        else:
            agent_gain = self._trade_gain(agent, owner, wanted) - self._good_worth(agent, agent, offered)
            owner_gain = self._trade_gain(owner, agent, offered) - self._good_worth(owner, owner, wanted)
            self._pass_good(agent, owner, offered)
            self._pass_good(owner, agent, wanted)
            # A kindness to each that truly gained, and trade joy; a wrong to one that truly lost.
            self._note_deed(owner, agent, 1.0 if owner_gain > 0 else -1.0, TRADE_REGARD, "plain", True)
            self._note_deed(agent, owner, 1.0 if agent_gain > 0 else -1.0, TRADE_REGARD, "plain", True)
            if agent_gain > 0:
                agent.reward += TRADE_JOY * agent.value(TRADE_VALUE)
            if owner_gain > 0:
                owner.reward += TRADE_JOY * owner.value(TRADE_VALUE)
            if (HAWK_JOY > 0 and owner.hawk_call_turn >= 0 and self.turn - owner.hawk_call_turn <= HAWK_WINDOW  # hawked (see HAWK_JOY)
                    and agent.hawk_to == owner.identifier and agent.hawk_move_turn >= owner.hawk_call_turn
                    and self.turn - agent.hawk_move_turn <= HAWK_WINDOW):
                owner.sold_turn, owner.sold_gain = self.turn, owner_gain
                owner.sold_call = ((owner.habits[-1][0].copy(), list(owner.habits[-1][1]))
                                   if owner.voiced_turn == owner.hawk_call_turn and owner.habits else None)
                owner.hawked_sales += 1
                agent.bought_turn, agent.bought_gain = self.turn, agent_gain
                agent.hawked_buys += 1
                agent.hawk_to = -1
            agent.last_action = "traded"

    def _brawl(self, agent: Bitzkey, opponent: Bitzkey) -> None:
        """A turn of the fight: closer, or a blow."""
        if abs(opponent.x - agent.x) + abs(opponent.y - agent.y) > 1:
            self._move_toward(agent, opponent.x, opponent.y)
            agent.last_action = "closed in"
            return
        self._attack(agent, opponent, "fighting")
        agent.last_action = "fought"

    def _settle_help(self) -> None:
        """Help tried this turn looked at; last turn's judged: useful if the caller's stuck goal came free. As the C++ version's."""
        if HELPED_JOY <= 0 and HELPING_JOY <= 0:
            return
        for helper in self.agents:
            if helper.help_to < 0:
                continue
            caller = self.find_agent(helper.help_to)
            fresh = helper.help_turn == self.turn and not helper.help_pending
            if not helper.alive or caller is None or caller is helper or not caller.alive or caller.species != helper.species:
                helper.help_to = -1
                continue
            if fresh:
                if (caller.stuck and caller.goal_kind != NO_GOAL and caller.help_call_turn >= 0 and helper.help_turn - caller.help_call_turn <= HELP_WINDOW + 1
                        and abs(caller.x - helper.x) + abs(caller.y - helper.y) <= 1):
                    helper.help_pending, helper.help_goal_turn = True, caller.goal_turn
                else:
                    helper.help_to = -1
                continue
            if helper.help_pending and helper.help_turn == self.turn - 1:
                if not caller.stuck and caller.goal_kind != NO_GOAL and caller.goal_turn == helper.help_goal_turn:  # useful
                    caller.helped += 1
                    caller.helped_turn = self.turn
                    caller.reward += HELPED_JOY * caller.feeling("sociability") * caller.value(HELP_VALUE)
                    helper.helping += 1
                    helper.help_given[helper.help_kind] += 1
                    joy = HELPING_JOY * helper.feeling("sociability") * helper.value(HELP_VALUE)
                    helper.reward += joy
                    rate = self._learning_rate(helper)
                    if joy > 0 and rate > 0 and helper.brain is not None and helper.help_senses is not None:
                        helper.brain.learn(helper.help_senses, helper.help_deed, limited_value(joy), rate)
                    self._deed_seen(helper, 1.0, caller, "help")
                helper.help_to, helper.help_pending = -1, False
            elif helper.help_turn < self.turn - 1:
                helper.help_to = -1

    def _settle_fights(self) -> None:
        """After the turn: new fights begun, and those won, fled or ended, settled."""
        self.fights.extend(self._fights_begun)
        self._fights_begun = []
        going, won, challenges = [], [], []  # victories judged once the fight is over, so none sees a fight in them
        for fight in self.fights:
            thief, victim = self.find_agent(fight[0]), self.find_agent(fight[1])
            if thief is None or victim is None or not thief.alive or not victim.alive:
                continue
            if any(identifier in (kept[0], kept[1]) for kept in going for identifier in (fight[0], fight[1])):
                continue  # one fight at a time: any other it is in is dropped
            beaten = lambda one: one.health <= one.max_health / 2 or one.last_action in ("fled", "panicked")
            loser = victim if beaten(victim) else thief if beaten(thief) else None
            if loser is None:
                if abs(thief.x - victim.x) + abs(thief.y - victim.y) <= max(thief.sight, victim.sight):
                    going.append(fight)
                continue
            winner = thief if loser is victim else victim
            winner.fights_won += FIGHTS_WON_RATE * (1.0 - winner.fights_won)  # its record of winning (see FIGHT_DEFEAT)
            loser.fights_won -= FIGHTS_WON_RATE * loser.fights_won
            if loser is thief:
                loser.reward -= FIGHT_DEFEAT  # it began this, and misjudged it
            if fight[2] == CHALLENGE_FIGHT:  # a challenge for leadership: nothing handed over
                challenges.append((winner, loser, thief, victim))
                won.append((winner, loser))
                continue
            if loser is victim and not fight[3]:
                self._hand_over(victim, thief, fight[2])
            if loser is thief and fight[3] and self._value_of(thief, fight[2]) > self._value_of(victim, fight[2]):
                self._hand_over(thief, victim, fight[2])
            won.append((winner, loser))
        self.fights = going
        for winner, loser, challenger, leader in challenges:  # glory and shame (see CHALLENGE_GLORY)
            winner.reward += CHALLENGE_GLORY * (0.5 + winner.feeling("dominance")) * winner.value(GLORY_VALUE)
            loser.reward -= CHALLENGE_LOSS
            loser.humbled_until = self.turn + max(0, CHALLENGE_HUMBLED)
            leader.challenges_faced += 1
            if winner is challenger:
                challenger.challenges_won += 1
            else:
                leader.challenges_held += 1
            for other in self._nearby(loser, MAX_SIGHT):
                if (other is winner or not other.alive or other.brain is None or other.realm != loser.realm
                        or abs(other.x - loser.x) + abs(other.y - loser.y) > other.sight):
                    continue
                if CHALLENGE_ESTEEM > 0:
                    self._note_deed(other, winner, 1.0, CHALLENGE_ESTEEM)
                if CHALLENGE_SHAME > 0:
                    self._note_deed(other, loser, -1.0, CHALLENGE_SHAME)
        for winner, loser in won:
            self._deed_seen(winner, 0.0, loser, "victory")
            self._earn_mark(winner, loser)
            winner.last_action = "won a fight"

    @classmethod
    def _skill_held(cls, agent: Bitzkey, other: Bitzkey) -> float:
        known = next((known for known in agent.known if known.identifier == other.identifier), None)
        if known is not None:
            return known.skill
        held = cls._inherited(agent, other)
        if held is not None:
            return held.skill
        faction = cls._faction_of(agent, other)
        return faction.skill if faction else 0.0

    def _note_faction(self, agent: Bitzkey, other: Bitzkey, deed: float, weight: float, kind: str, regarded: bool) -> None:
        factions = agent.factions
        least = lambda one: (max(abs(one.regard), one.danger, one.skill), one.last)
        while len(factions) > max(0, FACTIONS):
            factions.remove(min(factions, key=least))
        if FACTIONS <= 0 or FACTION_SHARE <= 0:
            return
        found = self._faction_of(agent, other)
        if found is not None:
            if regarded:
                found.regard += REGARD_LEARNING * weight * FACTION_SHARE * (deed - found.regard)
            self._note_reputation(found, kind, REGARD_LEARNING * weight * FACTION_SHARE)
            found.last = self.turn
            return
        if len(factions) >= FACTIONS:
            factions.remove(min(factions, key=least))
        factions.append(Faction(body_word(other.dna), deed * weight * FACTION_SHARE if regarded else 0.0, self.turn))
        self._note_reputation(factions[-1], kind, weight * FACTION_SHARE)

    @staticmethod
    def _harm_felt(agent: Bitzkey, regard: float) -> float:
        if regard <= -REGARD_STRONG:
            return -GRUDGE_JOY * regard * (0.5 + agent.feeling("aggression"))
        return -GRUDGE_JOY * regard * (0.5 + agent.feeling("empathy")) if regard >= REGARD_STRONG else 0.0

    @staticmethod
    def _help_felt(agent: Bitzkey, regard: float) -> float:
        return FRIEND_JOY * regard * (0.5 + agent.feeling("empathy")) if regard >= REGARD_STRONG else 0.0

    def _heed_words(self, agent: Bitzkey, senses) -> float:
        """How it fared nearer each thing and further, learnt; and whether it heeded the word it heard last turn, and
        fittingly: what that is worth, felt now. As the C++ version's."""
        if agent.close_turn == self.turn:  # sensed again this turn: as it was judged
            return ((agent.word_reward if agent.judged_turn == self.turn else 0.0)
                    + (agent.name_reward if agent.name_judged_turn == self.turn else 0.0))
        close = [float(senses[sense]) for sense in OUTSIDE_SENSES]
        last = agent.close_turn == self.turn - 1
        if last and LEXICON_WORTH_RATE > 0:
            rate = min(1.0, LEXICON_WORTH_RATE)
            for seen in range(len(close)):
                if agent.moved[seen] > 0:
                    agent.nearer_comfort[seen] += rate * (agent.last_comfort - agent.nearer_comfort[seen])
                if agent.moved[seen] < 0:
                    agent.farther_comfort[seen] += rate * (agent.last_comfort - agent.farther_comfort[seen])
        agent.moved = [0 if not last else 1 if close[seen] > agent.was_close[seen] else -1 if close[seen] < agent.was_close[seen] else 0
                       for seen in range(len(close))]
        reward = 0.0
        if last and agent.unknown_turn == self.turn - 1:  # a call that was no word it knew: for the probe's chance alone
            agent.unknown_same = agent.unknown_deed >= 0 and agent.last_choice == agent.unknown_deed
            agent.unknown_judged_turn = self.turn
        if last and agent.meant_turn == self.turn - 1 and (agent.meant_thing >= 0 or agent.meant_by_deed):
            agent.heeded = agent.acted_good = False
            if agent.meant_thing >= 0:  # a thing meant: came nearer it, and as its life taught it
                thing = agent.meant_thing
                now, then = close[thing], agent.meant_close
                worth = agent.nearer_comfort[thing] - agent.farther_comfort[thing]
                agent.heeded = now > then
                agent.acted_good = (worth > 0 and now > then) or (worth < 0 and now < then)
            agent.judged_by_deed = agent.meant_by_deed
            agent.acted_same = agent.meant_deed >= 0 and agent.last_choice == agent.meant_deed
            dutiful = 1.0 + DUTY_FELT * (self.duty(agent) - 1.0) if agent.meant_liked and not agent.meant_for_other else 1.0  # told by one it heeds
            agent.judged_for_me = agent.meant_for_me
            agent.word_reward = LEXICON_HEED * agent.heeded + LEXICON_ACT * (agent.acted_good + dutiful * agent.acted_same)
            agent.judged_liked = agent.meant_liked
            agent.judged_turn = self.turn
            agent.judged_thing, agent.judged_deed = agent.meant_thing, agent.meant_deed
            reward = agent.word_reward
            if agent.heeded or agent.acted_same:  # it did as told: an answer (see ANSWERED_JOY)
                agent.heed_answer = agent.word_from
        if last and agent.called_turn == self.turn - 1 and agent.called_one >= 0:  # a name heard last turn: nearer that one?
            agent.name_heeded = self.one_closeness(agent, agent.called_one, self._sight_now(agent)) > agent.called_close
            agent.name_reward = LEXICON_HEED * agent.name_heeded
            agent.name_judged_turn = self.turn
            reward += agent.name_reward
            if agent.name_heeded:
                agent.heed_answer = agent.word_from
        agent.was_close, agent.close_turn = close, self.turn
        return reward

    @staticmethod
    def lexicon_capacity(agent: Bitzkey) -> int:
        """How many words it can hold (see LEXICON_SIZE). As the C++ version's."""
        return 0 if LEXICON_SIZE <= 0 else int(math.floor(LEXICON_SIZE * (1 + agent.mind["intellect"]) + 0.5))

    @staticmethod
    def concepts_capacity(agent: Bitzkey) -> int:
        """How many concept-words it can hold (see CONCEPTS_SIZE). As the C++ version's."""
        return 0 if CONCEPTS_SIZE <= 0 else int(math.floor(CONCEPTS_SIZE * (1 + agent.mind["intellect"]) + 0.5))

    @staticmethod
    def top_value_concept(agent: Bitzkey) -> int:
        best = 0
        for kind in range(1, VALUE_KINDS):
            if agent.value(kind) > agent.value(best):
                best = kind
        return PROJECT_AIMS + best

    @staticmethod
    def concept_on_mind(agent: Bitzkey) -> int:
        return agent.project_aim if agent.project_aim >= 0 else Simulation.top_value_concept(agent)

    def concept_word(self, teller: Bitzkey, idea: int):
        """Its word for the idea, or, holding none and calling this turn, its call taken as one; None if neither."""
        if CONCEPTS_SIZE <= 0 or idea < 0:
            return None
        for word in teller.concepts:
            if word[3] == idea:
                word[5] += 1
                return list(word)
        if teller.call < FIRST_CALL or teller.call_turn != self.turn:
            return None
        coined = [teller.call, teller.sounds[0], teller.sounds[1], idea, 1.0, 1]
        return coined if self.take_concept(teller, coined, 1.0) else None

    @staticmethod
    def take_concept(who: Bitzkey, word: list, regard: float, voice: int = -1) -> bool:
        room = Simulation.concepts_capacity(who)
        if room <= 0:
            return False
        if any((held[0] == word[0] and held[1:3] == word[1:3] and voice_of(held) == voice) or held[3] == word[3] for held in who.concepts):
            return False
        if len(who.concepts) >= room:  # full: it forgets the one used least
            least = min(range(len(who.concepts)), key=lambda i: who.concepts[i][5])
            del who.concepts[least]
        who.concepts.append(voiced([word[0], word[1], word[2], word[3], float(regard), 0], voice))
        return True

    @staticmethod
    def deeds_capacity(agent: Bitzkey) -> int:
        """How many deed-words it can hold (see DEEDS_SIZE). As the C++ version's."""
        return 0 if DEEDS_SIZE <= 0 else int(math.floor(DEEDS_SIZE * (1 + agent.mind["intellect"]) + 0.5))

    @staticmethod
    def names_capacity(agent: Bitzkey) -> int:
        """How many names it can hold (see NAMES_SIZE). As the C++ version's."""
        return 0 if NAMES_SIZE <= 0 else int(math.floor(NAMES_SIZE * (1 + agent.mind["intellect"]) + 0.5))

    def one_closeness(self, agent: Bitzkey, one: int, sight: int) -> float:
        """How close that one is, 0 out of sight."""
        other = self.find_agent(one) if one >= 0 else None
        if other is None or not other.alive or abs(other.x - agent.x) + abs(other.y - agent.y) > sight or not self.in_view(agent, other.x, other.y):
            return 0.0
        return self._closeness(agent, (other.x, other.y), sight)

    def one_to_point_at(self, agent: Bitzkey, prefer: int) -> int:
        """The one it would point at: `prefer` if in sight, else the nearest it holds a name for, else the nearest of its kind."""
        sight = self._sight_now(agent)
        if prefer >= 0:
            other = self.find_agent(prefer)
            if other is not None and other.alive and other is not agent and abs(other.x - agent.x) + abs(other.y - agent.y) <= sight and self.in_view(agent, other.x, other.y):
                return prefer
        named, kind, named_at, kind_at = None, None, sight + 1, sight + 1
        held = {name[3] for name in agent.names}
        for other in self._nearby(agent, sight):
            if other is agent or not other.alive:
                continue
            away = abs(other.x - agent.x) + abs(other.y - agent.y)
            if away > sight:
                continue
            if away < named_at and other.identifier in held:
                named, named_at = other, away
            if away < kind_at and other.species == agent.species:
                kind, kind_at = other, away
        return named.identifier if named is not None else kind.identifier if kind is not None else -1

    def name_at_birth(self, child: Bitzkey, mother: Bitzkey) -> None:
        """Its mother names it: her last call if no one she names has it, else another; family in sight learn it."""
        if NAMES_SIZE <= 0:
            return

        def taken(call: int, sounds: list) -> bool:
            if mother.own_call == call and list(mother.own_sounds) == list(sounds):
                return True
            return any(name[0] == call and [name[1], name[2]] == list(sounds) for name in mother.names)
        call, sounds = mother.last_call, list(mother.last_sounds)
        if call < FIRST_CALL or taken(call, sounds):  # another, by chance among every word of up to three sounds, the first free
            words = CALL_COUNT * (1 + CALL_COUNT + CALL_COUNT * CALL_COUNT)
            start = min(words - 1, int(whim(child.identifier ^ 0x4E414D, self.turn) * words))
            call = -1
            for step in range(words):
                word = (start + step) % words
                rest = word // CALL_COUNT
                tried = [-1, -1] if rest == 0 else [rest - 1, -1] if rest <= CALL_COUNT else [(rest - 1 - CALL_COUNT) // CALL_COUNT, (rest - 1 - CALL_COUNT) % CALL_COUNT]
                if not taken(FIRST_CALL + word % CALL_COUNT, tried):
                    call, sounds = FIRST_CALL + word % CALL_COUNT, tried
                    break
            if call < 0:
                return
        child.own_call, child.own_sounds = call, list(sounds)
        self.accord(mother, child, call, sounds, POINT_ONE_THING, False, child.identifier)
        self.name_tally[child.species]["named_at_birth"] += 1
        for other in self._nearby(mother, MAX_SIGHT):  # family in sight learn it
            if other is mother or other is child or not other.alive or not self._family(other, child):
                continue
            if abs(other.x - mother.x) + abs(other.y - mother.y) > other.sight:
                continue
            self.accord(other, mother, call, sounds, POINT_ONE_THING, True, child.identifier)

    def accord(self, who: Bitzkey, teacher: Bitzkey, call: int, sounds: list, thing: int, witnessed: bool = False, one: int = -1) -> None:
        """A word settled with `teacher` (or seen settled), taken into `who`'s lexicon as the rule allows; a thing
        POINT_ONE_THING is a name, `one` the one named, into its names. As the C++ version's."""
        naming, deed = thing == POINT_ONE_THING, thing == POINT_SELF_THING
        if naming or deed:
            thing = one
        room = self.names_capacity(who) if naming else self.deeds_capacity(who) if deed else self.lexicon_capacity(who)
        if (room <= 0 or call < FIRST_CALL or thing < 0 or (not naming and thing >= (len(ACTIONS) if deed else len(OUTSIDE_SENSES)))
                or who is teacher or not who.alive):
            return
        tally = (self.name_tally if naming else self.deed_tally if deed else self.lexicon_tally)[who.species]
        lexicon = who.names if naming else who.deeds if deed else who.lexicon
        kin = self._family(who, teacher)
        regard = self._regard_for(who, teacher)
        if kin:
            regard = max(regard, LEXICON_FAMILY)
        friendly = kin or any(known.identifier == teacher.identifier and known.regard > 0 for known in who.known)
        sounds = list(sounds)
        held, clash = -2.0, False
        voice = heard_voice(who, teacher)  # as the teacher said it, in its voice
        for word in lexicon:
            same_word = word[0] == call and [word[1], word[2]] == sounds and voice_of(word) == voice
            if same_word and word[3] == thing:  # as it held it: held the more surely
                word[4] = max(word[4], regard)
                word[5] += 1
                tally["confirmed"] += 1
                return
            if same_word or word[3] == thing:
                clash, held = True, max(held, word[4])
        if clash:  # only a friend or family member regarded more than whoever settled it changes its mind
            if not friendly or regard <= held:
                tally["refused"] += 1
                return
            lexicon[:] = [w for w in lexicon if not ((w[0] == call and [w[1], w[2]] == sounds and voice_of(w) == voice) or w[3] == thing)]
            tally["overridden"] += 1
        while len(lexicon) >= room:  # full: a name of the dead first, else the word used least, is forgotten
            if naming:
                dead = next((at for at, name in enumerate(lexicon) if (self.find_agent(name[3]) is None or not self.find_agent(name[3]).alive)), None)
                if dead is not None:
                    del lexicon[dead]
                    continue
            least = min(range(len(lexicon)), key=lambda at: lexicon[at][5])
            del lexicon[least]
        lexicon.append(voiced([call, sounds[0], sounds[1], thing, float(regard), 0], voice))
        tally["witnessed" if witnessed else "agreed"] += 1

    def _witness_word(self, learner: Bitzkey, speaker: Bitzkey, call: int, sounds: list, thing: int, one: int = -1) -> None:
        """Those of the learner's kind who see a word agreed take it up, as taught by the one whose word it was."""
        if (NAMES_SIZE if thing == POINT_ONE_THING else DEEDS_SIZE if thing == POINT_SELF_THING else LEXICON_SIZE) <= 0 or LEXICON_WITNESS <= 0:
            return
        for other in self._nearby(learner, MAX_SIGHT):
            if other is speaker or other.species != learner.species:
                continue
            if abs(other.x - learner.x) + abs(other.y - learner.y) > other.sight:
                continue
            if whim(other.identifier ^ 0x57495453, self.turn) >= LEXICON_WITNESS:
                continue
            self.accord(other, speaker, call, sounds, thing, True, one)

    def inherit_words(self, child: Bitzkey, parent: Bitzkey) -> None:
        """A newborn's share of a parent's words, the most used first, as if taught by family. As the C++ version's."""
        if NAMES_SIZE > 0 and LEXICON_INHERIT > 0 and parent.names:  # and its names, alike, of the living
            living = [name for name in parent.names if (named := self.find_agent(name[3])) is not None and named.alive and named is not child]
            names = sorted(living, key=lambda w: -w[5])
            count = int(math.floor(LEXICON_INHERIT * len(names) + 0.5))
            room = self.names_capacity(child)
            for name in names[:count]:
                if len(child.names) >= room:
                    break
                if any((held[0] == name[0] and held[1:3] == name[1:3] and voice_of(held) == voice_of(name)) or held[3] == name[3] for held in child.names):
                    continue
                child.names.append(voiced([name[0], name[1], name[2], name[3], float(LEXICON_FAMILY), 0], voice_of(name)))
                self.name_tally[child.species]["inherited"] += 1
        if DEEDS_SIZE > 0 and LEXICON_INHERIT > 0 and parent.deeds:  # and its deed-words, alike
            deeds = sorted(parent.deeds, key=lambda w: -w[5])
            count = int(math.floor(LEXICON_INHERIT * len(deeds) + 0.5))
            room = self.deeds_capacity(child)
            for word in deeds[:count]:
                if len(child.deeds) >= room:
                    break
                if any((held[0] == word[0] and held[1:3] == word[1:3] and voice_of(held) == voice_of(word)) or held[3] == word[3] for held in child.deeds):
                    continue
                child.deeds.append(voiced([word[0], word[1], word[2], word[3], float(LEXICON_FAMILY), 0], voice_of(word)))
                self.deed_tally[child.species]["inherited"] += 1
        if CONCEPTS_SIZE > 0 and LEXICON_INHERIT > 0 and parent.concepts:  # and its concept-words, alike
            ideas = sorted(parent.concepts, key=lambda w: -w[5])
            for word in ideas[:int(math.floor(LEXICON_INHERIT * len(ideas) + 0.5))]:
                if len(child.concepts) >= self.concepts_capacity(child):
                    break
                self.take_concept(child, word, LEXICON_FAMILY, voice_of(word))
        if LEXICON_SIZE <= 0 or LEXICON_INHERIT <= 0 or not parent.lexicon:
            return
        words = sorted(parent.lexicon, key=lambda w: -w[5])
        count = int(math.floor(LEXICON_INHERIT * len(words) + 0.5))
        room = self.lexicon_capacity(child)
        for word in words[:count]:
            if len(child.lexicon) >= room:
                break
            if any((held[0] == word[0] and held[1:3] == word[1:3] and voice_of(held) == voice_of(word)) or held[3] == word[3] for held in child.lexicon):
                continue
            child.lexicon.append(voiced([word[0], word[1], word[2], word[3], float(LEXICON_FAMILY), 0], voice_of(word)))
            self.lexicon_tally[child.species]["inherited"] += 1

    @staticmethod
    def _family(one: Bitzkey, other: Bitzkey) -> bool:
        """Parent, child or sibling."""
        return (one.mother == other.identifier or one.father == other.identifier or other.mother == one.identifier
                or other.father == one.identifier or (one.mother >= 0 and one.mother == other.mother) or (one.father >= 0 and one.father == other.father))

    @staticmethod
    def _social_intel_scale(a: Bitzkey, b: Bitzkey) -> float:
        """How much a call's pay is worth to a pair: each party's sociability (a half plus its trait) and
        intelligence (a half plus its share), multiplied. 1 for middling pair, up to 4 for two extremes,
        down to 1/16 for two zeros."""
        return ((0.5 + a.feeling("sociability")) * (0.5 + b.feeling("sociability"))
                * (0.5 + a.intelligence) * (0.5 + b.intelligence))

    def _culture_seen(self, seer: Bitzkey, doer: Bitzkey, culture: str) -> None:
        """The esteem its kind's culture gives a deed seen done by one of its kind."""
        if CULTURE_REGARD <= 0 or seer.species != doer.species or CULTURES.get(seer.species) != culture:
            return
        close = self._family(seer, doer) or (seer.species == "predator" and self._herd_mate(seer, doer))
        self._note_deed(seer, doer, 1.0, CULTURE_REGARD * (2.0 if close else 1.0), "plain", True)

    def _deed_seen(self, doer: Bitzkey, deed: float, target: Bitzkey | None = None, kind: str = "plain", craft: int = -1, culture: str | None = None) -> None:
        """A deed of `doer`'s, done to `target` if to anyone, noted by those who see it."""
        if WITNESS_SHARE <= 0 and CULTURE_REGARD <= 0:
            return
        for other in self._nearby(doer, doer.sight):
            if other is doer or other is target or not other.alive or other.brain is None:
                continue
            if abs(other.x - doer.x) + abs(other.y - doer.y) <= other.sight:
                # Eavesdropping: how one it holds a friend treats another, well or ill, colours its own view of that
                # other, as much as it regards the friend. Nothing is told; it is seen.
                if target is not None and EAVESDROP_SHARE > 0 and target.alive and target.species != "plant":
                    treated = (-1.0 if kind in ("victory", "theft") else 0.0 if kind in ("culture", "garb", "lie", "mark")
                               else 1.0 if deed > 0 else -1.0 if deed < 0 else 0.0)
                    trust = self._regard_for(other, doer)
                    if treated != 0 and trust > 0:
                        self._note_deed(other, target, treated, EAVESDROP_SHARE * trust, "plain", True)
                if culture is not None or kind == "victory":
                    self._culture_seen(other, doer, "victory" if kind == "victory" else culture)
                if kind == "culture":
                    continue
                if kind == "help":  # useful help seen: the helper esteemed, and a share of its joy (see HELP_WITNESS)
                    self._note_deed(other, doer, 1.0, WITNESS_SHARE, "plain", True)
                    if HELP_WITNESS > 0 and HELPING_JOY > 0:
                        other.reward += HELP_WITNESS * HELPING_JOY * other.feeling("sociability") * other.value(HELP_VALUE)
                    continue
                if kind == "title":  # a titled leader, esteemed by all who see it and hold it no foe
                    if not self._is_foe(other, doer):
                        self._note_deed(other, doer, 1.0, deed, "plain", True)
                    continue
                if kind in ("garb", "lie"):
                    self._garb_seen(other, doer, deed, kind == "lie")
                    continue
                if kind == "mark":
                    self._mark_seen(other, doer, deed)
                    continue
                if kind == "victory":  # for a friend's, against a foe's, and the more over a foe
                    if self._is_friend(other, doer):
                        self._note_deed(other, doer, 1.0, VICTORY_REGARD, "plain", True)
                    elif self._is_foe(other, doer):
                        self._note_deed(other, doer, -1.0, VICTORY_REGARD, "plain", True)
                    if target is not None and self._is_foe(other, target):
                        self._note_deed(other, doer, 1.0, FOE_DEFEAT_REGARD, "plain", True)
                    continue
                if kind == "coward":
                    if self._is_friend(other, doer) or self._is_foe(other, doer):
                        self._note_deed(other, doer, -1.0, COWARD_DISREGARD, "plain", True)
                    continue
                if kind == "theft":  # a wrong, unless done to a foe
                    self._note_deed(other, doer, 1.0 if target is not None and self._is_foe(other, target) else -1.0, THEFT_DISREGARD, "plain", True)
                    continue
                wronged = deed >= 0 or target is None or other.species == target.species  # a hunt is no wrong to a stranger, yet shows its danger
                self._note_deed(other, doer, deed, WITNESS_SHARE, kind, wronged)
                if kind == "skill" and SKILL_WITNESS > WITNESS_SHARE:  # the rest, on skill alone
                    self._note_deed(other, doer, 0.0, SKILL_WITNESS - WITNESS_SHARE, kind, False)
                if (craft >= 0 and not other.crafts >> craft & 1 and self._same_kind(other, doer)
                        and not self._is_foe(other, doer) and self.random.random() < WATCH_LEARNING):
                    other.crafts |= 1 << craft  # a craft watched done by one of its kind it holds no foe, learnt from the watching

    def _garb_seen(self, seer: Bitzkey, wearer: Bitzkey, garb: float, lie: bool) -> None:
        """What one sees of another's garb: its regard won, or, fleeing in it, lost as a liar's."""
        found = next((one for one in seer.known if one.identifier == wearer.identifier), None)
        if lie:
            if found is not None and found.garb > 0:
                found.regard = max(-1.0, found.regard - (1 + LIE_DISREGARD) * found.garb)
                found.garb, found.liar = 0.0, True
            return
        if found is not None and found.liar:
            return  # a liar's garb wins nothing
        before = found.regard if found is not None else 0.0
        self._note_deed(seer, wearer, garb, GARB_REGARD, "plain", True)
        found = next((one for one in seer.known if one.identifier == wearer.identifier), None)
        if found is not None:
            found.garb += found.regard - before

    def _mark_seen(self, seer: Bitzkey, bearer: Bitzkey, worth: float) -> None:
        """What one sees of another's mark of the victor: regard toward its worth, or, for a foe, danger and dread."""
        if not self._is_foe(seer, bearer):
            self._note_deed(seer, bearer, worth, MARK_REGARD, "plain", True)
            return
        self._note_deed(seer, bearer, 0.0, MARK_REGARD * worth, "harm", False)  # a foe's mark: the more dangerous, and dreaded
        seer.reward -= MARK_DREAD * worth * (0.5 + seer.fearfulness)

    @staticmethod
    def _mark_worth(mark: int) -> float:
        return PRESTIGE_MARK if mark == PRESTIGE_MARK_KIND else WARRIOR_MARK if mark == WARRIOR_MARK_KIND else 0.0

    @staticmethod
    def _earn_mark(victor: Bitzkey, defeated: Bitzkey) -> None:
        """The mark a defeat of `defeated` earns, if better than the victor's own."""
        if victor.species == "plant":
            return
        earned = PRESTIGE_MARK_KIND if defeated.species == "predator" else WARRIOR_MARK_KIND if defeated.species == "omnivore" else NO_MARK
        victor.mark = max(victor.mark, earned)

    def _claims_at(self, x: int, y: int) -> list[list] | None:
        if not self.lands or not (0 <= x < self.width and 0 <= y < self.height):
            return None
        return self.lands[y // self.land_patch * self.land_columns + x // self.land_patch]

    @staticmethod
    def _claims(land: list[list], realm: int) -> bool:
        return realm >= 0 and (land[0][0] == realm or land[1][0] == realm)

    def _in_own_land(self, agent: Bitzkey) -> bool:
        land = self._claims_at(agent.x, agent.y) if agent.realm >= 0 else None
        return land is not None and self._claims(land, agent.realm)

    def _trespassing(self, agent: Bitzkey) -> bool:
        """In a land with a claimant other than its own group."""
        land = None if agent.species == "plant" else self._claims_at(agent.x, agent.y)
        return land is not None and any(claim[0] >= 0 and claim[0] != agent.realm and not self._welcomed(claim[0], agent.realm) for claim in land)

    @staticmethod
    def _ambition(agent: Bitzkey, regard: float, welcome: bool) -> float:
        """The hard would impose themselves on a foe's land, the soft are at ease as a friend's guests (as the C++)."""
        hard = (agent.feeling("aggression") + agent.feeling("dominance") + 1 - agent.feeling("fear")) / 3
        soft = (agent.feeling("empathy") + agent.feeling("sociability") + agent.feeling("tolerance")) / 3
        if regard < 0:
            return 0.0 if welcome else -regard * (2 * hard - soft)
        return regard * 2 * soft if welcome else -regard

    def _welcomed(self, owner: int, guest: int) -> bool:
        return owner >= 0 and guest >= 0 and (owner, guest) in self.welcome

    def _view_of_realm(self, agent: Bitzkey, realm: int) -> float | None:
        """Its regard for a colour group, by its colour, if it holds a view."""
        found = self.realms.get(realm)
        if found is None:
            return None
        return next((one.regard for one in agent.factions if colour_difference(one.ring, found.ring) <= FACTION_WIDTH), None)

    def _count_welcomes(self) -> None:
        """Which groups welcome which, from what their members think of them."""
        self.welcome = set()
        if WELCOME_LEVEL > 1:
            return
        visiting: dict[int, set[int]] = {}
        for agent in self.agents:
            if not agent.alive or agent.realm < 0 or agent.species == "plant":
                continue
            land = self._claims_at(agent.x, agent.y)
            for claim in land or ():
                if claim[0] >= 0 and claim[0] != agent.realm:
                    visiting.setdefault(claim[0], set()).add(agent.realm)
        views: dict[tuple[int, int], list] = {}
        for agent in self.agents:
            guests = visiting.get(agent.realm) if agent.alive else None
            for guest in sorted(guests or ()):
                view = self._view_of_realm(agent, guest)
                if view is not None:
                    held = views.setdefault((agent.realm, guest), [0.0, 0])
                    held[0] += view
                    held[1] += 1
        self.welcome = {pair for pair, (total, count) in views.items() if count > 0 and total / count >= WELCOME_LEVEL}

    def _war_standing(self, realm: int, enemy: int = -1) -> int:
        """How its group's war with `enemy` goes, or all its wars together: 1 clearly winning, -1 clearly losing, 0 neither."""
        if realm < 0:
            return 0
        standing = 0
        for first, second, first_kills, second_kills, _ in self.wars:
            if realm not in (first, second) or (enemy >= 0 and enemy not in (first, second)):
                continue
            ours, theirs = (first_kills, second_kills) if first == realm else (second_kills, first_kills)
            if ours + theirs < max(1, WAR_KILLS):
                continue
            if 3 * ours >= 2 * (ours + theirs):
                standing += 1
            elif 3 * ours <= ours + theirs:
                standing -= 1
        return max(-1, min(1, standing))

    def _drives_out(self, hunter: Bitzkey, other: Bitzkey) -> bool:
        """Whether a hunter standing in its own land may strike a trespasser there that it holds a foe."""
        if hunter.species not in ("omnivore", "predator") or other.species == "plant":
            return False
        if hunter.realm < 0 or other.realm == hunter.realm or other.guarded or not self.within_reach(hunter, other):
            return False
        there = self._claims_at(other.x, other.y)
        return (there is not None and self._claims(there, hunter.realm) and self._in_own_land(hunter)
                and not self._welcomed(hunter.realm, other.realm) and self._is_foe(hunter, other))

    @staticmethod
    def _convinced(agent: Bitzkey, trait: str) -> bool:
        return agent.feeling(trait) >= CONVICTION_LEVEL

    @staticmethod
    def _spares(hunter: Bitzkey, other: Bitzkey) -> bool:
        """An empathetic predator spares the young and those carrying young, alive or dead."""
        return hunter.species == "predator" and (other.infant or bool(other.womb)) and Simulation._convinced(hunter, "empathy")

    def _preys_on(self, hunter: Bitzkey, other: Bitzkey) -> bool:
        if self._spares(hunter, other):
            return False
        return self._is_prey(hunter, other) or (not self._convinced(hunter, "tolerance") and (self._drives_out(hunter, other) or self._grazer_assails(hunter, other)))

    def _grazer_assails(self, grazer: Bitzkey, other: Bitzkey) -> bool:
        """A grazer has no prey, but may attack a foe within reach."""
        return (grazer.species == "grazer" and other.species != "plant" and not other.guarded and self.within_reach(grazer, other)
                and self._is_foe(grazer, other))

    def _land_guard(self, struck: Bitzkey, striker: Bitzkey) -> float:
        """The share of a blow from an outsider that lands on one in its own land."""
        return 1 - LAND_DEFENCE if striker.realm != struck.realm and self._in_own_land(struck) else 1.0

    def _land_herd(self, agent: Bitzkey) -> float:
        return 1 + LAND_HERD if self._in_own_land(agent) else 1.0

    def _nerve(self, agent: Bitzkey, foe: Bitzkey | None) -> float:
        """How much of its panic, or primal fear, is left it: LAND_RALLY of it overcome defending its own land from an
        outsider, and WAR_NERVE less, or more, clearly winning or losing."""
        rallied = self._in_own_land(agent) and (foe is None or foe.realm != agent.realm)
        return ((1 - LAND_RALLY if rallied else 1.0) * max(0.0, 1 - WAR_NERVE * self._war_standing(agent.realm))
                * (1 - min(1.0, LEADER_RALLY * self.find_agent(agent.follows).rank_factor) if self._leader_in_sight(agent) else 1.0))  # and its leader in sight

    @staticmethod
    def _follows(follower: Bitzkey, leader: Bitzkey) -> bool:
        """Whether it follows that one, a leader, as of the last count."""
        return leader.leader and follower.follows == leader.identifier

    def _leader_in_sight(self, agent: Bitzkey) -> bool:
        if agent.follows < 0:
            return False
        leader = self.find_agent(agent.follows)
        return leader is not None and leader.alive and leader.leader and abs(leader.x - agent.x) + abs(leader.y - agent.y) <= agent.sight

    def _recognise_leaders(self) -> None:
        """Each counted as the standout of so many, now: recognised at LEADER_FOLLOWERS, kept until under half as many."""
        held: dict[int, int] = {}
        for agent in self.agents:
            if agent.alive and agent.standout >= 0 and not agent.emperor:  # an emperor follows none
                held[agent.standout] = held.get(agent.standout, 0) + 1
        self._leaders = 0
        for agent in self.agents:
            if not agent.alive:
                continue
            agent.followers = held.get(agent.identifier, 0)
            was = agent.leader
            agent.leader = agent.emperor or (LEADER_FOLLOWERS > 0 and agent.species != "plant" and not agent.infant
                            and agent.followers >= ((LEADER_FOLLOWERS + 1) // 2 if was else LEADER_FOLLOWERS))
            self._leaders += agent.leader
        for agent in self.agents:
            standout = self.find_agent(agent.standout) if agent.standout >= 0 else None
            agent.follows = standout.identifier if not agent.emperor and standout is not None and standout.alive and standout.leader else -1
        # Leaders who follow one another round a loop hold no rank over each other: none of them follows another.
        for agent in self.agents:
            if not agent.leader or agent.follows < 0:
                continue
            loop, step = [agent], self.find_agent(agent.follows)
            while step is not None and step.leader and len(loop) <= 64:
                if step is agent:
                    for one in loop:
                        one.follows = -1
                    break
                loop.append(step)
                step = self.find_agent(step.follows) if step.follows >= 0 else None
        # Ranks, afresh: a chief each leader, one above the highest leader that follows it, by the longest chain, up to king.
        under: dict[int, list[Bitzkey]] = {}
        for agent in self.agents:
            agent.rank = 0
            if agent.alive and agent.leader and agent.follows >= 0:
                under.setdefault(agent.follows, []).append(agent)
        ranked: dict[int, int] = {}

        def rank_of(leader: Bitzkey) -> int:
            if leader.identifier not in ranked:
                ranked[leader.identifier] = max([1] + [min(KING_RANK, rank_of(below) + 1) for below in under.get(leader.identifier, ())])
            return ranked[leader.identifier]

        reigning = set()  # the colour groups (by species and group) with an emperor living
        for agent in self.agents:
            if agent.alive and agent.leader:
                agent.rank = EMPEROR_RANK if agent.emperor else rank_of(agent)
                if agent.emperor:
                    reigning.add((agent.species, agent.realm))
        for agent in self.agents:  # the first king of a group with no emperor is crowned, and follows none
            if agent.alive and agent.rank == KING_RANK and (agent.species, agent.realm) not in reigning:
                reigning.add((agent.species, agent.realm))
                agent.emperor, agent.rank, agent.follows = True, EMPEROR_RANK, -1

    def _land_senses(self, agent: Bitzkey, sight: int) -> tuple[dict[str, float], float, float]:
        """Its land, its group's wars, trespassers in its land, and marks of the victor, as senses; and its land (1 in it,
        -1 away from the land its group holds, 0 with none) and wars for its comfort."""
        realm = self.realms.get(agent.realm)
        holds = realm is not None and bool(realm.patches)
        at_home = self._in_own_land(agent)
        land = 1.0 if at_home else -1.0 if holds else 0.0
        war = float(self._war_standing(agent.realm))
        senses = {"own_land": float(at_home), "foreign_land": float(self._trespassing(agent)), "war_standing": war,
                  "marked": agent.mark / 2}
        agent.ambition = 0.0
        here = self._claims_at(agent.x, agent.y) if not at_home and agent.realm >= 0 else None
        for claim in here or ():  # the first other claimant it holds a view of
            if claim[0] < 0 or claim[0] == agent.realm:
                continue
            view = self._view_of_realm(agent, claim[0])
            if view is None:
                continue
            senses["land_owner_regard"] = max(-1.0, min(1.0, view))
            agent.ambition = self._ambition(agent, senses["land_owner_regard"], self._welcomed(claim[0], agent.realm))
            break
        if holds and not at_home:  # which way the nearest square of its own land lies
            square, nearest = -1, 0
            for patch in realm.patches:
                cx = patch % self.land_columns * self.land_patch + self.land_patch // 2
                cy = patch // self.land_columns * self.land_patch + self.land_patch // 2
                steps = max(abs(cx - agent.x), abs(cy - agent.y))
                if square < 0 or steps < nearest:
                    square, nearest = patch, steps
            senses["own_land_east"] = (square % self.land_columns * self.land_patch + self.land_patch // 2 - agent.x) / max(1, nearest)
            senses["own_land_south"] = (square // self.land_columns * self.land_patch + self.land_patch // 2 - agent.y) / max(1, nearest)
        trespasser, best_mark = sight + 1, NO_MARK
        for other in self._nearby(agent, sight):
            if other.species == "plant":
                continue
            best_mark = max(best_mark, other.mark)
            if not holds or other.realm == agent.realm:
                continue
            there = self._claims_at(other.x, other.y)
            if there is not None and self._claims(there, agent.realm) and not self._welcomed(agent.realm, other.realm):
                trespasser = min(trespasser, abs(other.x - agent.x) + abs(other.y - agent.y))
        if trespasser <= sight:
            senses["trespasser"] = 1.0 - (trespasser - 1) / max(1, sight)
        senses["mark_seen"] = best_mark / 2
        return senses, land, war

    def _standing(self, agent: Bitzkey, sight: int) -> tuple[dict[str, float], float, float]:
        """Its standing: who about it hold it a friend, a third each to 1; and its standout, the one of its own colour group
        (its species, with none) in sight it esteems most, as senses, and its esteem times closeness for its comfort."""
        admirers, standout, best = 0, None, 0.0
        followed = 0
        for other in self._nearby(agent, sight):
            if other.species != agent.species:
                continue
            if abs(other.x - agent.x) + abs(other.y - agent.y) <= other.sight and self._regard_for(other, agent) >= REGARD_STRONG:
                admirers += 1
            followed += agent.leader and other.alive and self._follows(other, agent)
            if agent.realm >= 0 and other.realm != agent.realm:
                continue
            esteem = min(1.0, self._regard_for(agent, other))
            if esteem > best:
                best, standout = esteem, other
        # Its standout is remembered out of sight while it lives, is of its group and is held in esteem, until one in
        # sight is held in more: it has proved itself the better.
        remembered = self.find_agent(agent.standout) if agent.standout >= 0 else None
        if remembered is not None and remembered.alive and remembered.species == agent.species and (agent.realm < 0 or remembered.realm == agent.realm):
            esteem = min(1.0, self._regard_for(agent, remembered))
            loyal = remembered.leader and not swayed(agent.feeling("loyalty"), best - esteem, whim(agent.identifier, self.turn))
            if esteem > 0 and (esteem >= best or loyal):  # a leader is kept against a better as its loyalty bids
                best, standout = esteem, remembered
        agent.standout = -1 if standout is None else standout.identifier
        agent.followed = min(1.0, followed / LEADER_FOLLOWERS) if agent.leader and LEADER_FOLLOWERS > 0 else 0.0
        if standout is None:
            return {"leader": float(agent.leader), "rank": agent.rank / MAX_RANK}, min(3, admirers) / 3, 0.0
        away = abs(standout.x - agent.x) + abs(standout.y - agent.y)
        seen = away <= sight
        near = self._closeness(agent, (standout.x, standout.y), sight) if seen else 0.0
        heard = 0.0  # its voice known among the rest, and from where, in sight or out of it
        if (not DEAF and standout.call >= FIRST_CALL and standout.call_turn == self.turn - 1 and away <= call_reach(standout)
                and not standout.spoke_alone):  # not a call said to another alone
            heard = 1 - away / (call_reach(standout) + 1)
        found = {"leader": float(agent.leader), "standout_leads": float(standout.leader), "standout_esteem": best, "standout_closeness": near,
                 "standout_heard": heard, "rank": agent.rank / MAX_RANK, "standout_rank": standout.rank / MAX_RANK}
        if seen or heard > 0:
            span = max(1, sight if seen else call_reach(standout))
            found["standout_east"] = max(-1.0, min(1.0, (standout.x - agent.x) / span))
            found["standout_south"] = max(-1.0, min(1.0, (standout.y - agent.y) / span))
        return found, min(3, admirers) / 3, best * near  # at ease in its presence

    def _trespass(self, agent: Bitzkey) -> None:
        """A turn in another's land: thought the worse of by those of it who see it from their land, the more each turn."""
        if not self._trespassing(agent):
            agent.trespass = 0
            return
        agent.trespass += 1
        if TRESPASS_REGARD <= 0:
            return
        land = self._claims_at(agent.x, agent.y)
        weight = min(1.0, TRESPASS_REGARD * (1 + TRESPASS_GROWTH) ** (agent.trespass - 1))  # compounding
        for other in self._nearby(agent, agent.sight):  # witnesses within both's sight, as of any deed
            if other.brain is None or other.realm == agent.realm or not self._claims(land, other.realm):
                continue
            if abs(other.x - agent.x) + abs(other.y - agent.y) > other.sight or not self._in_own_land(other):
                continue
            self._note_deed(other, agent, -1.0, weight, "plain", True)

    def _tally_war(self, killer: Bitzkey, victim: Bitzkey) -> None:
        if killer.realm < 0 or victim.realm < 0 or killer.realm == victim.realm:
            return
        for war in self.wars:
            if war[0] == killer.realm and war[1] == victim.realm:
                war[2] += 1
            elif war[1] == killer.realm and war[0] == victim.realm:
                war[3] += 1

    def _index_realm_patches(self) -> None:
        for realm in self.realms.values():
            realm.patches = []
        for patch, land in enumerate(self.lands):
            for realm, _ in land:
                if realm >= 0 and realm in self.realms:
                    self.realms[realm].patches.append(patch)

    def _count_lands(self) -> None:
        """Every LAND_TURNS turns: each animal's colour group, the claims on each land square, the wars, and their enmity."""
        if LAND_SIZE <= 0 or LAND_PATCH <= 0:  # no lands: none claimed, no groups, no wars
            if self.lands or self.realms:
                self.lands, self.realms, self.wars = [], {}, []
                for agent in self.agents:
                    agent.realm = -1
            return
        if self.land_patch != LAND_PATCH or not self.lands:  # a new size of square: all claims begin again
            self.land_patch = LAND_PATCH
            self.land_columns = -(-self.width // self.land_patch)
            self.lands = [[[-1, 0.0], [-1, 0.0]] for _ in range(self.land_columns * -(-self.height // self.land_patch))]
            self.wars = []
        # Each animal to its colour group: the one it was in while its colour stays within reach of it, else the nearest
        # of its species within reach, else a new one of its own colour.
        sums: dict[int, list[int]] = {}
        members: Counter = Counter()
        for agent in self.agents:
            if agent.species == "plant" or not agent.alive:
                continue
            ring = body_word(agent.dna)
            fits = lambda realm: realm.species == agent.species and colour_difference(realm.ring, ring) <= FACTION_WIDTH
            current = self.realms.get(agent.realm)
            if current is None or not fits(current):
                agent.realm, best = -1, 2.0
                for identifier, realm in sorted(self.realms.items()):
                    apart = colour_difference(realm.ring, ring)
                    if fits(realm) and apart < best:
                        best, agent.realm = apart, identifier
                if agent.realm < 0:
                    agent.realm = self.next_realm
                    self.next_realm += 1
                    self.realms[agent.realm] = Realm(agent.realm, agent.species, ring)
            members[agent.realm] += 1
            total = sums.setdefault(agent.realm, [0, 0, 0, 0])
            for byte in range(4):
                total[byte] += ring >> (24 - 8 * byte) & 0xFF
        for identifier in sorted(self.realms):  # a group with none left is gone; the rest take their mean colour
            count = members[identifier]
            if count == 0:
                del self.realms[identifier]
                continue
            realm = self.realms[identifier]
            realm.ring = sum((sums[identifier][byte] // count) << (24 - 8 * byte) for byte in range(4))
            realm.members = count
        present: list[Counter] = [Counter() for _ in self.lands]  # who stands in each square, by group
        for agent in self.agents:
            if agent.realm < 0 or not agent.alive or agent.species == "plant" or not (0 <= agent.x < self.width and 0 <= agent.y < self.height):
                continue
            present[agent.y // self.land_patch * self.land_columns + agent.x // self.land_patch][agent.realm] += 1
        large = lambda realm: realm in self.realms and self.realms[realm].members >= LAND_SIZE
        fading = 1.0 / max(1, LAND_MEMORY)
        for patch, land in enumerate(self.lands):
            here = present[patch]
            for slot in range(2):  # held while any of it stand there, unless clearly losing the war for it
                claim, other = land[slot], land[1 - slot]
                if claim[0] < 0:
                    continue
                losing = ((other[0] >= 0 and self._war_standing(claim[0], other[0]) < 0)
                          or (slot == 1 and self._welcomed(other[0], claim[0])))  # or a guest there, which contests nothing
                if here[claim[0]] > 0 and large(claim[0]) and not losing:
                    claim[1] = 1.0
                else:
                    claim[1] -= fading
                if claim[1] <= 1e-9 or claim[0] not in self.realms:
                    claim[0], claim[1] = -1, 0.0
            if land[0][0] < 0 and land[1][0] >= 0:
                land[0], land[1] = land[1], land[0]
            if land[1][0] >= 0:
                continue
            best, most = -1, max(1, LAND_HOLD) - 1  # a new claim, by the group standing there in the most strength
            for realm, count in sorted(here.items()):
                if (count > most and realm != land[0][0] and large(realm) and (land[0][0] < 0 or self._war_standing(realm, land[0][0]) >= 0)
                        and not self._welcomed(land[0][0], realm)):  # not the beaten, nor a guest
                    best, most = realm, count
            if best >= 0:
                land[0 if land[0][0] < 0 else 1] = [best, 1.0]
        self._index_realm_patches()
        # Wars: every pair of groups with a square both claim. Their kills fade; one no longer contested is forgotten once
        # they have faded, or either group is gone.
        fronts = sorted({tuple(sorted((land[0][0], land[1][0]))) for land in self.lands if land[0][0] >= 0 and land[1][0] >= 0})
        for war in self.wars:
            war[2] = int(war[2] * (1 - WAR_FADE))
            war[3] = int(war[3] * (1 - WAR_FADE))
        self.wars = [war for war in self.wars if war[0] in self.realms and war[1] in self.realms
                     and ((war[0], war[1]) in fronts or war[2] + war[3] > 0)]
        for first, second in fronts:
            if not any(war[0] == first and war[1] == second for war in self.wars):
                self.wars.append([first, second, 0, 0, self.turn])
        if WAR_ENMITY <= 0 or not self.wars:
            return
        face: dict[int, Bitzkey] = {}  # a living member of each group, standing for its colour
        for agent in self.agents:
            if agent.realm >= 0 and agent.alive and agent.realm not in face:
                face[agent.realm] = agent
        for agent in self.agents:  # each member of a group at war thinks the worse of its enemy's colour
            if agent.realm < 0 or not agent.alive or agent.brain is None:
                continue
            for first, second, *_ in self.wars:
                enemy = second if first == agent.realm else first if second == agent.realm else -1
                if enemy >= 0 and enemy in face:
                    self._note_faction(agent, face[enemy], -1.0, WAR_ENMITY, "plain", True)

    @staticmethod
    def _hide_from(corpse: Bitzkey) -> int:
        return max(SPECIES.index(corpse.species), corpse.hide)

    @staticmethod
    def _garb_of(hide: int) -> float:
        return PRESTIGE_GARB if hide == SPECIES.index("predator") else WARRIOR_GARB if hide == SPECIES.index("omnivore") else 0.0

    @staticmethod
    def _possessions(agent: Bitzkey) -> float:
        """Its possessions, for envy: its hide, tool and armour."""
        return (_hides_worth(agent) + _tools_worth(agent) + (0.5 if agent.armour_worn else 0.0) + (0.5 if agent.bow else 0.0)
                + (1.0 if agent.wagon >= 0 else 0.0))

    @staticmethod
    def _possessions_as(agent: Bitzkey, judge: Bitzkey) -> float:
        """Its possessions as the judge, by its desires, weighs them."""
        desire = judge.desire
        return (_hides_worth(agent) + (1 + desire[WEAPON_DESIRE]) * _tools_worth(agent)
                + (1 + desire[ARMOUR_DESIRE]) * (0.5 if agent.armour_worn else 0.0) + (1 + desire[BOW_DESIRE]) * (0.5 if agent.bow else 0.0)
                + (1.0 if agent.wagon >= 0 else 0.0))

    def _gear_seen(self, user: Bitzkey, kind: int) -> None:
        """Those who see gear of that kind pay off, friend or foe, any kind, desire it the more, up to 1."""
        if GEAR_DESIRE <= 0:
            return
        for other in self._nearby(user, user.sight):
            if other.species == "plant" or abs(other.x - user.x) + abs(other.y - user.y) > other.sight:
                continue
            other.desire[kind] = min(1.0, other.desire[kind] + GEAR_DESIRE)

    def _gear_witnessed(self, striker: Bitzkey, struck: Bitzkey) -> None:
        """A blow seen: the weapon that added to it, and the armour that saved."""
        if striker.species == "plant" or struck.species == "plant":
            return
        if self._gear_force(striker) > 1:
            self._gear_seen(striker, WEAPON_DESIRE)
        if struck.wearing:
            self._gear_seen(struck, ARMOUR_DESIRE)

    def _envy_of(self, agent: Bitzkey) -> float:
        """How envious it is: 0 at or below its kind's envy cut, 1 at the most."""
        if agent.species == "plant" or ENVY_LEVEL >= 1:
            return 0.0
        drive, cut = self._envy_drive(agent), self._cuts.get(agent.species, (2.0, 2.0, 2.0))[0]
        return (drive - cut) / max(1e-9, 1 - cut) if drive > cut else 0.0

    @staticmethod
    def _envy_drive(agent: Bitzkey) -> float:
        return max(agent.feeling("moodiness"), agent.feeling("dominance"))

    @staticmethod
    def _take_drive(agent: Bitzkey) -> float:
        return max(agent.feeling("aggression"), agent.feeling("dominance"))

    @staticmethod
    def _give_drive(agent: Bitzkey) -> float:
        return max(agent.feeling("empathy"), agent.feeling("sociability"))

    def _skin(self, agent: Bitzkey, corpse: Bitzkey) -> None:
        """Takes the better of a fresh body's hide and the one it wore."""
        self._move_toward(agent, corpse.x, corpse.y)
        if abs(corpse.x - agent.x) + abs(corpse.y - agent.y) > 1 or corpse.skinned or corpse.alive:
            agent.last_action = "sought a body"
            return
        corpse.skinned = True
        self._wear_weapon(agent)
        agent.last_action = "skinned a body"
        hide = self._hide_from(corpse)
        # Its own hide's armour, or, if it wore a finer one, that one's: worn if better than its own, else carried.
        agent.spare_hides.append([hide, corpse.hide_armour if corpse.hide > SPECIES.index(corpse.species) else HIDE_ARMOUR_SHARE * corpse.physique("armour")])
        self._arrange(agent)
        agent.reward += SKINNING_JOY * (0.5 + agent.feeling("curiosity")) * hide / 3
        self._deed_seen(agent, CRAFT_DEED, None, "skill")

    def _map_senses(self, agent: Bitzkey) -> dict[str, float]:
        """Its mental map: the best place it remembers for food this season, the worst for danger, the best for comfort
        next season, as the C++ version."""
        quarter = season(self.turn)
        found: dict[str, float] = {}
        if MAP_BLIND:  # withheld for experiments, so only its own memory holds where things are
            return found
        for kind, in_season in (("food", quarter), ("danger", quarter), ("comfort", (quarter + 1) % 4)):
            best = None
            for place in agent.places:
                if not place.seen[in_season]:
                    continue
                east = (place.column * MAP_PATCH + MAP_PATCH // 2 - agent.x + self.width // 2) % self.width - self.width // 2
                south = place.row * MAP_PATCH + MAP_PATCH // 2 - agent.y
                score = getattr(place, kind)[in_season] - MAP_NEARNESS * (abs(east) + abs(south)) / MAP_PATCH
                if best is None or score > best[0]:
                    best = (score, place, east, south)
            if best is not None:
                _, place, east, south = best
                found[f"map_{kind}"] = getattr(place, kind)[in_season]
                found[f"map_{kind}_east"] = max(-1.0, min(1.0, east / (4.0 * MAP_PATCH)))
                found[f"map_{kind}_south"] = max(-1.0, min(1.0, south / (4.0 * MAP_PATCH)))
        return found

    def _note_place(self, agent: Bitzkey, senses: Sequence[float]) -> None:
        """What an animal finds where it stands, as it senses it, noted on its mental map."""
        places = agent.places
        while len(places) > max(0, MAP_PLACES):  # fewer held since: the longest ago let go
            places.remove(min(places, key=lambda place: place.last))
        if MAP_PLACES <= 0 or not (0 <= agent.x < self.width and 0 <= agent.y < self.height):
            return
        column, row = agent.x // MAP_PATCH, agent.y // MAP_PATCH
        place = next((place for place in places if (place.column, place.row) == (column, row)), None)
        if place is None:
            if len(places) >= MAP_PLACES:
                places.remove(min(places, key=lambda place: place.last))
            place = MapPlace(column, row, self.turn)
            places.append(place)
        sense = dict(zip(SENSES, senses))
        found = {"food": food_near(agent.species, sense), "danger": max(sense["threat_closeness"], sense["assailant_near"]),
                 "comfort": 1 - sense["climate_discomfort"]}
        quarter = season(self.turn)
        for kind, value in found.items():
            kept = getattr(place, kind)
            kept[quarter] = value if not place.seen[quarter] else kept[quarter] + MAP_LEARNING * (value - kept[quarter])
        place.seen[quarter] = True
        place.last = self.turn

    def _heard(self, agent: Bitzkey) -> tuple[dict[str, float], Bitzkey | None]:
        """The calls made about it last turn, by any kind, each as its loudest caller made it, and the loudest it heard of
        all, as the C++ version."""
        heard: dict[str, float] = {}
        loudest = [0.0] * (len(CALLS) - FIRST_CALL)
        caller, loudest_of_all = None, 0.0
        addressed = None  # one who spoke to it alone from beside it last turn, heard over all others
        furthest = min(MAX_CALL_REACH, math.ceil(CALL_REACH * 1.5))  # the largest caller's
        for other in self._nearby(agent, furthest):
            if DEAF or other.call < FIRST_CALL or other.call_turn != self.turn - 1:  # see DEAF
                continue
            if other.spoke_alone:  # said to one alone: none else hears it
                if other.address_to == agent.identifier and (addressed is None or other.identifier < addressed.identifier):
                    addressed = other
                continue
            reach = call_reach(other)
            if reach < 1:  # whispered (see VOLUME)
                continue
            away = abs(other.x - agent.x) + abs(other.y - agent.y)
            if away > reach:
                continue
            loudness = (1 - away / (reach + 1)) * attention(other.chatter)  # a chatterer, tuned out
            if loudness > loudest_of_all:
                caller, loudest_of_all = other, loudness
            for call in (other.call, *(FIRST_CALL + sound for sound in other.sounds if sound >= 0)):  # each sound, as if called alone
                if loudness <= loudest[call - FIRST_CALL]:
                    continue
                loudest[call - FIRST_CALL] = loudness
                name = f"heard_call_{call - FIRST_CALL + 1}"
                east = (other.x - agent.x + self.width // 2) % self.width - self.width // 2
                heard[name] = loudness
                heard[f"{name}_east"] = max(-1.0, min(1.0, east / reach))
                heard[f"{name}_south"] = max(-1.0, min(1.0, (other.y - agent.y) / reach))
                heard[f"{name}_kin"] = float(other.species == agent.species)
        if addressed is not None:  # spoken to: that call is the one it hears, whatever else was louder
            caller = addressed
            for call in (addressed.call, *(FIRST_CALL + sound for sound in addressed.sounds if sound >= 0)):
                name = f"heard_call_{call - FIRST_CALL + 1}"
                east = (addressed.x - agent.x + self.width // 2) % self.width - self.width // 2
                heard[name] = ADDRESS_LOUDNESS * attention(addressed.chatter)
                heard[f"{name}_east"] = max(-1.0, min(1.0, float(east)))
                heard[f"{name}_south"] = max(-1.0, min(1.0, float(addressed.y - agent.y)))
                heard[f"{name}_kin"] = float(addressed.species == agent.species)
            heard["addressed"] = 1.0
        if (caller is None and not DEAF and INNER_VOICE > 0 and VOLUME > 0 and agent.volume == WHISPER
                and agent.call_turn == self.turn - 1 and agent.call >= FIRST_CALL and not agent.spoke_alone):
            # Its inner voice: hearing no other, its own whisper, as from beside it, in its own voice, with nothing to tell it
            # whose it is but that voice. Sensed alone: it is no caller heard, its words taken from none. As the C++ version's.
            for call in (agent.call, *(FIRST_CALL + sound for sound in agent.sounds if sound >= 0)):
                name = f"heard_call_{call - FIRST_CALL + 1}"
                heard[name] = min(1.0, INNER_VOICE)
                heard[f"{name}_east"] = heard[f"{name}_south"] = 0.0
                heard[f"{name}_kin"] = 1.0
            heard[f"heard_first_{agent.call - FIRST_CALL + 1}"] = 1.0
            for place, sound in zip(("second", "third"), agent.sounds):
                if sound < 0:
                    break
                heard[f"heard_{place}_{sound + 1}"] = 1.0
            if agent.call2 >= FIRST_CALL:
                heard[f"heard_fourth_{agent.call2 - FIRST_CALL + 1}"] = 1.0
                for place, sound in zip(("fifth", "sixth"), agent.sounds2):
                    if sound < 0:
                        break
                    heard[f"heard_{place}_{sound + 1}"] = 1.0
            heard.update(zip(VOICE_SENSES, call_tag(agent, agent)))
            agent.inner_heard_turn = self.turn
        if caller is not None:  # and the loudest call, sound by sound
            heard[f"heard_first_{caller.call - FIRST_CALL + 1}"] = 1.0
            for place, sound in zip(("second", "third"), caller.sounds):
                if sound < 0:
                    break
                heard[f"heard_{place}_{sound + 1}"] = 1.0
            if caller.call2 >= FIRST_CALL:  # and its second word
                heard[f"heard_fourth_{caller.call2 - FIRST_CALL + 1}"] = 1.0
                for place, sound in zip(("fifth", "sixth"), caller.sounds2):
                    if sound < 0:
                        break
                    heard[f"heard_{place}_{sound + 1}"] = 1.0
            heard.update(zip(VOICE_SENSES, call_tag(caller, agent)))  # and the tag it carries, read by all who hear it
            agent.heard_unit_count = 0
            if caller.units_turn == self.turn - 1 and caller.call_turn == self.turn - 1:  # and its message's units
                for place, unit in enumerate(caller.units[:caller.unit_count]):
                    if unit[1] < FIRST_CALL:
                        continue
                    heard[f"heard_unit_{place + 1}_sound_{unit[1] - FIRST_CALL + 1}"] = 1.0
                    for kind, words in (("thing_word", agent.lexicon), ("deed_word", agent.deeds), ("name", agent.names), ("concept_word", agent.concepts)):
                        if any(word[0] == unit[1] and word[1] == unit[2] and word[2] == unit[3] and voice_of(word) == heard_voice(agent, caller) for word in words):
                            heard[f"heard_unit_{place + 1}_{kind}"] = 1.0
                agent.heard_unit_count = caller.unit_count
                if agent.order_turn != self.turn:  # its word pairs, against the ways round it has heard them (see ORDER_JOY)
                    judged, total, last = 0, 0, -1
                    tally = self.message_tally.setdefault(agent.species, {"order_judged": 0, "order_moved": 0.0})
                    for unit in caller.units[:min(caller.unit_count, MAX_UNITS)]:
                        if unit[0] < UNIT_THING:
                            continue
                        kind = unit[0] - UNIT_THING
                        if last >= 0 and last != kind:
                            with_, against = agent.heard_orders[last][kind], agent.heard_orders[kind][last]
                            said = (with_ > against) - (with_ < against)
                            judged += 1
                            total += said
                            tally["agree_judged"] = tally.get("agree_judged", 0) + 1
                            tally["agreed"] = tally.get("agreed", 0) + (said > 0)
                            tally["disagreed"] = tally.get("disagreed", 0) + (said < 0)
                            agent.heard_orders[last][kind] += 1
                        last = kind
                    if judged > 0:
                        agent.order_agreed, agent.order_turn, agent.order_from = total / judged, self.turn, caller.identifier
        else:
            agent.heard_unit_count = 0
        return heard, caller

    def _kin_caller(self, agent: Bitzkey) -> Bitzkey | None:
        """The loudest caller of its own kind it heard, to credit should the call help."""
        found, kin_loudest, addressed = None, 0.0, None
        for other in self._nearby(agent, min(MAX_CALL_REACH, math.ceil(CALL_REACH * 1.5))):
            if DEAF or other is agent or other.call < FIRST_CALL or other.call_turn != self.turn - 1:
                continue
            if other.spoke_alone:  # said to one alone: heard by that one only, over all others
                if other.address_to == agent.identifier and (addressed is None or other.identifier < addressed.identifier):
                    addressed = other
                continue
            if other.species != agent.species:
                continue
            reach = call_reach(other)
            if reach < 1:  # whispered (see VOLUME)
                continue
            away = abs(other.x - agent.x) + abs(other.y - agent.y)
            if away > reach:
                continue
            loudness = (1 - away / (reach + 1)) * attention(other.chatter)
            if loudness > kin_loudest:
                found, kin_loudest = other, loudness
        if addressed is not None and addressed.species == agent.species:
            return addressed
        return found

    def _pay_callers(self, listener: Bitzkey, situation: dict, paid: dict[int, int]) -> None:
        """What came of the call it heard last time: an escape, or a meal when hungry; then what it hears now."""
        if listener.heard_from >= 0 and listener.heard_turn == self.turn - 1 and (CALL_PAYOFF > 0 or HEEDED_REGARD > 0):
            escaped = listener.heard_danger and listener.struck_turn < listener.heard_turn
            fed = listener.heard_hunger >= 50 and listener.hunger < listener.heard_hunger
            caller = self.find_agent(listener.heard_from) if escaped or fed else None
            if caller is not None and caller.alive and paid.get(caller.identifier, 0) < CALL_PAYOFFS_A_TURN:
                paid[caller.identifier] = paid.get(caller.identifier, 0) + 1
                caller.reward += CALL_PAYOFF * (0.5 + max(caller.feeling("empathy"), caller.feeling("sociability")))
                self._note_deed(listener, caller, 1.0, HEEDED_REGARD, "plain", True)
        loudest = situation.get("loudest_from")
        if loudest is not None:  # a call to answer, within a day
            listener.answer_to, listener.answer_call, listener.answer_turn = loudest.identifier, loudest.call, self.turn
        kin = situation.get("heard_from")
        listener.heard_from = -1 if kin is None else kin.identifier
        listener.heard_call = -1 if kin is None else kin.call
        listener.heard_turn = self.turn
        listener.heard_hunger = listener.hunger
        listener.heard_danger = bool(situation.get("hunter") or situation.get("threat"))

    def _parent_senses(self, agent: Bitzkey, sight: int) -> dict[str, float]:
        """An infant's nearest living parent within its sight: how close, and which way it lies, as the C++ version."""
        nearest, reach = None, None
        if agent.infant:
            for parent in (agent.mother, agent.father):
                found = self.find_agent(parent) if parent >= 0 else None
                if found is not None and found.alive:
                    gap = abs(found.x - agent.x) + abs(found.y - agent.y)
                    if gap <= sight and (reach is None or gap < reach):
                        nearest, reach = found, gap
        if nearest is None:
            return {"parent_closeness": 0.0, "parent_east": 0.0, "parent_south": 0.0}
        return {"parent_closeness": self._closeness(agent, (nearest.x, nearest.y), sight),
                "parent_east": max(-1.0, min(1.0, (nearest.x - agent.x) / sight)),
                "parent_south": max(-1.0, min(1.0, (nearest.y - agent.y) / sight))}

    def sheltered(self, agent: Bitzkey) -> bool:
        """Whether an infant is sheltered: a living parent within SHELTER_REACH of it. It is spared the climate."""
        if not agent.infant:
            return False
        for parent in (agent.mother, agent.father):
            found = self.find_agent(parent) if parent >= 0 else None
            if found is not None and found.alive and abs(found.x - agent.x) + abs(found.y - agent.y) <= SHELTER_REACH:
                return True
        return False

    def resting_time(self, agent: Bitzkey) -> bool:
        """Whether an animal sleeps where it stands: in the middle of its night (the dark for the diurnal, the light for
        the nocturnal), the 1 - ACTIVE_SHARE of the day there, awake at its dusk and dawn. As the C++ version's."""
        half, into = self.width // 2, (agent.x - self.night_start()) % self.width
        if agent.nocturnal == (into < half):  # its day
            return False
        phase = into - half if agent.nocturnal else into  # how far into its night the column is
        asleep = self.width * (1 - ACTIVE_SHARE)
        awake = max(0.0, (half - asleep) / 2)  # at each end
        return awake <= phase < awake + asleep

    def sea(self, x: int, y: int) -> bool:
        """Whether a square lies under the sea: none off the map, nor in a world without sea."""
        return bool(self.sea_map) and 0 <= x < self.width and 0 <= y < self.height and bool(self.sea_map[y * self.width + x])

    @property
    def has_sea(self) -> bool:
        return bool(self.sea_map)

    def suits(self, terrain: str, cell: tuple[int, int]) -> bool:
        """Whether a Bitzkey of this terrain may be in a square, sea or land; an open crevasse lets in only flyers."""
        return fits(terrain, self.sea(*cell)) and (terrain == "avian" or not (self.rift and self.crevasse_at(*cell)))

    def _can_enter(self, agent: Bitzkey, cell: tuple[int, int]) -> bool:
        return self.suits(agent.terrain, cell)

    # Crevasses and rivers (see CREVASSE_YEARS).
    def rift_opened(self, x: int, y: int) -> int:
        return self.rift.get((x, y), -1) if self.rift else -1

    def crevasse_at(self, x: int, y: int) -> bool:
        opened = self.rift_opened(x, y)
        return opened >= 0 and self.turn - opened < YEAR_LENGTH

    def river_at(self, x: int, y: int) -> bool:
        opened = self.rift_opened(x, y)
        return opened >= 0 and self.turn - opened >= YEAR_LENGTH

    def slowness(self, x: int, y: int) -> int:
        """Steps of its pace a step into a square takes: a thicket's THICKET_SLOW, a river's RIVER_SLOW, else one."""
        if self.rift and self.river_at(x, y):
            return max(1, RIVER_SLOW)
        return THICKET_SLOW if THICKET_SLOW > 1 and self.relief.get((x, y)) == 2 else 1

    @property
    def in_drought(self) -> bool:
        return self.drought_ends > self.turn

    def drought_share(self) -> float:
        """The drought's share while one lasts, else 0."""
        if not self.in_drought:
            return 0.0
        return next((disaster["share"] for disaster in reversed(self.disasters) if disaster["kind"] == "drought"), 0.0)

    def _disaster_draw(self, salt: int) -> int:
        return (((self.turn * 0xD1B54A32D192ED03) & _MASK) ^ (self.width * 1000003 + self.height)
                ^ (((salt + 0x51ED * len(self.disasters)) * 0x9E3779B97F4A7C15) & _MASK))

    def _new_disaster(self, kind: str, chance: bool, share: float = 0.0) -> dict:
        return {"kind": kind, "turn": self.turn, "chance": chance, "share": share, "x": -1, "y": -1, "length": 0, "squares": 0,
                "lost": 0, "plants": 0, "closed": 0}

    def _lose_in(self, cell: tuple[int, int], cause: str, disaster: dict) -> None:
        """All alive on a square lost, and what lay there."""
        for agent in list(self._cells.get(cell, ())):
            if agent.alive:
                self._die(agent, cause)
                disaster["plants" if agent.species == "plant" else "lost"] += 1
            agent.meat = 0.0
            agent.portions = 0
        self.grass.pop(cell, None)
        for piles in (self.meat_piles, self.fruit_piles, self.stone_piles, self.bone_piles, self.wood_piles, self.cooked_meat_piles,
                      self.cooked_fruit_piles, *self.gear_piles.values()):
            piles.pop(cell, None)
        for squares in (self.arable, self.fertilized, self.roads, self.shelters):
            squares.discard(cell)
        self.caches.pop(cell, None)

    def _plants_drawn(self, share: float, draw: _DisasterStream, within: int, dry_only: bool = False) -> list[tuple[int, int]]:
        plants = [agent for agent in self.living if agent.species == "plant" and not (dry_only and self.near_water(agent.x, agent.y))]
        chosen = []
        for index in range(min(round(len(plants) * share), len(plants))):  # a partial shuffle
            other = index + draw.below(len(plants) - index)
            plants[index], plants[other] = plants[other], plants[index]
            chosen.append((plants[index].identifier, self.turn + 1 + draw.below(max(1, within))))
        return chosen

    def start_drought(self, share: float | None = None, chance: bool = False) -> dict:
        draw = _DisasterStream(self._disaster_draw(1))
        drought = self._new_disaster("drought", chance, _checked_share(share, draw, "drought"))
        month = max(1, YEAR_LENGTH // 12)
        self.doomed += self._plants_drawn(drought["share"], draw, month, dry_only=True)  # plants by the sea or a river are spared
        self.doomed.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
        self.drought_ends = self.turn + month
        self.disasters.append(drought)
        return drought

    def open_crevasse(self, x: int | None = None, y: int | None = None, length: int | None = None, chance: bool = False) -> dict:
        draw = _DisasterStream(self._disaster_draw(2))
        if y is not None and not 0 <= y < self.height:
            raise ValueError("crevasse: y must be on the map")
        if length is not None and length < 1:
            raise ValueError("crevasse: length must be at least 1")
        rows = min(max(length if length is not None else round(self.height * (0.25 + 0.75 * draw.unit())), 1), self.height)
        top = y if y is not None else draw.below(self.height - rows + 1)
        rows = min(rows, self.height - top)
        column = x % self.width if x is not None else -1
        tries = 0
        while column < 0 and tries < 400:  # a column with land in its rows, drawn
            cx, cy = draw.below(self.width), top + draw.below(rows)
            if not self.sea(cx, cy):
                column = cx
            tries += 1
        if column < 0:
            raise ValueError("crevasse: no land found to open in")
        path = []
        for row in range(top, top + rows):
            roll = 2 if row == top else draw.below(5)
            following = (column + (-1 if roll == 0 else 1 if roll == 1 else 0)) % self.width
            if not self.sea(column, row):
                path.append((column, row))
            if following != column and not self.sea(following, row):
                path.append((following, row))
            column = following
        if not path:
            raise ValueError("crevasse: its line lies all in the sea")
        crevasse = self._new_disaster("crevasse", chance)
        crevasse.update(x=path[0][0], y=top, length=rows)
        for cell in path:
            if self.rift.get(cell) == self.turn:
                continue
            self.rift[cell] = self.turn
            crevasse["squares"] += 1
            self._lose_in(cell, "fell into a crevasse", crevasse)
        self._river_version += 1
        self.disasters.append(crevasse)
        return crevasse

    def tremor(self, share: float | None = None, chance: bool = False) -> dict:
        draw = _DisasterStream(self._disaster_draw(3))
        quake = self._new_disaster("tremor", chance, _checked_share(share, draw, "tremor"))
        for cell in sorted(self.rift, key=lambda c: (c[1], c[0])):  # the land closes: all in it lost
            self._lose_in(cell, "drowned as a river closed" if self.river_at(*cell) else "crushed as a crevasse closed", quake)
            quake["closed"] += 1
        self.rift.clear()
        self._river_version += 1
        self.toppling += self._plants_drawn(quake["share"], draw, DAY_LENGTH)
        self.toppling.sort(key=lambda pair: (pair[1], pair[0]), reverse=True)
        self.disasters.append(quake)
        return quake

    def _disasters_turn(self) -> None:
        """Chance disasters, a drought's withering, a tremor's falling trees, crevasses turning to rivers."""
        if YEAR_LENGTH > 0:
            for kind, years in enumerate((DROUGHT_YEARS, CREVASSE_YEARS, TREMOR_YEARS)):
                if years <= 0 or _DisasterStream(self._disaster_draw(100 + kind)).unit() >= 1.0 / (years * YEAR_LENGTH):
                    continue
                try:
                    (self.start_drought if kind == 0 else self.open_crevasse if kind == 1 else self.tremor)(chance=True)
                except ValueError:  # no land to split: none comes
                    pass

        def latest(kind: str) -> dict | None:
            return next((d for d in reversed(self.disasters) if d["kind"] == kind), None)

        while self.doomed and self.doomed[-1][1] <= self.turn:
            plant = self.find_agent(self.doomed.pop()[0])
            if plant is None or not plant.alive:
                continue
            self._die(plant, "withered in a drought")
            if (drought := latest("drought")) is not None:
                drought["plants"] += 1
        while self.toppling and self.toppling[-1][1] <= self.turn:
            plant = self.find_agent(self.toppling.pop()[0])
            if plant is None or not plant.alive:
                continue
            fruit = self.fruit_left(plant)
            plant.fruit = 0
            self._die(plant, "uprooted by a tremor")  # a dead plant is wood
            if fruit > 0:
                self._add_to_pile(self.fruit_piles, (plant.x, plant.y), fruit)
            self._any_piles = True
            if (quake := latest("tremor")) is not None:
                quake["plants"] += 1
        if any(self.turn - opened == YEAR_LENGTH for opened in set(self.rift.values())):
            self._river_version += 1  # a crevasse a year full is a river: the watered land is found again

    def deploy(self, bitzkeys: Sequence[Imported], x: int, y: int) -> list[Bitzkey]:
        """Put DEPLOY_GROUP of each of these Bitzkeys, each with its own copy of its saved brain and
        temperament, within SPAWN_SPREAD cells of a cell of the running world, between its turns. Returns those
        deployed."""
        deployed = []
        for bitzkey in bitzkeys:
            space = 1 + int(decode_body(bitzkey.dna)["size"])
            for _ in range(DEPLOY_GROUP):
                spot = self._spot_near((x + self.random.randint(-SPAWN_SPREAD, SPAWN_SPREAD),
                                        y + self.random.randint(-SPAWN_SPREAD, SPAWN_SPREAD)), space, decode_terrain(bitzkey.dna))
                if spot is not None:  # only where there is room
                    deployed.append(self._add_agent(bitzkey.dna, *spot, brain=bitzkey.brain.copy() if bitzkey.brain else None,
                                                    mind=bitzkey.mind))
        self.census.forget_from(self.turn)  # this turn again, as it now is
        self._take_census()
        return deployed

    def rules_changed(self) -> None:
        """The advanced rules were changed while the world runs: work out afresh what the world
        settled from them as it began, the grass that grows back each turn and its climate bands.
        Everything else reads the rules as it goes."""
        self.grass_regrowth = self._initial_grass * GRASS_REGROWTH
        self._band_of_row = []  # the bands are worked out again as the cells are next indexed
        self._update_climate()

    @property
    def living(self) -> list[Bitzkey]:
        return [agent for agent in self.agents if agent.alive]

    def temperature(self, y: int) -> float:
        """A row's temperature now, part way between two while the weather turns."""
        return self._climate[y]

    @staticmethod
    def _exposure(agent: Bitzkey, here: int) -> str:
        """How the climate killed it: colder than home, it froze; hotter, it overheated."""
        return "froze" if here > agent.climate[0] else "overheated"

    def _time_of_year(self) -> dict[str, float]:
        """The brain's sense of the time of year: two hands of a clock a quarter of a year apart."""
        day = self.turn % YEAR_LENGTH / YEAR_LENGTH  # 0 at the year's start, nearly 1 at its end
        return {"time_of_year_a": abs(2 * day - 1), "time_of_year_b": abs(2 * ((day + 0.25) % 1.0) - 1)}

    def _find_watered(self) -> None:
        """Hot land within WATERED_REACH steps of the sea, by steps across the squares (the map wraps east to west)."""
        self._watered: set[tuple[int, int]] = set()
        self._near_water: set[tuple[int, int]] = set()  # in any zone: a drought spares it
        self._watered_rows = [0] * self.height
        self._watered_for = (WATERED_REACH, len(self.sea_map), self._river_version)
        rivers = [cell for cell in self.rift if self.river_at(*cell)]
        if (not self.sea_map and not rivers) or WATERED_REACH <= 0:
            return
        steps = {(index % self.width, index // self.width): 0 for index, under in enumerate(self.sea_map) if under}
        steps.update(dict.fromkeys(rivers, 0))  # a river waters its banks as the sea does
        frontier = list(steps)
        for x, y in frontier:  # grows as it goes
            if steps[(x, y)] >= WATERED_REACH:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                near = ((x + dx) % self.width, y + dy)
                if 0 <= near[1] < self.height and near not in steps:
                    steps[near] = steps[(x, y)] + 1
                    frontier.append(near)
        self._near_water = {cell for cell, step in steps.items() if step > 0}
        for (x, y), step in steps.items():
            if step > 0 and zone_temperature(y, self.height) == HOT:
                self._watered.add((x, y))
                self._watered_rows[y] += 1

    def watered(self, x: int, y: int) -> bool:
        """Hot land near enough water: it grows grass as if medium, and can be tilled."""
        return (x, y) in self._watered

    def near_water(self, x: int, y: int) -> bool:
        """Land in any zone within WATERED_REACH steps of the sea or a river: a drought spares it (see DROUGHT_YEARS)."""
        return (x, y) in self._near_water

    def growth_at(self, x: int, y: int) -> float:
        return 1.0 if (x, y) in self._watered else self._growth[y]

    def _update_climate(self) -> None:
        """Each row's temperature this turn, and how well grass grows in it: fully where it is
        medium, less the further it has turned from medium, and not at all a step away; but always
        fully on hot land near water."""
        if getattr(self, "_watered_for", None) != (WATERED_REACH, len(self.sea_map), self._river_version):  # a new reach, a sea laid since, or rivers changed
            self._find_watered()
        self._climate = [temperature_at(y, self.height, self.turn) for y in range(self.height)]
        self._growth = [max(0.0, 1 - abs(temperature - MEDIUM)) for temperature in self._climate]
        rows = [growth + (1 - growth) * self._watered_rows[y] / self.width for y, growth in enumerate(self._growth)]
        self._grass_rows = [y for y, row in enumerate(rows) if row > 0]
        self._grass_reach = list(accumulate(rows[y] for y in self._grass_rows))

    def _starting_groups(self, population: int) -> tuple[list[int], list[int]]:
        """Each group's species at random, then its size: GRAZER_SPAWN_GROUP for grazers, so that the hunters' prey
        outnumber them from the start, else SPAWN_GROUP; never more than the population left, nor leaving a group too
        small. As the C++ version's."""
        smallest, largest = SPAWN_GROUP
        species, sizes = [], []
        remaining = population
        while remaining > 0:
            kind = 1 + self.random.randrange(len(SPECIES) - 1)  # an animal: the plants start in the biomes alone
            size = remaining
            if SPECIES[kind] == "grazer":
                size = min(max(1, GRAZER_SPAWN_GROUP), remaining)
                if remaining - size < smallest:
                    size = remaining  # rather than leave a group too small
            elif remaining > largest:
                size = self.random.randint(smallest, min(largest, remaining - smallest))
            species.append(kind)
            sizes.append(size)
            remaining -= size
        return species, sizes

    def _zones(self) -> list[list[int]]:
        """The climate zones from top to bottom, each the rows it covers outside the winters."""
        zones: list[list[int]] = []
        for y in range(self.height):
            if zones and zone_temperature(zones[-1][0], self.height) == zone_temperature(y, self.height):
                zones[-1].append(y)
            else:
                zones.append([y])
        return zones

    def _spawn_group(self, dna: int, size: int, brain: Brain | None = None,
                     mind: Mapping[str, float] | None = None, native: bool = False,
                     rows: Sequence[int] | None = None, biome: Sequence[tuple[int, int]] | None = None) -> None:
        """Place `size` Bitzkeys of one genome around a random centre, kept clear of the edges
        so the group is never split across them, and in one of `rows` if given; otherwise, with
        SPAWN_AT_HOME, in its home zone. Each gets its own
        copy of `brain` and starts with the temperament in `mind`, if given. `native` groups have
        random starting genomes: each carries a tolerance flag only with STARTING_TOLERANCE, and
        plants take the usual temperature of their centre's zone as their home. It spawns on land or sea as its
        terrain allows; a world without sea starts with nothing but terrestrial Bitzkeys. Given a biome, it is centred
        on one of its squares, and each member that would fall outside it at the centre."""
        if native and not self.has_sea:
            dna = with_terrain(dna, "terrestrial")
        if rows is None and SPAWN_AT_HOME:
            rows = self._home_rows(decode_climate(dna)[0])
        terrain = decode_terrain(dna)

        def place() -> tuple[int, int] | None:
            return biome[self.random.randrange(len(biome))] if biome is not None else self._group_centre(terrain, rows)

        # A new world's grazers and hunters start apart: each group centred at least HUNTERS_APART from the other kind's.
        kind = decode_body(dna)["species"]
        grazers, hunters = kind == "grazer", kind in ("omnivore", "predator")
        centre = None
        if native and (grazers or hunters) and HUNTERS_APART > 0:
            others = self._hunter_centres if grazers else self._grazer_centres
            best = -1
            for _ in range(APART_TRIES):
                found = place()
                if found is None:
                    break
                nearest = min((min(abs(found[0] - x), self.width - abs(found[0] - x)) + abs(found[1] - y) for x, y in others),
                              default=math.inf)
                if centre is None or nearest > best:
                    centre, best = found, nearest
                if nearest >= HUNTERS_APART:
                    break
        else:
            centre = place()
        if centre is None:  # nowhere it could live
            return
        if native and grazers:
            self._grazer_centres.append(centre)
        if native and hunters:
            self._hunter_centres.append(centre)
        x, y = centre
        if native:  # tolerance is rare at the start
            for flag in (HEAT_TOLERANCE, COLD_TOLERANCE):
                dna = dna | flag if self.random.random() < STARTING_TOLERANCE else dna & ~flag
        if native and decode_body(dna)["species"] == "plant":
            dna = dna & ~(0x3 << TEMPERATURE_SHIFT) | zone_temperature(y, self.height) << TEMPERATURE_SHIFT
        space = 1 + int(decode_body(dna)["size"])
        squares = set(biome) if biome is not None else None
        for _ in range(size):
            dx, dy = self.random.randint(-SPAWN_SPREAD, SPAWN_SPREAD), self.random.randint(-SPAWN_SPREAD, SPAWN_SPREAD)
            aim = ((x + dx) % self.width, y + dy)
            if squares is not None and aim not in squares:
                aim = (x, y)  # kept in its biome
            spot = self._spot_near(aim, space, terrain)
            if squares is not None and spot is not None and spot not in squares:
                # Crowded out of its biome: the nearest square of the biome with room instead, if there is one.
                inside = [cell for cell in biome if self.suits(terrain, cell) and self._room_in(cell) >= space]
                if inside:
                    spot = min(inside, key=lambda cell: (min(abs(cell[0] - aim[0]), self.width - abs(cell[0] - aim[0]))
                                                         + abs(cell[1] - aim[1])))
            if spot is not None:  # only where there is room
                self._add_agent(dna, *spot, brain=brain.copy() if brain else None, mind=mind)

    def _group_centre(self, terrain: str, rows: Sequence[int] | None) -> tuple[int, int] | None:
        """A square for a group's centre of this terrain, in one of `rows` if given, drawn until one suits it; None if
        none does."""
        for _ in range(1000):
            x = self.random.randrange(SPAWN_SPREAD, self.width - SPAWN_SPREAD)
            y = (self.random.randrange(SPAWN_SPREAD, self.height - SPAWN_SPREAD) if rows is None
                 else rows[self.random.randrange(len(rows))])
            if self.suits(terrain, (x, y)):
                return x, y
        return None

    def biomes(self) -> list[list[tuple[int, int]]]:
        """The biomes, each its squares, in the order they are first met row by row (see BIOME_GROUPS); those smaller
        than BIOME_SIZE left out."""
        band = [0] * self.height
        for index, rows in enumerate(self._zones()):
            for y in rows:
                band[y] = index
        width, height = self.width, self.height
        seen = bytearray(width * height)
        found = []
        for y in range(height):
            for x in range(width):
                if seen[y * width + x]:
                    continue
                seen[y * width + x] = 1
                key = (band[y], self.sea(x, y))
                biome = [(x, y)]  # gathered breadth first, from its first square
                next_ = 0
                while next_ < len(biome):
                    here_x, here_y = biome[next_]
                    next_ += 1
                    for dx, dy in ((0, -1), (1, 0), (0, 1), (-1, 0)):
                        nx, ny = (here_x + dx) % width, here_y + dy
                        if not 0 <= ny < height or seen[ny * width + nx] or (band[ny], self.sea(nx, ny)) != key:
                            continue
                        seen[ny * width + nx] = 1
                        biome.append((nx, ny))
                if len(biome) >= BIOME_SIZE:
                    found.append(biome)
        return found

    def _pregrow(self, turns: int) -> None:
        """Plain turns, with the plants alone (advance would stop at once, with no animals alive); then none of it
        counts: the clock and the records start afresh. As the C++ version's."""
        for _ in range(turns):
            self._take_turn()
        self.turn, self.deaths, self.death_causes = 0, 0, {}
        self.death_tally, self.death_records, self._death_order = DeathTally(), {}, deque()
        self.insights, self.census = Insights(), Census()
        self._update_climate()

    def _spawn_biomes(self, plants: bool) -> None:
        """In every biome, BIOME_GROUPS groups of each species, native to it: the surface's own terrain (terrestrial on
        land, aquatic at sea) and the zone's usual temperature its home; grazers by GRAZER_SPAWN_GROUP, the rest
        SPAWN_GROUP. As the C++ version's."""
        for biome in self.biomes():
            wet = self.sea(*biome[0])
            home = zone_temperature(biome[0][1], self.height)
            for _ in range(BIOME_GROUPS):
                for kind in (SPECIES.index(name) for name in ("plant", "omnivore", "predator", "grazer")):  # the large group last
                    if (SPECIES[kind] == "plant") != plants:
                        continue
                    dna = make_dna(kind, self.random)
                    dna = dna & ~(0x3 << TEMPERATURE_SHIFT) | home << TEMPERATURE_SHIFT
                    dna = with_terrain(dna, "aquatic" if wet else "terrestrial")
                    size = max(1, GRAZER_SPAWN_GROUP) if SPECIES[kind] == "grazer" else self.random.randint(*SPAWN_GROUP)
                    self._spawn_group(dna, size, native=True, biome=biome)
        if plants or not self.has_sea:
            return
        for rows in self._zones():  # the avian and amphibious live on land and sea alike: in every temperature zone
            home = zone_temperature(rows[0], self.height)
            for terrain in ("avian", "amphibious"):
                for _ in range(BIOME_GROUPS):
                    for name in ("omnivore", "predator", "grazer"):
                        dna = make_dna(SPECIES.index(name), self.random)
                        dna = dna & ~(0x3 << TEMPERATURE_SHIFT) | home << TEMPERATURE_SHIFT
                        dna = with_terrain(dna, terrain)
                        size = max(1, GRAZER_SPAWN_GROUP) if name == "grazer" else self.random.randint(*SPAWN_GROUP)
                        self._spawn_group(dna, size, native=True, rows=rows)

    def _home_rows(self, home: int) -> list[int]:
        """The rows a group's centre may fall in whose usual temperature is `home`, or nearest it:
        a very cold home has no zone of its own outside the winters, so it takes the arctic."""
        centres = range(SPAWN_SPREAD, self.height - SPAWN_SPREAD)
        nearest = min(abs(zone_temperature(y, self.height) - home) for y in centres)
        return [y for y in centres if abs(zone_temperature(y, self.height) - home) == nearest]

    def _add_agent(self, dna: int, x: int, y: int, brain: Brain | None = None,
                   mind: Mapping[str, float] | None = None) -> Bitzkey:
        agent = Bitzkey(self.next_identifier, dna & GENOME, x, y)
        agent.health = agent.max_health
        agent.wet = self.sea(x, y)
        if mind:
            agent.mind.update({trait: mind[trait] for trait in TEMPERAMENT if trait in mind})
        if agent.species != "plant":  # plants need no brain
            shape = brain_shape(agent.dna)
            agent.brain = Brain.random(self.random, *shape) if brain is None else brain.resized(*shape)
        self.next_identifier += 1
        self.agents.append(agent)
        self.lineage[agent.identifier] = agent.dna
        self._cells.setdefault((x, y), []).append(agent)
        return agent

    def advance(self) -> None:
        """Step one turn, simulating it, unless the simulation has ended."""
        if self.end_reason:
            return
        self._take_turn()

    @property
    def end_reason(self) -> str | None:
        """Why the simulation is over, if it is: no animals left alive, or no cell left free."""
        living = self.living
        if not any(agent.species != "plant" for agent in living):
            return "extinct"
        if len({(agent.x, agent.y) for agent in living}) >= self.width * self.height:
            return "full"
        return None

    @property
    def ended(self) -> bool:
        """At the end of the run: with an end reason."""
        return self.end_reason is not None

    def _take_turn(self) -> None:
        """One turn. Every Bitzkey first lives through it, in a shuffled order: it ages, hungers,
        weathers the climate, perhaps dies, and plants grow and seed. Then every animal left thinks
        at once, sensing the world as it stands and deciding, and they act in the same order, each
        finding the world as those before it left it."""
        self.turn += 1
        self._update_climate()
        self._index_cells()
        if self.turn % max(1, LAND_TURNS) == 0:
            self._count_lands()
            self._count_welcomes()
            self._recognise_leaders()
        for agent in self.agents:  # a body some cost starved, its death not yet recorded: recorded now
            agent.trail.clear()  # last turn's way is forgotten
            if agent.died_turn is None and not agent.alive:
                self._die(agent, "starved" if agent.hunger >= 100 else "killed")
        order = self.living
        self._plants = sum(agent.species == "plant" for agent in order)
        self._population = len(order) - self._plants  # animals; the population cap is theirs alone
        self.random.shuffle(order)
        thinkers = []
        for agent in order:
            if not agent.alive:
                continue
            full = agent.max_health
            share_before = max(0.0, agent.health) / full
            agent.age += 1
            agent.health = min(agent.health, agent.max_health)  # growing old, it grows feeble
            if agent.max_health != full:  # grown out of infancy, or into old age: the change in its health's share
                agent.last_wellbeing += max(0.0, agent.health) / agent.max_health - share_before  # is no lesson
            plant = agent.species == "plant"
            here = self._climate[agent.y]
            covered = self.sheltered(agent) or self._under_cover(agent) or self._warmed_by_fire(agent, here)  # a sheltered infant, or one in a shelter, feels no weather
            steps = 0.0 if covered else agent.climate_steps(here)
            hungrier = steps > 0 and (not plant or here < agent.climate[0])  # out of its temperature; a plant, too hot
            share = agent.exposure_share(here)  # less for the hardy
            # The extra food it needs rises with the weather's turning, to the full amount a step away.
            burn = agent.burn_now() * (1 + (CLIMATE_HUNGER - 1) * share * min(1.0, steps) if hungrier else 1)
            agent.hunger = min(100.0, agent.hunger + agent.digest(burn))  # meat lasts; hunger stops at full
            if agent.cooldown:
                agent.cooldown -= 1
            # A wagon two had hitched at once, before one alone could: it is the last one's, and the other's no longer.
            if agent.wagon >= 0 and self.wagons[agent.wagon][2] != agent.identifier:
                agent.wagon = -1
            if agent.carried_meat + agent.carried_fruit > 0 and self.random.random() < CARRIED_SPOIL:  # raw food carried goes off
                if agent.carried_meat > 0:
                    agent.carried_meat -= 1
                else:
                    agent.carried_fruit -= 1
            if agent.health < agent.max_health and agent.hunger < 65:
                agent.heal(0.005 * (1 + LAND_HEALING if self._in_own_land(agent) else 1.0))
            # A tenth of its health a step, part steps in part; a plant takes one step in its stride,
            # and is hurt more and more as the weather turns toward a second, to full harm two away.
            felt = max(0.0, min(steps, 2 * (steps - 1))) if plant else steps
            # An animal endures the weather awhile, uneasy but unharmed, the more resilient the longer, and twice as
            # long weather it is hardy to.
            home, heat, cold = agent.climate
            hardy = here != home and (cold if here > home else heat)
            grace = 0.0 if plant else WEATHER_GRACE * DAY_LENGTH * (0.5 + agent.feeling("resilience")) * (2 if hardy else 1)
            agent.weathered = agent.weathered + 1 if felt > 0 else max(0.0, agent.weathered - 1)
            # Choosing to sit the weather out hurts the more (Resting exposure); resting asleep or spent was no choice.
            resting = (RESTING_EXPOSURE if agent.last_senses is not None and ACTIONS[agent.last_choice] == "rest"
                       and not agent.last_forced else 1.0)
            if felt > 0 and agent.weathered > grace:
                agent.health -= CLIMATE_DAMAGE * felt * share * resting * agent.max_health
            starving = agent.hunger >= 100
            if starving:  # it wastes away, the larger the faster
                agent.health -= STARVING_DAMAGE * (1 + SIZE_STARVING * agent.physique("size")) * agent.max_health
            if agent.health <= 0:  # starving, and hungrier out of its temperature, it died of exposure
                self._die(agent, "starved" if starving and not hungrier else self._exposure(agent, here))
                continue
            if self._dies_of_age(agent):
                self._die(agent, "old age")
                continue
            if plant:
                agent.hunger = max(0, agent.hunger - 1.5)
                if steps >= 0.5:  # nearer another temperature than its own, a plant neither grows nor seeds
                    agent.last_action = "withering"
                    continue
                agent.health = min(agent.max_health, agent.health + agent.max_health * PLANT_REGROWTH)
                if agent.fruit >= 0 and self.dawn(agent.x):  # fruit each morning, until full
                    grown = self._morning_fruit(agent)
                    agent.fruit += grown
                    if agent.fruit >= self.fruit_capacity(agent):
                        agent.fruit = -1
                    if agent.picked_by >= 0 and REGROWTH_JOY > 0:  # its last picker, seeing it bear again, is glad of it
                        picker = self.find_agent(agent.picked_by)
                        if picker is not None and picker.alive and abs(picker.x - agent.x) + abs(picker.y - agent.y) <= picker.sight:
                            picker.reward += REGROWTH_JOY * grown  # the gladder the more it bears
                    agent.picked_by = -1
                agent.last_action = "photosynthesized"
                self._seed(agent)
                continue
            agent.in_heat = self.heat(agent)
            if agent.due_turn is not None and agent.due_turn <= self.turn:
                self._give_birth(agent)
            agent.seen_success *= SOCIAL_MEMORY
            agent.seen_failure *= SOCIAL_MEMORY ** (1 + RESILIENCE * (2 * agent.feeling("resilience") - 1))  # got over sooner
            self._settle(agent)
            self._nurse(agent)
            self._trespass(agent)
            if agent.hunger >= 80:
                self._experience(agent, "starving")
            thinkers.append(agent)
        self._think_all(thinkers)

        self._disasters_turn()
        self._germinate()
        self._wither_grass()
        whole, fraction = divmod(self.grass_regrowth, 1)
        self._sow(int(whole) + (1 if fraction and self.random.random() < fraction else 0))
        for agent in self.agents:
            if agent.died_turn is not None and self.turn - agent.died_turn >= FRESH_KILL_TURNS:
                agent.meat = max(0.0, agent.meat - agent.rot)  # no longer fresh by next turn: it rots
        if self._any_piles:
            self._spoil_piles()
            self._rot_materials()
        self._settle_told()
        self._settle_windfalls()
        self._drop_windfall()
        if self.caches:
            self.dig_caches()
        self._startle_all()
        self._go_fallow()
        self._rot_works()
        for agent in self.agents:  # bodies rotted away, not eaten to the last portion, may feed a new plant
            if (agent.died_turn is not None and self.turn - agent.died_turn >= CORPSE_TURNS and agent.species != "plant"
                    and agent.portions > 0 and CORPSE_PLANT and self.random.random() < CORPSE_PLANT):
                self._seed_corpse(agent)
        self.agents = [agent for agent in self.agents
                       if agent.died_turn is None or self.turn - agent.died_turn < CORPSE_TURNS]
        self.insights.decay()
        self._take_census()

    def _seed(self, plant: Bitzkey) -> None:
        """A well-fed plant may sow a seed of its own kind on a free cell up to SEED_REACH away, unless
        plants already crowd that spot; it lies PLANT_GESTATION turns in the ground before it can sprout. Plants compete for light: the more plants grow
        within LIGHT_RADIUS, the less likely a plant is to seed, and with LIGHT_LIMIT it doesn't."""
        if plant.hunger > SEED_HUNGER:
            return
        least, most = SEED_CHANCE
        roll = self.random.random()
        chance = least + (most - least) * plant.physique("fertility")
        if roll >= chance:
            return
        shade = sum(other.species == "plant" for other in self._nearby(plant, LIGHT_RADIUS))
        if roll >= chance * max(0.0, 1 - shade / LIGHT_LIMIT):
            return
        reach = min(MAX_SIGHT, int(SEED_REACH * AVIAN_SEED_REACH)) if plant.terrain == "avian" else SEED_REACH
        dx, dy = SIGHT_OFFSETS[self.random.randrange(seed_offsets(reach))]
        if not 0 <= plant.y + dy < self.height:  # off the top or bottom of the map: the seed is lost
            return
        cell = ((plant.x + dx) % self.width, plant.y + dy)
        if not self._room_for_seedling(cell):
            return
        dna = evolved(plant.dna, cross(plant.dna, plant.dna, self.random, None, self.mind_mutation, self.body_mutation,
                                       self.has_sea))
        if not self.suits(decode_terrain(dna), cell):  # fallen in the sea, or on the land, where it can't grow
            return
        plant.hunger += SEED_COST
        plant.children += 1
        plant.last_action = "seeded"
        if not plant.alive:  # it spent the last of its food on the seed
            self._die(plant, "seeded to death")
        self.seeds.append((*cell, dna, plant.generation + 1, self.turn))

    def _nurse(self, agent: Bitzkey) -> None:
        """A grown animal feeds the hungriest infant of its kind within NURSING_REACH: a turn's burn of food, so the
        infant grows no hungrier, paid from its own stomach, while it stays below NURSING_LIMIT hunger itself."""
        if agent.species == "plant" or agent.infant or not agent.alive:
            return
        infant = None
        for other in self._nearby(agent, NURSING_REACH):
            if (other is not agent and other.alive and other.species == agent.species and other.infant and other.hunger > 0
                    and (infant is None or other.hunger > infant.hunger)):
                infant = other
        if infant is None:
            return
        fed = min(infant.hunger, infant.burn)
        cost = fed * infant.stomach / agent.stomach
        if agent.hunger + cost >= NURSING_LIMIT:
            return
        agent.hunger += cost
        infant.hunger -= fed
        self._note_deed(infant, agent, FEEDING_DEED)
        self._deed_seen(agent, FEEDING_DEED, infant)
        agent.reward += self._help_felt(agent, self._regard_for(agent, infant))

    def _seed_corpse(self, corpse: Bitzkey) -> None:
        """A body rotted away leaves the seed of a new plant where it lay: a random plant genome, at home in the
        temperature there. It sprouts as any seed does, once it has lain PLANT_GESTATION turns and there is room."""
        dna = make_dna(SPECIES.index("plant"), self.random)
        dna = dna & ~(0x3 << TEMPERATURE_SHIFT) | zone_temperature(corpse.y, self.height) << TEMPERATURE_SHIFT
        dna = with_terrain(dna, "aquatic" if self.sea(corpse.x, corpse.y) else "terrestrial")  # in its sea, or on its land
        self.seeds.append((corpse.x, corpse.y, dna, 0, self.turn))

    def _wither_grass(self) -> None:
        """Grass dies back where it isn't medium: a tuft a cell every GRASS_DIEBACK turns, the cells
        taking their turns in step. While a row turns away from medium, only some of its cells die
        back, more as it turns further: each cell whose fixed threshold its shortfall passes."""
        for (x, y), tufts in list(self.grass.items()):
            if ((x, y) not in self._watered and 1 - self._growth[y] > dieback_threshold(x, y)
                    and (x + y * self.width + self.turn) % GRASS_DIEBACK == 0):
                if tufts > 1:
                    self.grass[(x, y)] = tufts - 1
                else:
                    del self.grass[(x, y)]

    def _room_for_seedling(self, cell: tuple[int, int]) -> bool:
        """Whether a seedling can take on a cell: it is free, not in a crevasse or river, and plants don't crowd it."""
        if self.rift and cell in self.rift:
            return False
        if any(other.alive for other in self._cells.get(cell, ())):
            return False
        spot = Bitzkey(-1, 0, *cell)
        return sum(other.species == "plant" for other in self._nearby(spot, 2)) <= PLANT_CROWDING

    def _sprout(self, dna: int, cell: tuple[int, int], generation: int) -> None:
        seedling = self._add_agent(dna, *cell)
        seedling.hunger = SEEDLING_HUNGER
        seedling.generation = generation
        self._plants += 1

    def _germinate(self) -> None:
        """Seeds sprout once they have lain PLANT_GESTATION turns, their cell is at their temperature
        and there is room, unless they have waited SEED_VIABILITY of a year, when they are dead."""
        viable = SEED_VIABILITY * YEAR_LENGTH
        # In a drought the drought's share of the seeds that would sprout on dry land lie waiting for the rain, each drawn
        # apart from the world's draws (see DROUGHT_YEARS).
        parched = self.drought_share()
        rain = self._disaster_draw(6)
        waiting = []
        for index, seed in enumerate(self.seeds):
            x, y, dna, generation, sown = seed
            if self.turn - sown >= viable:
                continue
            if (self.turn - sown >= (PLANT_GESTATION // 2 if (x, y) in self.fertilized else PLANT_GESTATION) and abs(self._climate[y] - decode_climate(dna)[0]) < 0.5
                    and self.suits(decode_terrain(dna), (x, y)) and self._room_for_seedling((x, y))
                    and not (parched > 0 and not self.near_water(x, y)
                             and _DisasterStream((rain + index * 0xA24BAED4963EE407) & _MASK).unit() < parched)):
                self._sprout(dna, (x, y), generation)
                self.fertilized.discard((x, y))  # the bone spent on it
                sower = self.find_agent(self.sowers.pop((x, y, sown), -1)) if SOWER_PRIDE > 0 and (x, y, sown) in self.sowers else None
                if sower is not None and sower.alive and abs(sower.x - x) + abs(sower.y - y) <= sower.sight:
                    sower.reward += SOWER_PRIDE  # its sower, seeing it come up, is proud of it
            else:
                waiting.append(seed)
        self.seeds = waiting
        kept = {(x, y, sown) for x, y, _, _, sown in waiting}
        self.sowers = {key: sower for key, sower in self.sowers.items() if key in kept}

    def _sow(self, tufts: int) -> None:
        """Scatter new grass at random where it is medium, the only temperature it grows in, and less
        in a row turning to or from medium, by how medium it is; on and around a corpse, it grows
        CORPSE_FERTILITY times as fast."""
        rows, reach = self._grass_rows, self._grass_reach
        if not rows:
            return
        fertile = {((corpse.x + dx) % self.width, corpse.y + dy)
                   for corpse in self.agents if corpse.died_turn is not None
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1) if 0 <= corpse.y + dy < self.height}
        # In a drought, of the grass that would grow on dry land the drought's share does not (watered land grows as
        # ever), drawn apart from the world's draws (see DROUGHT_YEARS).
        parched = self.drought_share()
        rain = _DisasterStream(self._disaster_draw(5))
        for _ in range(tufts):
            x = self.random.randrange(self.width)
            aim = self.random.random() * reach[-1]
            at = min(bisect.bisect_right(reach, aim), len(rows) - 1)
            y = rows[at]
            if self._growth[y] < 1 and self._watered_rows[y]:
                # A row part watered: each square by how well it grows, found from where the draw fell in the row, so
                # the sea draws nothing more from the world's stream.
                left = (aim - (reach[at - 1] if at else 0.0)) * self.width
                for across in range(self.width):
                    grows = self.growth_at(across, y)
                    if grows <= 0:
                        continue
                    x = across
                    left -= grows
                    if left < 0:
                        break
            cell = (x, y)
            if self.rift and cell in self.rift:
                continue  # none grows in a crevasse or river
            if parched > 0 and cell not in self._near_water and rain.unit() < parched:
                continue
            self.grass[cell] = self.grass.get(cell, 0) + (CORPSE_FERTILITY if cell in fertile else 1)

    def _take_census(self) -> None:
        if self.census.record(self.turn, (agent.identifier for agent in self.living)):
            self._forget_before(self.census.snapshots[0][0])
        self._forget_old_deaths()

    def _forget_old_deaths(self) -> None:
        """Forget the deaths kept whole from before the last RECENT_DEATH_TURNS turns, and now and then the killers
        gone."""
        order, start = self._death_order, self.turn - RECENT_DEATH_TURNS
        while order and order[0][0] < start:  # oldest first, so only those forgotten are looked at
            self._forget_death(*order.popleft())
        if self.turn % KILLERS_LET_GO == 0:
            self.death_tally.let_go(self._alive)

    def _alive(self, identifier: int) -> bool:
        agent = self.find_agent(identifier)
        return agent is not None and agent.alive

    def _forget_before(self, start: int) -> None:
        """Forget the deaths before the graph's start, and the genomes of the Bitzkeys neither on
        the graph nor in the world."""
        order = self._death_order
        while order and order[0][0] < start:  # oldest first, so only those forgotten are looked at
            self._forget_death(*order.popleft())
        # Any kept death before the graph's start was alive then, and in its first snapshot, unless it
        # died that very turn; any born since has a later identifier.
        dying_then = []
        for turn, identifier in order:
            if turn > start:
                break
            dying_then.append(identifier)
        first = min((*self.census.snapshots[0][1], *dying_then, *(agent.identifier for agent in self.agents)),
                    default=self.next_identifier)
        for identifier in range(self.lineage_first, first):
            self.lineage.pop(identifier, None)
        self.lineage_first = max(self.lineage_first, first)

    def _forget_death(self, turn: int, identifier: int) -> None:
        """Forget a death, unless another has since been recorded under its identifier."""
        death = self.death_records.get(identifier)
        if death is not None and death.turn == turn:
            del self.death_records[identifier]

    def _order_deaths(self) -> None:
        """The deaths' order, oldest first, from the records alone, as a loaded world has them."""
        self._death_order = deque(sorted((death.turn, identifier) for identifier, death in self.death_records.items()))

    # Temperament

    def _experience(self, agent: Bitzkey, event: str) -> None:
        """Shift temperament after an experience; intellect sets how far, more for the moody and less
        for the steady. The resilient take fright less, and the fragile more."""
        plasticity = (0.2 + 0.8 * agent.intelligence) * (1 + MOODINESS * (2 * agent.feeling("moodiness") - 1))
        for trait, change in EXPERIENCES[event].items():
            if trait == "fear" and change > 0:
                change *= 1 + RESILIENCE * (1 - 2 * agent.feeling("resilience"))
            agent.mind[trait] = max(0.0, min(float(TRAIT_MAX), agent.mind[trait] + change * TRAIT_MAX * plasticity))

    @staticmethod
    def _settle(agent: Bitzkey) -> None:
        """Let learned temperament drift slowly back toward the inborn values."""
        for trait in TEMPERAMENT:
            agent.mind[trait] += (agent.inborn[trait] - agent.mind[trait]) * TEMPERAMENT_RELAPSE

    # Decisions and learning

    def _think(self, agent: Bitzkey) -> None:
        """One animal senses, learns from its previous decision's outcome, then chooses and acts."""
        self._think_all([agent])

    def _think_all(self, agents: list[Bitzkey]) -> None:
        """Animals think at once, in phases, so that their brains can be worked as one batch: all
        sense the world as it stands; all their brains value the actions open to them; all learn
        from their previous decisions; all choose; then each acts in turn, finding the world as
        those before it left it. What herd-mates learn from watching is learnt last, all together."""
        # Every hunter first surveys its territory, so that all then sense the same world whatever
        # their order (and the C++ version can sense on every core at once).
        for agent in agents:
            self._survey(agent)
        plans = []
        for agent in agents:  # all sense the world as it stands
            senses, options, situation = self._sense(agent, surveyed=True)
            self._note_place(agent, senses)
            if agent.last_action in TRAVELLED:
                if situation["threat"]:
                    self._experience(agent, "ambushed")
                elif (situation["grass"] or situation["grass_here"]) and not agent.last_senses[GRASS_SEEN]:
                    self._experience(agent, "discovery")
            plans.append((agent, senses, options, situation))
        paid: dict[int, int] = {}  # each caller's payoffs this turn, once all have sensed
        for agent, _, _, situation in plans:
            self._pay_callers(agent, situation, paid)
        # A brain idle this turn isn't asked: one that can only rest (asleep with nothing to startle it, or spent),
        # with no lesson waiting on what it values now, its last turn having been as forced. Nothing it would say is used.
        startling = (ACTIONS.index("flee"), ACTIONS.index("defend"))
        idle = [(agent.exhausted or (SLEEP and self.resting_time(agent) and not agent.aloft_at_sea
                                     and not any(option in startling for option in options)))
                and not (agent.last_senses is not None and (FORCED_LESSONS or not agent.last_forced or agent.last_panicked))
                for agent, _, options, _ in plans]
        # Heeding the respected (see HEED_RESPECT): each hearer of a caller of its kind it respects, its goal felt less.
        respect: dict[int, float] = {}  # by plan: the gain on that call's pull
        if (HEED_RESPECT > 0 or HEED_REGARD > 0 or GOAL_YIELD > 0) and not DEAF:
            for index, (agent, senses, options, situation) in enumerate(plans):
                caller = situation.get("heard_from")
                if (idle[index] or not isinstance(caller, Bitzkey) or caller is agent or agent.species == "plant"
                        or not caller.alive or caller.species != agent.species):
                    continue
                kin = self._family(agent, caller)
                regard = 1.0 if kin else max(0.0, min(1.0, self._regard_for(agent, caller)))
                known = kin or self._herd_mate(agent, caller) or any(one.identifier == caller.identifier for one in agent.known)
                respected = 1.0 if known else regard  # its herd and those it knows wholly, as family
                if respected <= 0:
                    continue
                if GOAL_YIELD > 0:
                    senses[GOAL_URGENCY_SENSE] *= 1.0 - GOAL_YIELD * respected
                    senses[GOAL_DESIRE_SENSE] *= 1.0 - GOAL_YIELD * respected
                if HEED_RESPECT > 0 or HEED_REGARD > 0:
                    respect[index] = 1.0 + HEED_RESPECT * respected + HEED_REGARD * regard
        # The other brains, of a shape, are worked as one batch: valued together, then taught together.
        groups: dict[tuple[int, int], list[int]] = {}
        for index, (agent, *_) in enumerate(plans):
            if not idle[index]:
                groups.setdefault((agent.brain.depth, agent.brain.width), []).append(index)
        batches = []
        values: list[list[float]] = [[0.0] * len(OUTPUTS) for _ in plans]
        for members in groups.values():
            batch = BrainBatch([plans[index][0].brain for index in members])
            for row, valued in zip(members, batch.values(np.array([plans[index][1] for index in members])).tolist()):
                values[row] = valued
            batches.append((batch, members))
        # Influence (see INFLUENCE_JOY): each hearer of a call, of a share of them, thought again with what it heard taken out.
        if (INFLUENCE_JOY > 0 or INFLUENCE_LESSON > 0) and not DEAF:
            for index, (agent, senses, options, situation) in enumerate(plans):
                heard = situation.get("heard_from")  # the caller it heard, if any
                heard_from = heard if isinstance(heard, int) else (heard.identifier if heard is not None else -1)
                if idle[index] or heard_from < 0 or heard_from == agent.identifier or agent.species == "plant":
                    continue
                if INFLUENCE_SAMPLE < 1.0 and whim(agent.identifier ^ 0x494E464C, self.turn) >= INFLUENCE_SAMPLE:
                    continue
                heard_odds = choice_odds(values[index], options)
                deaf_odds = choice_odds(list(agent.brain.values(scrambled(senses, agent.identifier ^ self.turn))), options)
                if ORDER_SAMPLE > 0 and agent.heard_unit_count >= 2 and whim(agent.identifier ^ 0x4F524445, self.turn) < ORDER_SAMPLE:
                    turned = choice_odds(list(agent.brain.values(reversed_units(senses, agent.heard_unit_count))), options)
                    tally = self.message_tally.setdefault(agent.species, {"order_judged": 0, "order_moved": 0.0})
                    tally["order_judged"] = tally.get("order_judged", 0) + 1
                    tally["order_moved"] = tally.get("order_moved", 0.0) + 0.5 * sum(abs(heard_odds.get(o, 0.0) - turned.get(o, 0.0)) for o in options)
                moved = sum(abs(heard_odds.get(option, 0.0) - deaf_odds.get(option, 0.0)) for option in options)
                agent.influence_given = min(1.0, 0.5 * moved / max(0.05, INFLUENCE_SAMPLE))
                agent.influence_turn, agent.influence_kind, agent.influence_sound = self.turn, 0, -1
                caller = self.find_agent(heard_from)
                if caller is not None:  # what that call held, as it was made
                    made = self.turn - 1
                    agent.influence_kind = (4 if caller.concept_spoke_turn == made else 3 if caller.name_spoke_turn == made
                                            else 2 if caller.deed_spoke_turn == made else 1 if caller.lexicon_spoke_turn == made else 0)
                    agent.influence_sound = caller.call - FIRST_CALL if caller.call >= FIRST_CALL else -1
        # Speak as heard: each about to learn from a call it made hears it as one who heard it would, weighed against
        # hearing nothing or any one sound (see hearing_itself, understood).
        for index, (agent, *_) in enumerate(plans):
            agent.call_understood = agent.silence_understood = 0.0
            if (SPEAK_AS_HEARD > 0 and OUTSIDE_FORESIGHT > 0 and FORESIGHT_LEARNING > 0 and not idle[index]
                    and agent.last_senses is not None and agent.last_call >= FIRST_CALL):
                heard = [agent.brain.values(senses) for senses in self.hearing_itself(agent)]
                agent.call_understood = self.understood(agent, heard)
                agent.silence_understood = self.understood_silence(agent, heard)
        comforts = [self._comfort(agent, situation) + self._hearth(agent, situation) for agent, _, _, situation in plans]
        self._share_hearths(plans)
        lessons: dict[int, tuple] = {}  # by plan: what came of its last choice, to learn from
        changes: dict[int, list[float]] = {}  # by plan: what came, to teach what it foresaw
        for index, ((agent, _, options, _), valued, comfort) in enumerate(zip(plans, values, comforts)):
            if agent.last_senses is not None and (FORCED_LESSONS or not agent.last_forced or agent.last_panicked):  # a panicked flight teaches
                # What came of its last choice: whatever raised its health (fullness counting with it) or
                # its mood was a success, whatever lowered them a failure, by how much; both may happen.
                reward = (agent.reward + self._wellbeing(agent) - agent.last_wellbeing
                          + comfort - agent.last_comfort)
                # Having chosen to sit the weather out, it feels it the more (Resting unease); asleep or spent, it had
                # no choice.
                if ACTIONS[agent.last_choice] == "rest" and not agent.last_forced:
                    reward -= RESTING_UNEASE * plans[index][3].get("exposure", 0.0)
                if CUE_DESIRE > 0 and agent.cue_sound >= 0 and 0 <= agent.last_choice < len(ACTIONS) and reward > 0:
                    if agent.cue_wanted == agent.last_choice:  # what it wanted, found
                        reward += agent.cue_want
                    if agent.cue_tally is None:
                        agent.cue_tally = [[0.0] * len(ACTIONS) for _ in range(CALL_COUNT)]
                    row = agent.cue_tally[agent.cue_sound]
                    for deed in range(len(row)):
                        row[deed] *= CUE_KEEP
                    about = (int(whim(agent.identifier ^ 0x43554542, self.turn) * len(ACTIONS)) % len(ACTIONS) if CUE_BLIND > 0
                             else agent.last_choice)
                    row[about] += 1.0
                changes[index] = what_changed(agent.species, agent.last_senses, plans[index][1])
                agent.agency = agent.surprised_u = 0.0  # unknown, unless judged below
                if agent.expected is not None and FORESIGHT_LEARNING > 0:  # what came, against what it imagined
                    agent.surprise = sum(abs(change - max(-1.0, min(1.0, foreseen))) for change, foreseen in zip(changes[index], agent.expected)) / len(FORESEEN)
                    agent.change_size = sum(abs(change) for change in changes[index]) / len(FORESEEN)
                    agent.surprised_turn = self.turn
                    reward += SURPRISE_JOY * (0.5 + agent.feeling("curiosity")) * agent.surprise
                    if PROGRESS_JOY > 0:  # its errors falling: joy in getting better (see PROGRESS_JOY)
                        agent.progress = 0.0
                        fast, slow = max(0.0, min(1.0, PROGRESS_FAST)), max(0.0, min(1.0, PROGRESS_SLOW))
                        for thing, (change, foreseen) in enumerate(zip(changes[index], agent.expected)):
                            error = abs(change - max(-1.0, min(1.0, foreseen)))
                            if agent.error_fast[thing] == 0.0 and agent.error_slow[thing] == 0.0:  # its first: both start there
                                agent.error_fast[thing] = agent.error_slow[thing] = error
                            agent.error_fast[thing] += fast * (error - agent.error_fast[thing])
                            agent.error_slow[thing] += slow * (error - agent.error_slow[thing])
                            agent.progress += max(0.0, agent.error_slow[thing] - agent.error_fast[thing])
                        reward += PROGRESS_JOY * (0.5 + agent.feeling("curiosity")) * agent.progress
                    # Its agency, felt (see AGENCY): how much better its own deed pictured foresaw what came than nothing
                    # pictured; and its surprise as a share, 0 foreseen exactly. As the C++ version's.
                    if agent.expected_plain is not None:
                        plain = sum(abs(change - max(-1.0, min(1.0, foreseen))) for change, foreseen in zip(changes[index], agent.expected_plain)) / len(FORESEEN)
                        if AGENCY > 0 and plain + agent.surprise > 1e-9:
                            agent.agency = (plain - agent.surprise) / (plain + agent.surprise)
                    if agent.surprise + agent.change_size > 1e-9:
                        agent.surprised_u = agent.surprise / (agent.surprise + agent.change_size)
                best_call = max(valued[call_output(call)] for call in (SILENT, *plans[index][3]["calls"]))
                # What its call is taught: the whole turn, or by the Call baseline only the call's own part.
                agent.call_whole = reward + self._discount(agent) * best_call + CALL_HABIT * agent.habit_pull + SPEAK_AS_HEARD * agent.call_understood
                agent.call_part = agent.call_pleasure + CALL_HABIT * agent.habit_pull + SPEAK_AS_HEARD * agent.call_understood - self._call_cost(agent)
                call_target = (limited_value(agent.call_whole) if CALL_BASELINE <= 0 else
                               limited_value((1 - CALL_BASELINE) * agent.call_whole + CALL_BASELINE * agent.call_part))
                if 0 <= agent.last_choice < len(ACTIONS) and not agent.last_forced:  # getting used to it (see REWARD_ADAPTATION)
                    habit = agent.habit.get(agent.last_choice, 0.0)
                    felt = reward
                    if REWARD_ADAPTATION > 0:
                        reward -= REWARD_ADAPTATION * (1.5 - agent.feeling("patience")) * max(0.0, habit)
                    agent.habit[agent.last_choice] = habit + max(0.0, min(1.0, ADAPT_RATE)) * (felt - habit)
                target = limited_value(reward + self._discount(agent) * max(valued[option] for option in options))
                agent.surge *= max(0.0, min(1.0, SURGE_DECAY))  # the surge fades, and a turn far better than foreseen lifts it
                if SURGE_THRESHOLD > 0 and agent.chosen_turn == self.turn - 1:
                    gap = target - agent.chosen_value
                    if agent.gap_spread <= 0:  # its first: the usual starts there, generously spread
                        agent.gap_mean, agent.gap_spread = gap, 0.25
                    else:
                        excess = (gap - agent.gap_mean) / max(agent.gap_spread, SURGE_SPREAD_FLOOR) * (0.5 + agent.feeling("moodiness"))
                        lift = min(1.0, excess / (2.0 * SURGE_THRESHOLD))
                        if excess > SURGE_THRESHOLD and lift > agent.surge:
                            agent.surge, agent.surge_turn = lift, self.turn
                        agent.gap_spread += SURGE_BASELINE * (abs(gap - agent.gap_mean) - agent.gap_spread)
                        agent.gap_mean += SURGE_BASELINE * (gap - agent.gap_mean)
                lessons[index] = (target, reward, call_target)  # within the Value limit
                if reward > 0:  # a lesson learnt from a choice that turned out well
                    self._experience(agent, "lesson")
        self._gauge_understanding(plans)  # how well each one's pointing was understood
        self._credit_callers(plans, lessons)  # what each one's call did to those who heard it, before any learns
        for batch, members in batches:
            self._learn_batch(batch, [(plans[index][0], *lessons[index]) if index in lessons else None for index in members],
                              [plans[index][0] for index in members])
            for index, change in changes.items():
                if index in members and FORESIGHT_LEARNING > 0:
                    self._foresee(plans[index][0], change, plans[index][1])
                if index in members:  # the self-model's lessons
                    self._know_itself(plans[index][0], lessons[index][0], change)
            for index in members:  # what each values beyond the Value limit, taught back to it
                self._rein_in(plans[index][0], plans[index][1], values[index])
        amplified: dict[int, list[float]] = {}  # by plan: what the respected call's stronger pull added to each action
        for index, gain in respect.items():  # thought again with the call taken out, the call's pull made the stronger
            agent, senses = plans[index][0], plans[index][1]
            deaf = agent.brain.values(deafened(senses))
            raw = list(values[index])
            values[index] = list(values[index])
            for action in range(len(ACTIONS)):
                values[index][action] = float(deaf[action] + gain * (raw[action] - deaf[action]))
            amplified[index] = [values[index][action] - raw[action] for action in range(len(ACTIONS))]
        actions = []
        # Naming: the caller each heard tell of something last turn, and of what (taken before any tells again).
        told = {}
        for index, (agent, senses, options, situation) in enumerate(plans):
            caller = situation.get("heard_from")
            if (NAMING > 0 and caller is not None and caller is not agent and caller.alive and caller.named >= 0
                    and caller.named_turn == self.turn - 1):
                told[index] = caller
        # Gossip: a name heard this turn, of another than itself or the caller, weighed for all, then taken in (see GOSSIP).
        hearsay = []
        for index, (agent, senses, options, situation) in enumerate(plans):
            if GOSSIP <= 0 or idle[index] or agent.called_turn != self.turn or agent.called_one < 0 or agent.word_from < 0:
                continue
            caller, named = self.find_agent(agent.word_from), self.find_agent(agent.called_one)
            if (caller is None or named is None or not caller.alive or not named.alive or named is caller or named is agent
                    or caller is agent):
                continue
            view = self._raw_regard_for(caller, named)
            trust = 1.0 if self._family(agent, caller) else max(0.0, min(1.0, self._regard_for(agent, caller)))
            weight = GOSSIP * trust * max(0.0, min(1.0, caller.call_urgency)) * agent.feeling("sociability")
            if view != 0.0 and weight > 0.0:
                hearsay.append((agent, named, view, weight))
        for agent, named, view, weight in hearsay:
            knew = any(one.identifier == named.identifier for one in agent.known)
            before = self._raw_regard_for(agent, named)
            self._note_deed(agent, named, view, weight, "plain", True, False)
            tally = self.gossip_tally[agent.species]
            tally["heard"] += 1
            tally["ill"] += view < 0
            tally["hearsay"] += not knew
            tally["shift"] += abs(self._raw_regard_for(agent, named) - before)
        chosen = {}
        for index, ((agent, senses, options, situation), valued, comfort) in enumerate(zip(plans, values, comforts)):
            calls_valued = valued
            if self._primal_fear(agent, situation["hunter"]):
                # Overcome: it panics, fleeing the hunter, or freezes where it stands, whatever its brain wants.
                if self.random.random() < PRIMAL_FREEZE * (1 - agent.intelligence):
                    situation["frozen"] = True
                    options = [ACTIONS.index("rest")]
                else:
                    situation["panic"] = True
                    options = [ACTIONS.index("flee")]
            elif agent.panicked and situation["assailant"]:
                # Fight or flight, decided by fear: it breaks off and flees its assailant.
                situation["hunter"] = situation["assailant"]
                situation["panic"] = True
                options = [ACTIONS.index("flee")]
            elif situation["fire"] and not self._fire_friendly(agent, situation["fire"]) and self.random.random() < FIRE_PANIC:
                situation["hunter"] = None  # it runs from the fire
                situation["panic"] = True
                options = [ACTIONS.index("flee")]
            elif (situation.get("retry_to") is not None and ACTIONS.index("address") in options
                  and whim(agent.identifier ^ 0x52455452, self.turn) < agent.feeling("sociability")):
                options = [ACTIONS.index("address")]  # unanswered, it must say its word again, the more surely the more sociable
            if agent.exhausted:  # spent: it can do nothing but rest, whatever it fears
                situation["panic"] = situation["frozen"] = False
                options = [ACTIONS.index("rest")]
            elif (SLEEP and self.resting_time(agent) and not agent.aloft_at_sea and not situation.get("panic")
                  and not situation.get("frozen")):  # its night: it rests, unless startled awake by a hunter or a blow
                options = [ACTIONS.index("rest")] + [option for option in options if ACTIONS[option] in ("defend", "flee")]
            hungriest = max((min(100.0, child.hunger) for child in situation.get("young", ())), default=0.0)  # of its infants about it
            valued = add_instincts(agent, valued, options, agent.hunger, hungriest)
            self._add_scruples(agent, valued, situation)
            valued = hope_for_untried(agent, valued, options)
            if (agent.meant_turn == self.turn and agent.meant_liked and not agent.meant_for_other and agent.meant_deed >= 0 and DUTY_SWAY != 0
                    and agent.meant_deed in options):  # told: its duty sways it
                valued = list(valued)
                valued[agent.meant_deed] += brain_rules.TEMPERATURE * DUTY_SWAY * math.log(max(0.01, self.duty(agent)))
            agent.cue_sound = agent.cue_wanted = -1
            agent.cue_want = 0.0
            if CUE_DESIRE > 0 and not idle[index]:  # a sound it heard stirs wanting what that sound has come before
                loudest = 0.0
                for sound in range(CALL_COUNT):
                    heard_now = senses[HEARD_CALL_SENSES[sound]]
                    if heard_now > loudest:
                        loudest, agent.cue_sound = heard_now, sound
                if agent.cue_sound >= 0 and agent.cue_tally:
                    row, total, top, wanted = agent.cue_tally[agent.cue_sound], 0.0, 0.0, -1
                    for option in options:
                        if 0 <= option < len(ACTIONS):
                            total += row[option]
                            if row[option] > top:
                                top, wanted = row[option], option
                    if wanted >= 0 and total > 0:
                        agent.cue_wanted = wanted
                        agent.cue_want = CUE_DESIRE * top / total * min(1.0, total / 5.0)
                        valued = list(valued)
                        valued[wanted] += agent.cue_want
            sights = self._imagine(agent, senses, options, calls_valued, situation) if not idle[index] else {}
            if sights:  # each against the others, so imagining favours none of them over the rest of its options
                mean = sum(foreseen_worth(sight) for sight in sights.values()) / len(sights)
                valued = list(valued)
                trust = 1.0 - CERTAINTY_TRUST * max(0.0, min(1.0, calls_valued[UNSURE_OUTPUT]))
                for option, sight in sights.items():
                    valued[option] += IMAGINATION * trust * (foreseen_worth(sight) - mean)
            odds = choice_odds(valued, options)
            roll = self.random.random()
            explore = self.random.random()
            restless = self.random.random()
            call_roll = self.random.random()
            # In peril, with a hunter or threat near, struck, or starving, it heeds its brain alone: curiosity pales.
            peril = bool(situation["hunter"] or situation["threats"] or situation["assailant"] or agent.hunger >= 100)
            curiosity = agent.feeling("curiosity")
            choice = options[-1]
            if not peril and len(options) > 1 and explore < CURIOUS_EXPLORATION * curiosity:
                # Curious, it tries any of its options, whatever its brain makes of them.
                choice = options[min(len(options) - 1, int(roll * len(options)))]
            else:
                for option in options:
                    roll -= odds[option]
                    if roll < 0:
                        choice = option
                        break
                # Restless, or bored of whatever it chose, it does another of its options, the likelier the longer since
                # it last did it; a hungry animal is never bored off its meal.
                restlessness = (RESTLESS_CURIOSITY * (0.5 + curiosity) if ACTIONS[choice] == "rest" else 0.0) + BOREDOM_DRIVE * agent.boredom
                if not peril and not self._hungry_meal(agent, choice) and len(options) > 1 and restless < restlessness:
                    others = [option for option in options if option != choice]
                    pick = restless / restlessness * sum(0.01 + self._novelty(agent, option) for option in others)
                    for option in others:
                        choice = option
                        pick -= 0.01 + self._novelty(agent, option)
                        if pick < 0:
                            break
            # Surging, it keeps to what it did (see SURGE_PERSIST); and how this choice stands to its last.
            agent.choice_kind = 0
            if (not peril and agent.surge > 0 and agent.last_choice >= 0 and choice != agent.last_choice and agent.last_choice in options
                    and whim(agent.identifier ^ 0x53555247, self.turn) < SURGE_PERSIST * agent.surge):
                choice, agent.choice_kind = agent.last_choice, 3
            elif choice == agent.last_choice:
                agent.choice_kind = 1
            elif choice < len(ACTIONS) and agent.last_tried.get(ACTIONS[choice], 0) + BOREDOM_HORIZON < self.turn + 1:
                agent.choice_kind = 2
            if not peril and len(options) > 1:  # the same few things weary it; something long undone, or a needed meal, refreshes it
                fresh = 1.0 if self._hungry_meal(agent, choice) else self._novelty(agent, choice)
                agent.boredom = max(0.0, min(1.0, agent.boredom + BOREDOM_RISE * (1.0 - fresh) - BOREDOM_RELIEF * fresh))
                agent.last_tried[ACTIONS[choice]] = self.turn + 1
            # The urge to speak: the young and sociable go up to one they may address, now and then, whatever they chose.
            if (not peril and not idle[index] and ACTIONS[choice] != "address" and ACTIONS.index("address") in options
                    and whim(agent.identifier ^ 0x42414241, self.turn) < babble_urge(agent) * agent.feeling("sociability")):
                choice = ACTIONS.index("address")
                situation["babble_addressed"] = True
            action = ACTIONS[choice]
            if not situation.get("panic") and not situation.get("frozen"):  # a panicked flight, or freezing, was no choice
                self.insights.record(agent.species, agent.profile, (ACTIONS[option] for option in options), action)
            agent.odds = {ACTIONS[option]: chance for option, chance in odds.items()}
            # And what it calls as it does it: by its brain alone, one asleep, spent or frozen with fear keeping silent.
            previous_call, previous_sounds = agent.last_call, list(agent.last_sounds)  # should it be watched and say it again
            agent.call, agent.last_call, agent.intent = SILENT, -1, -1
            agent.sounds, agent.last_sounds = [-1, -1], [-1, -1]
            agent.call2, agent.last_call2, agent.sounds2, agent.last_sounds2 = -1, -1, [-1, -1], [-1, -1]
            if not idle[index]:  # what its brain made of what it chose, to judge the turn against
                agent.chosen_value = valued[choice] - (amplified[index][choice] if index in amplified and choice < len(ACTIONS) else 0.0)  # its brain's own, unswayed
                agent.chosen_turn = self.turn
                heeded = situation.get("heard_from")
                agent.call_heeded = -1 if heeded is None else heeded.identifier
            agent.call_kind = 0
            chosen[index] = choice
            if POINTING > 0 and not idle[index] and 0 <= situation.get("pointed", -1) < len(OUTSIDE_SENSES):  # a finger read: how surprised by that thing as it heard
                thing = situation["pointed"]
                agent.pointed_by, agent.pointed_thing, agent.pointed_turn = situation["pointed_from"], thing, self.turn
                agent.pointed_off = (max(0.0, min(1.0, abs(senses[OUTSIDE_SENSES[thing]] - agent.foresaw[thing])))
                                     if agent.has_foresaw else -1.0)
            # Attention: hearing a call, or seeing one point, whether to attend to that one, by its brain's odds.
            agent.attend_choice = -1
            # Priority: hearing one it regards, it turns to that caller, the more surely the more sociable.
            if (POINTING > 0 and not idle[index] and situation.get("attend_to", -1) >= 0 and ATTEND_REGARD > 0
                    and agent.attend_choice < 0):
                regard_caller = self.find_agent(situation["attend_to"])
                if (regard_caller is not None and regard_caller.alive and regard_caller is not agent):
                    regard = max(0.0, min(1.0, self._regard_for(agent, regard_caller)))
                    if regard > 0 and whim(agent.identifier ^ 0x52454741, self.turn) < ATTEND_REGARD * regard * agent.feeling("sociability"):
                        agent.attend_choice = ATTEND_FORCED
                        agent.attending, agent.attend_turn = situation["attend_to"], self.turn
            if (POINTING > 0 and not idle[index] and situation.get("attend_to", -1) >= 0 and situation.get("attend_known")
                    and KNOWN_ATTEND > 0
                    and whim(agent.identifier ^ 0x4B4E4F57, self.turn) < KNOWN_ATTEND * agent.feeling("sociability")):
                agent.attend_choice = ATTEND_FORCED  # one it knows: it turns to that one unbidden
                agent.attending, agent.attend_turn = situation["attend_to"], self.turn
            elif POINTING > 0 and not idle[index] and situation.get("attend_to", -1) >= 0:
                roll, picked = whim(agent.identifier ^ 0x41545445, self.turn), ATTEND
                leaning = list(calls_valued)  # the curious lean to attend, the incurious to ignore
                curious = ATTEND_CURIOSITY * 2 * (agent.feeling("curiosity") - 0.5)
                leaning[ATTEND + ATTEND_YES] += curious
                leaning[ATTEND + ATTEND_NO] -= curious
                for output, chance in choice_odds(leaning, [ATTEND + ATTEND_YES, ATTEND + ATTEND_NO], CALL_TEMPERATURE).items():
                    roll -= chance
                    picked = output
                    if roll < 0:
                        break
                agent.attend_choice = picked - ATTEND
                if agent.attend_choice == ATTEND_YES:
                    agent.attending, agent.attend_turn = situation["attend_to"], self.turn
            itchy, startled, surprise = self._naming_itch(agent, senses, situation, valued, idle[index])
            agent.named = -1
            if not idle[index] and not situation.get("frozen"):
                # With cues, pain and panic cry out, and by its intellect it voices its cue by instinct or chooses its call.
                forced = -1
                # Watched, it says it again, sounds and point alike, till none watches, one is less surprised by the
                # thing, or it flees; pain and panic still cry out first (see WATCHED_REPEAT).
                repeating = (WATCHED_REPEAT > 0 and situation.get("watched") and agent.call_turn == self.turn - 1
                             and previous_call >= FIRST_CALL and choice != ACTIONS.index("flee")
                             and not (agent.understood_count > 0 and agent.understood_sum > 0))
                repeated = False
                cried_out = instinct_called = False  # a scream, crying out or moved by instinct afraid or hurt (see VOLUME)
                if CUES and (situation.get("panic") or agent.struck_turn >= self.turn - 1):
                    forced, agent.call_kind = cue_cry(agent), 1
                    cried_out = True
                elif ACTIONS[choice] == "address" and situation.get("retry_to") is not None and agent.word_call >= FIRST_CALL:
                    forced = agent.word_call  # its word again, as it said it
                    agent.sounds = list(agent.word_sounds)
                elif ACTIONS[choice] == "learn" and situation.get("learn_by") is not None:  # the word heard, said back
                    forced = situation["learn_by"].call
                    agent.sounds = list(situation["learn_by"].sounds)
                elif repeating:
                    forced, repeated = previous_call, True
                    agent.sounds = list(previous_sounds)
                elif CUES and whim(agent.identifier ^ 0x5A17, self.turn) >= agent.intelligence:
                    forced = agent_cue(agent, choice) if whim(~agent.identifier ^ 0x5A17, self.turn) < CUE_URGE else SILENT
                    agent.call_kind = 2
                elif CUES:
                    agent.call_kind = 3
                if forced >= 0:
                    agent.call = forced
                else:
                    weighed = calls_valued
                    if CUES:  # the cue of what it does favoured, the more for the sociable
                        weighed = np.array(calls_valued, dtype=float)
                        weighed[call_output(agent_cue(agent, choice))] += CUE_FAVOUR + CUE_SOCIABILITY * (agent.feeling("sociability") - 0.5)
                    if itchy:  # the itch to tell lifts every sound alike over silence
                        weighed = np.array(weighed, dtype=float)
                        lift = NAMING * agent.itch * agent.intelligence * (0.5 + agent.feeling("sociability"))
                        for call in range(FIRST_CALL, FIRST_CALL + CALL_COUNT):
                            weighed[call_output(call)] += lift
                    offered = [call for call in situation["calls"] if ACTIONS[choice] != "address" or call >= FIRST_CALL]  # addressing one, it says something
                    odds = choice_odds(weighed, [call_output(call) for call in offered or [SILENT]], CALL_TEMPERATURE)
                    if ECHO > 0 and startled >= 0 and agent.echo_of[startled][0] > 0:
                        odds = echo_odds(odds, call_output(FIRST_CALL + agent.echo_of[startled][0] - 1),
                                         call_output(FIRST_CALL), call_output(FIRST_CALL + CALL_COUNT - 1))
                    for output, chance in odds.items():
                        call_roll -= chance
                        agent.call = output - len(ACTIONS)
                        if call_roll < 0:
                            break
                    # Silent by its brain's choice, the young may babble anyway: the call its brain liked best but silence.
                    if agent.call == SILENT and whim(agent.identifier ^ 0x42414242, self.turn) < babble_urge(agent):
                        best = None
                        for call in offered or [SILENT]:
                            output = call_output(call)
                            if call != SILENT and (best is None or weighed[output] > weighed[best]):
                                best = output
                        if best is not None:
                            agent.call = best - len(ACTIONS)
                            situation["babbled"] = True
                    # By instinct (see INSTINCT_INTELLECT): moved, it calls, the sound its brain likes best.
                    if agent.call == SILENT and self.instinct_wish(agent, bool(situation.get("panic"))) >= 0:
                        best = None
                        for call in offered or [SILENT]:
                            output = call_output(call)
                            if call != SILENT and (best is None or weighed[output] > weighed[best]):
                                best = output
                        if best is not None:
                            agent.call = best - len(ACTIONS)
                            instinct_called = True
                # Its word for what it wishes (see WISH_WORDS): calling, it may say that, as sure as it is of it.
                word_said = False
                if WISH_WORDS > 0 and WISH_SPEAK > 0 and INTENT > 0 and forced < 0 and agent.call >= FIRST_CALL:
                    wish = self.choose_wish(agent, calls_valued, bool(situation.get("panic")))
                    key = agent.wish_word[wish] if wish >= 0 else -1
                    if key >= 0 and WISH_FIT > 0 and not self._wish_fits(agent, wish, choice) and whim(agent.identifier ^ 0x46495457, self.turn) < WISH_FIT:
                        learn_wish_word(agent, wish, key, WISH_HABIT)  # thought though not said: kept as if said
                        key = -1  # withheld: the moment does not fit (see WISH_FIT)
                    if key >= 0 and whim(agent.identifier ^ 0x57574F52, self.turn) < WISH_SPEAK * agent.wish_sure[wish] * (0.5 + agent.feeling("sociability")):
                        own = key % WORD_KEYS  # said in its own voice, whoever's word it was
                        agent.call = FIRST_CALL + own // 36
                        first_sound, second_sound = own // 6 % 6 - 1, own % 6 - 1
                        agent.sounds = [first_sound, second_sound if first_sound >= 0 else -1]
                        word_said = True
                        agent.wish_said_turn = self.turn
                # A sound may run on: at each place after the first, it stops or adds one of the five, by its brain alone.
                for place in range(1, min(CALL_LENGTH, MAX_SOUNDS)) if forced < 0 and not word_said and agent.call >= FIRST_CALL else ():
                    roll, picked = whim(agent.identifier * MAX_SOUNDS + place, self.turn), sound_output(place, -1)
                    odds = choice_odds(calls_valued, [sound_output(place, sound) for sound in range(-1, CALL_COUNT)], CALL_TEMPERATURE)
                    if ECHO > 0 and startled >= 0 and agent.echo_of[startled][place] > 0:
                        odds = echo_odds(odds, sound_output(place, agent.echo_of[startled][place] - 1),
                                         sound_output(place, 0), sound_output(place, CALL_COUNT - 1))
                    for output, chance in odds.items():
                        roll -= chance
                        picked = output
                        if roll < 0:
                            break
                    sound = picked - sound_output(place, 0)
                    if sound < 0:
                        break  # it stopped
                    agent.sounds[place - 1] = sound
                # And it may go on to a second word (see CALL_WORDS), sound by sound, by its brain alone.
                for place in range(min(CALL_LENGTH, MAX_SOUNDS)) if CALL_WORDS > 1 and forced < 0 and not word_said and agent.call >= FIRST_CALL else ():
                    roll, picked = whim((agent.identifier ^ 0x57320000) + place, self.turn), word2_output(place, -1)
                    for output, chance in choice_odds(calls_valued, [word2_output(place, sound) for sound in range(-1, CALL_COUNT)], CALL_TEMPERATURE).items():
                        roll -= chance
                        picked = output
                        if roll < 0:
                            break
                    sound = picked - word2_output(place, 0)
                    if sound < 0:
                        break  # it stopped
                    if place == 0:
                        agent.call2 = FIRST_CALL + sound
                    else:
                        agent.sounds2[place - 1] = sound
                # A deed-word said to it (see DEEDS_SIZE): choosing to speak, it says the word back as it does what it guesses.
                echoed = (forced < 0 and agent.call >= FIRST_CALL and DEEDS_SIZE > 0 and situation.get("learn_by") is not None
                          and situation.get("learn_thing", -1) == POINT_SELF_THING and ACTIONS[choice] != "learn")
                if echoed:
                    agent.call, agent.sounds = situation["learn_word"][0], list(situation["learn_word"][1])  # as it was heard
                    agent.call2, agent.sounds2 = -1, [-1, -1]  # the word alone
                    agent.echo_turn = self.turn
                # Answering: saying back or guessing the word of one that spoke to it, else calling back to its kind's loudest caller.
                learn_by = situation.get("learn_by")
                if (echoed or ACTIONS[choice] == "learn") and learn_by is not None:
                    situation["answers"][1] = learn_by.identifier
                elif agent.call >= FIRST_CALL and situation["heard_from"] is not None and situation["heard_from"] is not agent:
                    situation["answers"][1] = situation["heard_from"].identifier
                # How loud (see VOLUME): crying out, or moved by instinct afraid or struck, it screams; else its brain chooses.
                agent.volume, agent.volume_choice = SHOUT, -1
                if VOLUME > 0 and agent.call >= ALERT_CALL:
                    afraid_or_hurt = bool(situation.get("panic")) or agent.struck_turn >= self.turn - 1
                    if cried_out or (instinct_called and afraid_or_hurt):
                        agent.volume = SCREAM
                    else:
                        roll, picked = whim(agent.identifier ^ 0x564F4C55, self.turn), VOLUME_OUTPUT + SHOUT
                        for output, chance in choice_odds(calls_valued, [VOLUME_OUTPUT + volume for volume in range(VOLUME_CHOICES)], CALL_TEMPERATURE).items():
                            roll -= chance
                            picked = output
                            if roll < 0:
                                break
                        agent.volume = agent.volume_choice = picked - VOLUME_OUTPUT
                agent.last_call, agent.last_sounds = agent.call, list(agent.sounds)
                agent.last_call2, agent.last_sounds2 = agent.call2, list(agent.sounds2)
                agent.call_turn = self.turn
                if agent.call >= FIRST_CALL:
                    agent.voiced_turn = self.turn
                best_sound = max(calls_valued[call_output(call)] for call in range(FIRST_CALL, FIRST_CALL + CALL_COUNT))
                agent.quiet_wish = float(calls_valued[call_output(SILENT)] - best_sound)  # see PARENT_HUSH
                if INTENT > 0 and agent.call >= FIRST_CALL:  # with Intent, the wish it values most as it calls
                    ready = agent.can_breed
                    agent.intent = self.choose_wish(agent, calls_valued, bool(situation.get("panic")))
                    if PROMISE_TURNS > 0 and own_to_do(agent.intent):  # a word given (see PROMISE_TURNS)
                        agent.promise_wish, agent.promise_turn, agent.promise_state = agent.intent, self.turn, 0
                    if agent.intent == WISH_BREED and not ready and UNREADY_BREED_CALL > 0:
                        agent.reward -= UNREADY_BREED_CALL  # see UNREADY_BREED_CALL
                if POINTING > 0 and agent.call >= FIRST_CALL:  # and what it points at, by its brain's odds, as it picks a sound
                    roll, picked = whim(agent.identifier ^ 0x504F494E, self.turn), POINT
                    learning_one = (ACTIONS[choice] == "learn" and situation.get("learn_by") is not None
                                    and situation.get("learn_thing", -1) == POINT_ONE_THING)
                    one = self.one_to_point_at(agent, situation.get("learn_one", -1) if learning_one else -1) if NAMES_SIZE > 0 else -1
                    target = one
                    if echoed:
                        picked = POINT_SELF  # its guess is what it does
                    elif (ACTIONS[choice] == "learn" and situation.get("learn_by") is not None and situation.get("learn_thing", -1) >= 0
                            and whim(agent.identifier ^ 0x494E5349, self.turn) < LEARN_INSIGHT * agent.mind["intellect"] / TRAIT_MAX):
                        picked = point_output(situation["learn_thing"])  # it sees what the speaker meant, the more surely the cleverer
                        if learning_one:
                            target = situation.get("learn_one", -1)
                    elif repeated and agent.point >= 0 and agent.point_turn == self.turn - 1:
                        picked = point_output(agent.point)  # the same thing again
                        target = agent.point_one
                    elif ACTIONS[choice] == "address" and situation.get("retry_to") is not None and agent.word_point >= 0:
                        picked = point_output(agent.word_point)  # what it pointed at as it first said the word
                        target = agent.word_one
                    else:
                        for output, chance in choice_odds(calls_valued, [POINT + thing for thing in range(len(OUTSIDE_SENSES))] + ([POINT_ONE] if one >= 0 else []) + ([POINT_SELF] if DEEDS_SIZE > 0 else []),
                                                          CALL_TEMPERATURE).items():
                            roll -= chance
                            picked = output
                            if roll < 0:
                                break
                    agent.prior_point, agent.prior_point_turn, agent.prior_point_one = agent.point, agent.point_turn, agent.point_one
                    agent.point = ((POINT_ONE_THING if target >= 0 else -1) if picked == POINT_ONE else POINT_SELF_THING if picked == POINT_SELF
                                   else picked - POINT)
                    agent.point_one = target if agent.point == POINT_ONE_THING else (agent.last_choice if ACTIONS[choice] == "address" else choice) if agent.point == POINT_SELF_THING else -1  # what it did before addressing
                    agent.point_turn = self.turn
                    # A thing it has a word for: it says that word, the more surely the more sociable (see LEXICON_SPEAK).
                    cried = CUES and (situation.get("panic") or agent.struck_turn >= self.turn - 1)
                    if (LEXICON_SIZE > 0 and LEXICON_SPEAK > 0 and not cried and not repeated and ACTIONS[choice] != "learn"
                            and not (ACTIONS[choice] == "address" and situation.get("retry_to") is not None)):
                        pairing = WISH_THING > 0 and MESSAGE_UNITS > 0 and agent.wish_said_turn == self.turn  # see WISH_THING
                        for word in agent.lexicon:
                            if word[3] != agent.point:
                                continue
                            if pairing:  # after its wish word, not in its stead
                                if whim(agent.identifier ^ 0x50414952, self.turn) < WISH_THING * agent.feeling("sociability"):
                                    agent.pair_turn, agent.pair_call, agent.pair_thing = self.turn, word[0], word[3]
                                    agent.pair_sounds = [word[1], word[2]]
                                    word[5] += 1
                                break
                            if whim(agent.identifier ^ 0x4C455853, self.turn) < LEXICON_SPEAK * agent.feeling("sociability"):
                                agent.call = agent.last_call = word[0]
                                agent.sounds, agent.last_sounds = [word[1], word[2]], [word[1], word[2]]
                                agent.voiced_turn = agent.lexicon_spoke_turn = self.turn
                                word[5] += 1
                            break
                    # A deed it has a word for, pointing at itself: it says that word.
                    if (DEEDS_SIZE > 0 and LEXICON_SPEAK > 0 and agent.point == POINT_SELF_THING and not cried and not repeated and not echoed
                            and ACTIONS[choice] != "learn" and not (ACTIONS[choice] == "address" and situation.get("retry_to") is not None)):
                        for word in agent.deeds:
                            if word[3] != agent.point_one:
                                continue
                            if whim(agent.identifier ^ 0x44454544, self.turn) < LEXICON_SPEAK * agent.feeling("sociability"):
                                agent.call = agent.last_call = word[0]
                                agent.sounds, agent.last_sounds = [word[1], word[2]], [word[1], word[2]]
                                agent.voiced_turn = agent.deed_spoke_turn = self.turn
                                word[5] += 1
                            break
                    # An idea on its mind, pointing at itself and saying no deed-word: its concept-word (see CONCEPTS_SIZE).
                    if (CONCEPTS_SIZE > 0 and LEXICON_SPEAK > 0 and agent.point == POINT_SELF_THING and agent.deed_spoke_turn != self.turn
                            and not cried and not repeated and not echoed and ACTIONS[choice] != "learn"
                            and not (ACTIONS[choice] == "address" and situation.get("retry_to") is not None) and agent.concepts):
                        topic = self.concept_on_mind(agent)
                        for word in agent.concepts:
                            if word[3] != topic:
                                continue
                            if whim(agent.identifier ^ 0x434F4E43, self.turn) < LEXICON_SPEAK * agent.feeling("sociability"):
                                agent.call = agent.last_call = word[0]
                                agent.sounds, agent.last_sounds = [word[1], word[2]], [word[1], word[2]]
                                agent.voiced_turn = agent.concept_spoke_turn = self.turn
                                word[5] += 1
                            break
                    # One it has a name for: it says that name, as it says a word.
                    if (NAMES_SIZE > 0 and LEXICON_SPEAK > 0 and agent.point == POINT_ONE_THING and not cried and not repeated
                            and ACTIONS[choice] != "learn" and not (ACTIONS[choice] == "address" and situation.get("retry_to") is not None)):
                        for name in agent.names:
                            if name[3] != agent.point_one:
                                continue
                            if whim(agent.identifier ^ 0x4E414D45, self.turn) < LEXICON_SPEAK * agent.feeling("sociability"):
                                agent.call = agent.last_call = name[0]
                                agent.sounds, agent.last_sounds = [name[1], name[2]], [name[1], name[2]]
                                agent.voiced_turn = agent.name_spoke_turn = self.turn
                                name[5] += 1
                            break
                if ACTIONS[choice] == "address" and agent.call >= FIRST_CALL and agent.point_turn == self.turn:  # a word, with its point
                    again = situation.get("retry_to") is not None and agent.call == agent.word_call
                    agent.word_tries = agent.word_tries + 1 if again else 0
                    agent.word_turn, agent.word_call, agent.word_sounds, agent.word_point = self.turn, agent.call, list(agent.sounds), agent.point
                    agent.word_one = agent.point_one
                if ((ACTIONS[choice] == "learn" and situation.get("learn_by") is not None and agent.call == situation["learn_by"].call)
                        or (echoed and agent.call == situation["learn_word"][0])):
                    agent.learn_turn, agent.learn_from = self.turn, situation["learn_by"].identifier  # and whether it guessed right
                    agent.learn_correct = (agent.point_turn == self.turn and agent.point == situation["learn_thing"]
                                           and (agent.point < len(OUTSIDE_SENSES) or agent.point_one == situation.get("learn_one", -1)))
                    agent.learn_gain = 0.0
                    agent.learn_call = agent.call
                    agent.learn_thing, agent.learn_sounds = situation["learn_thing"], list(agent.sounds)
                    agent.learn_one = situation.get("learn_one", -1)
                # Its urgency, carried in its call's tag: the strongest of what stirs it, surprise, a threat in sight (the
                # more for the fearful), hunger and pain.
                threat = senses[SENSES.index("threat_closeness")] * (0.5 + agent.fearfulness) / 1.5
                pain = 1 - max(0.0, agent.health) / agent.max_health
                agent.call_urgency = max(0.0, min(1.0, max(max(surprise, default=0.0), threat, min(100.0, agent.hunger) / 100, pain)))
                if itchy and forced < 0 and agent.call >= FIRST_CALL:  # it told, surprised
                    agent.named, agent.named_turn, agent.surprised = startled, self.turn, list(surprise)
            heard_sounds = situation.get("loudest_sounds")
            if ECHO > 0 and startled >= 0 and heard_sounds is not None:  # echo: the call heard, kept against what surprised it
                agent.echo_of[startled] = [sound + 1 for sound in heard_sounds]
            self._keep_habit(agent, senses)  # how its call kept to its habits, and the call remembered
            # What its memory now holds, written as it chose, unless its brain wasn't asked (asleep or spent, it keeps what
            # it held); and the senses it chose by before, while each choice since wrote its memory, to learn back in time.
            if agent.last_senses is not None and agent.last_wrote and MEMORY_STEPS > 0:
                agent.past = [agent.last_senses, *agent.past][:MEMORY_STEPS]
            else:
                agent.past = []
            agent.last_wrote = not idle[index]
            if not idle[index]:
                agent.held = memory_after(calls_valued, agent.held)
            agent.expected = sights.get(choice)
            agent.expected_plain = list(calls_valued[FORESIGHT:FORESIGHT + len(FORESEEN)]) if agent.expected is not None else None
            # The self-model (see SELF_FORESIGHT): what its brain foresees of itself as it chooses, and of the one it knows
            # nearest; where it turns its focus, by its brain's odds, and its schema of that focus. As the C++ version's.
            agent.own_guess = agent.other_target = -1
            if not idle[index]:
                def guessed(first: int) -> int:
                    return sum((1 if calls_valued[first + bit] > 0 else 0) << bit for bit in range(IMAGINED_BITS))
                agent.unsure = max(0.0, min(1.0, calls_valued[UNSURE_OUTPUT]))
                if SELF_FORESIGHT > 0:
                    agent.own_guess = guessed(OWN_CHOICE)
                if OTHER_FORESIGHT > 0 and situation.get("known_one", -1) >= 0:
                    agent.other_target, agent.other_guess = situation["known_one"], guessed(OTHER_CHOICE)
                agent.gazer, agent.gazer_focus = situation.get("gazer", -1), situation.get("gazer_focus", -1)
                agent.gazed_at = bool(situation.get("gazed_at", False))
                agent.reflected = bool(situation.get("reflected", False))
                agent.gazer_turn = self.turn if agent.gazer >= 0 else -1
                if OTHER_FOCUS_FORESIGHT > 0 and agent.gazer >= 0:  # see OTHER_FOCUS_FORESIGHT
                    agent.other_focus = [float(calls_valued[OTHER_FOCUS + kind]) for kind in range(FOCUS_KINDS)]
                    agent.other_focus_turn = self.turn
                if FOCUS_DIM > 0:
                    focus_values = list(calls_valued)
                    tire = FOCUS_BOREDOM * FOCUS_TIRE_STEP * (1.5 - agent.feeling("patience"))  # tired of each kind, without limit (see FOCUS_BOREDOM)
                    for kind in range(FOCUS_KINDS):
                        focus_values[FOCUS + kind] = calls_valued[FOCUS + kind] - tire * agent.focus_tired[kind]
                    odds = dict(choice_odds(focus_values, [FOCUS + kind for kind in range(FOCUS_KINDS)]))
                    roll, picked = whim(agent.identifier ^ 0x464F4355, self.turn) * sum(odds.values()), FOCUS + FOCUS_KINDS - 1
                    for output, chance in odds.items():
                        roll -= chance
                        picked = output
                        if roll < 0:
                            break
                    agent.hold_choice = -1
                    if CAPTURE_RATE > 0:  # the unsensed pulls build; the strongest past the threshold takes its focus unless held (see CAPTURE_RATE)
                        held = agent.focus_turn >= 0 and agent.focus >= 0
                        hold_odds = dict(choice_odds(calls_valued, [HOLD + HOLD_ON, HOLD + HOLD_LET]))
                        hold_roll, hold = whim(agent.identifier ^ 0x484F4C44, self.turn) * sum(hold_odds.values()), HOLD + HOLD_LET
                        for output, chance in hold_odds.items():
                            hold_roll -= chance
                            hold = output
                            if hold_roll < 0:
                                break
                        agent.hold_choice, agent.hold_turn = hold - HOLD, self.turn
                        if agent.hold_choice == HOLD_ON:
                            agent.hunger += HOLD_COST * agent.burn
                        pull_rate = min(max(CAPTURE_RATE * (1.5 - agent.feeling("patience")), 0.0), 1.0)
                        near = [0.0] * FOCUS_KINDS
                        for thing, sense in enumerate(OUTSIDE_SENSES):
                            near[FOCUS_OF[thing]] = max(near[FOCUS_OF[thing]], float(senses[sense]))
                        strongest = -1
                        for kind in range(FOCUS_KINDS):
                            if held and kind == agent.focus:
                                agent.focus_pull[kind] = 0.0
                                continue
                            noise = CAPTURE_NOISE * (2 * whim(agent.identifier ^ (0x50554C00 + kind), self.turn) - 1)
                            agent.focus_pull[kind] += pull_rate * (2 * near[kind] + noise - agent.focus_pull[kind])
                            if agent.focus_pull[kind] > CAPTURE_THRESHOLD and (strongest < 0 or agent.focus_pull[kind] > agent.focus_pull[strongest]):
                                strongest = kind
                        if strongest >= 0 and strongest != picked - FOCUS:
                            if agent.hold_choice == HOLD_ON:
                                agent.resisted_turn = self.turn
                            else:
                                picked = FOCUS + strongest
                                agent.captured_turn = self.turn
                                agent.focus_pull[strongest] = 0.0
                    agent.focus_held = agent.focus_held + 1 if agent.focus_turn >= 0 and picked - FOCUS == agent.focus else 1
                    recovery = min(max(FOCUS_RECOVERY, 0.0), 1.0)  # the kind turned to tires; the rest rest (see FOCUS_RECOVERY)
                    agent.focus_tired = [tired + 1 if kind == picked - FOCUS else tired * (1 - recovery) for kind, tired in enumerate(agent.focus_tired)]
                    agent.prior_focus, agent.focus, agent.focus_turn = agent.focus, picked - FOCUS, self.turn
                    agent.forecast, agent.forecast_turn = agent.schema, agent.schema_turn  # see SCHEMA_FORECAST
                    agent.schema = [max(0.0, min(1.0, calls_valued[SCHEMA + kind])) for kind in range(FOCUS_KINDS)]
                    agent.schema_turn = self.turn
            if SCHEMA_FORECAST > 0:
                agent.forecast_senses, agent.forecast_senses_turn = agent.last_senses, (agent.last_senses_turn if agent.last_senses is not None else -1)
            agent.last_senses = senses
            agent.last_senses_turn = self.turn
            agent.prior_choice = agent.last_choice
            agent.last_choice = choice
            agent.last_forced = len(options) == 1
            agent.last_panicked = bool(situation.get("panic"))
            agent.last_wellbeing = self._wellbeing(agent)
            agent.last_comfort = comfort
            agent.reward = -BOREDOM_UNEASE * agent.boredom
            agent.joy_mark = agent.reward  # its joys from here on are known by what it rises above this (see DESIRE)
            agent.liked = 0.0
            agent.call_pleasure = 0.0
            agent.assailant = None  # the chance to strike back, or need to flee, passes with this turn's choice
            agent.panicked = False
            agent.alarm = agent.herd_assailant = agent.kill_alert = None
            actions.append((agent, action, situation))
        if MESSAGE_UNITS > 0:
            self._speak_units(actions)
        for index, (hearer, _, _, _) in enumerate(plans):  # a caller relieved: one who heard it is then less surprised
            if NAMING <= 0 or idle[index]:
                continue
            if hearer.told_by >= 0 and hearer.told_turn == self.turn - 1:  # its foresight made as it heard, judged now
                caller = self.find_agent(hearer.told_by)
                if caller is not None and caller.alive and hearer.outside_surprise < hearer.told_surprise:
                    caller.relieved = True
            hearer.told_by = told[index].identifier if index in told else -1
            hearer.told_turn, hearer.told_surprise = self.turn, hearer.outside_surprise
        for agent, action, situation in actions:  # each in turn, in the world as those before it left it
            if agent.alive:
                self._act(agent, action, situation)
        self._settle_fights()
        self._settle_help()
        self._settle_promises()
        self._learn_witnessed()

    def _survey(self, agent: Bitzkey) -> None:
        """A hunter's view of its territory: how crowded with rivals, and whether its prey are common
        enough to hunt; and for any animal, the food about it against its memory of it."""
        if agent.species != "plant":
            agent.plenty = self._food_about(agent)
            agent.plenty_known = agent.plenty if agent.plenty_known < 0 else agent.plenty_known + (agent.plenty - agent.plenty_known) / DAY_LENGTH
        if agent.species in TERRITORY:
            agent.rivalry, agent.own_rivalry = self._territory(agent)
            agent.hunts_grazers, agent.hunts_omnivores = self._prey_switching(agent)
            if agent.species == "omnivore":
                agent.hunts_predators = self._other_food(agent) <= OMNIVORE_PREDATOR_FOOD

    def _sense(self, agent: Bitzkey, surveyed: bool = False) -> tuple[list[float], list[int], dict]:
        """What an animal senses, the actions open to it, and its situation, surveying its territory
        first unless it already has this turn."""
        if not surveyed:
            self._survey(agent)
        neighbors = self._nearby(agent, 1)
        # Close enough to breed with: the most dominant willing partner, the first found on a tie.
        # An envious one wants the best-provided mate too.
        envy = self._envy_of(agent)
        mate = max((other for other in self._nearby(agent, MATE_REACH) if self._compatible(agent, other)
                    and ((not other.infant and not other.feeble) if BLIND_BREEDING > 0 else other.can_breed)),  # blind: any willing adult
                   key=lambda other: other.mind["dominance"] + TRAIT_MAX * envy * self._possessions(other), default=None)
        nurseries = self._free_cells_near(agent)
        prey = [other for other in neighbors if self._preys_on(agent, other)]
        threats = [other for other in neighbors if self._preys_on(other, agent)]
        target = max(prey, key=lambda other: self._damage(agent, other) / other.health, default=None)
        threat = max(threats, key=lambda other: self._damage(other, agent), default=None)
        around = self._nearby(agent, 2)
        kin = sum(other.species == agent.species for other in around)
        others = sum(other.species not in (agent.species, "plant") for other in around)
        sight = self._sight_now(agent)
        grazes = agent.species != "predator"
        grass_here = grazes and self.grass.get((agent.x, agent.y), 0) > 0
        grass = self._nearest_grass(agent, sight) if grazes else None
        carrion = self._nearest_carrion(agent, sight) if agent.species != "grazer" else None  # grazers don't scavenge
        kill = self._nearest_kill(agent, sight) if agent.species in ("omnivore", "predator") else None
        prey_sight = sight + (PREDATOR_SIGHT if agent.species == "predator" else 0)
        quarry, hunter, suitor, flora = self._look_around(agent, sight, prey_sight)
        if BLIND_BREEDING > 0:
            suitor = None  # blind: none is seen to be ready
        if HUNTERS_HEAR and quarry is None and agent.species in ("predator", "omnivore"):  # prey it heard call, out of sight
            nearest = None
            for other in self._nearby(agent, MAX_CALL_REACH):
                if DEAF or other.call < FIRST_CALL or other.call_turn != self.turn - 1 or other.spoke_alone or not other.alive or not self._preys_on(agent, other):
                    continue
                away = abs(other.x - agent.x) + abs(other.y - agent.y)
                if away <= call_reach(other) and (nearest is None or away < nearest or (away == nearest and other.identifier < quarry.identifier)):
                    nearest, quarry = away, other
        shoot_at = practise_on = None
        if agent.bow_uses > 0:  # what it might shoot at: the prey it would hunt, else the nearest foe; and a plant to practise on
            if quarry is not None and abs(quarry.x - agent.x) + abs(quarry.y - agent.y) <= sight:
                shoot_at = quarry
            foe_away = plant_away = sight + 1
            for other in self._nearby(agent, sight):
                if other is agent or not other.alive:
                    continue
                away = abs(other.x - agent.x) + abs(other.y - agent.y)
                if away > sight:
                    continue
                if other.species == "plant":
                    if away < plant_away:
                        plant_away, practise_on = away, other
                elif quarry is None and away < foe_away and self._is_foe(agent, other):
                    foe_away, shoot_at = away, other
        call_range = {"predator": MATING_CALL_RANGE, "omnivore": OMNIVORE_MATING_CALL_RANGE}.get(agent.species, 0.0)
        if BLIND_BREEDING <= 0 and suitor is None and call_range > 0 and agent.can_breed:  # the mating call reaches further
            suitor = next((other for other in self._nearby(agent, int(call_range * sight), sighted=False)
                           if self._compatible(agent, other) and other.can_breed), None)
        if suitor is not None and not suitor.leader and self._leaders > 0 and agent.can_breed:  # a leader in sight is courted first
            suitor = next((other for other in self._nearby(agent, sight) if other is not agent and other.leader and other.alive
                           and other.can_breed and self._compatible(agent, other)), suitor)
        assailant = next((other for other in neighbors if other.identifier == agent.assailant), None)
        herd_assailant = next((other for other in neighbors if other.identifier == agent.herd_assailant), None)
        defend_target = assailant or herd_assailant
        if defend_target is None and (agent.assailant is not None or agent.herd_assailant is not None):  # struck from afar: one in sight to answer
            defend_target = next((other for other in self._nearby(agent, sight) if other.alive
                                  and other.identifier in (agent.assailant, agent.herd_assailant)), None)
        herd, herd_near, herd_middle = self._herd(agent)
        own_young = [] if not agent.children else [  # its own young, still infants, within its sight
            other for other in self._nearby(agent, sight)
            if agent.identifier in (other.mother, other.father) and other.infant]
        young = len(own_young)
        kind = [other for other in self._nearby(agent, sight) if other is not agent and other.alive and self._same_kind(agent, other)]
        oldest = max(kind, key=lambda other: other.age, default=None)  # the oldest of its kind in sight
        teacher = next((other for other in kind if other.identifier == agent.taught_by), None)  # the elder who taught it
        students = [other for other in kind
                    if abs(other.x - agent.x) + abs(other.y - agent.y) <= 1 and self._willing_student(agent, other)]
        pupil, lesson = None, -1  # one beside it worth tutoring, and in what
        for other in kind:
            if abs(other.x - agent.x) + abs(other.y - agent.y) <= 1 and not self._is_foe(agent, other):
                lesson = self._lesson_for(agent, other, self.turn)
                if lesson >= 0:
                    pupil = other
                    break
        here = self._climate[agent.y]
        discomfort = agent.climate_steps(here)
        # The nearest row it would feel at home in, however far, and the same only if within sight.
        home = self._comfort_row(agent, self.height) if discomfort else None
        comfort = home if home is not None and abs(home[1] - agent.y) <= sight else None
        home_distance = (0.0 if not discomfort else 1.0 if home is None
                         else min(1.0, abs(home[1] - agent.y) / (0.5 * self.height)))
        seen_hunter = hunter  # what it sees itself, to alert its herd to
        alarm_source = None
        if agent.alarm is not None:
            alarm_source = next((other for other in self._nearby(agent, ALARM_REACH) if other.identifier == agent.alarm), None)
            if hunter is None and alarm_source is not None:
                hunter = alarm_source  # the herd's alarm: flight from whatever struck a herd-mate, or it was alerted to
        seen_kill = kill
        meat_pile = self._nearest_pile(agent, sight, self.meat_piles) if self._any_piles else None
        if meat_pile is None and self._any_piles:
            meat_pile = self._told_pile(agent, "meat")  # or one it was shown, unseen (see TOLD_MEMORY)
        # cooked food in sight first, then raw, then cooked food smelt beyond sight
        reach = min(MAX_SIGHT, max(sight, round(sight * SMELL_REACH)))
        seen = lambda cell: cell is not None and abs(cell[0] - agent.x) + abs(cell[1] - agent.y) <= sight
        cooked_meat = self._nearest_pile(agent, reach, self.cooked_meat_piles) if self._any_piles else None
        eat_meat = cooked_meat if seen(cooked_meat) else meat_pile or cooked_meat
        fire = None
        if self.fires:
            sx, sy = self.tie_side(agent)
            for dx, dy in SEEN_WITHIN[sight]:
                cell = (agent.x + sx * dx, agent.y + sy * dy)
                if self.fires.get(cell, (0,))[0] > self.turn and self.in_view(agent, *cell):
                    fire = cell
                    break
        stone_pile = self._nearest_pile(agent, sight, self.stone_piles) if self._any_piles else None
        bone_pile = self._nearest_pile(agent, sight, self.bone_piles) if self._any_piles else None
        wood_pile = self._nearest_pile(agent, sight, self.wood_piles) if self._any_piles else None
        if self._any_piles:
            stone_pile = stone_pile or self._told_pile(agent, "stone")
            bone_pile = bone_pile or self._told_pile(agent, "bone")
            wood_pile = wood_pile or self._told_pile(agent, "wood")
        gear_pile, gear_kind = None, None
        room = agent.load < agent.capacity  # a tool beside those it has, if it has room to carry it
        for kind in GEAR_KINDS[:5] if self._any_piles else ():
            wields = kind in GEAR_KINDS[:3]
            if (agent.has_tool(GEAR_KINDS.index(kind) + 1) or not room) if wields else agent.armour_worn:
                continue
            gear_pile = self._nearest_pile(agent, sight, self.gear_piles[kind])
            if gear_pile:
                gear_kind = kind
                break
        if self._any_piles and gear_pile is None and not agent.bow:  # a bow, carried apart from all else
            gear_pile = self._nearest_pile(agent, sight, self.gear_piles["bow"])
            gear_kind = "bow" if gear_pile else None
        fruit_pile = self._nearest_pile(agent, sight, self.fruit_piles) if self._any_piles else None
        alerted_kill = None
        if agent.kill_alert is not None:  # a pack-mate's alert: a fresh kill it may not see itself
            alerted_kill = next((corpse for corpse in self._kills.get(agent.kill_alert, ()) if self._feeds_on(agent, corpse) and not self._spares(agent, corpse)),
                                None)
            if kill is None:
                kill = alerted_kill

        available = {"go_east", "go_west", "walk_east", "walk_west"}
        if not agent.aloft_at_sea:  # a flyer can't rest over the sea
            available.add("rest")
        shores = [0.0] * 4  # north, south, east and west: the nearest shore it can't cross
        if self.has_sea and agent.terrain not in ("avian", "amphibious"):
            for heading, (dx, dy) in enumerate(((0, -1), (0, 1), (1, 0), (-1, 0))):
                for cells in range(1, sight + 1):
                    y = agent.y + dy * cells
                    if not 0 <= y < self.height:
                        break
                    if not self._can_enter(agent, ((agent.x + dx * cells) % self.width, y)):
                        shores[heading] = 1 - (cells - 1) / sight
                        break
        if grass_here:
            available.add("eat")
        if grass:
            available.add("forage")
        if flora:
            available.add("browse")
        if carrion:
            available.add("scavenge")
        if kill:
            available.add("feast")
        # A pack keeps to its temperature as a herd does: a predator courts and hunts only toward a row no further
        # from its home temperature than where it stands.
        pack = agent.species == "predator"
        if suitor and self._may_breed(agent, suitor) and (not pack or self._homeward(agent, suitor.y, discomfort)):
            available.add("court")  # courting only a partner it could then breed with
        if mate and nurseries and self._may_breed(agent, agent if BLIND_BREEDING > 0 else mate):  # blind: its own readiness alone
            available.add("breed")
        if quarry and (not pack or self._homeward(agent, quarry.y, discomfort)):
            available.add("hunt")
        if target:
            available.add("attack")
        if hunter and (alarm_source is not None or abs(hunter.x - agent.x) + abs(hunter.y - agent.y)
                       <= self._flee_range(agent, herd_near)):
            available.add("flee")  # only from a hunter close by, unless the herd raised the alarm
        if defend_target and (agent.species != "grazer" or agent.trait("strength") > GRAZER_DEFENCE_STRENGTH or agent.bow_uses > 0):
            available.add("defend")  # a grazer only when strong enough, or with arrows to shoot
        spread = 1 if agent.infant else HERD_SPREAD * (1 - agent.fearfulness)  # an infant wants to be right among them
        if herd_middle is not None and abs(herd_middle[0] - agent.x) + abs(herd_middle[1] - agent.y) > spread:
            # The more fearful it is, the closer it keeps to the herd's middle, but not where the
            # middle is further from its home temperature than here.
            if self._homeward(agent, herd_middle[1], discomfort):
                available.add("herd")
        uprootable = None
        if agent.species == "grazer" and agent.hunger >= UPROOT_HUNGER:
            uprootable = next((other for other in neighbors if other.species == "plant"), None)
            if uprootable is not None and self._food_supply(agent) < UPROOT_FOOD and not self._convinced(agent, "empathy"):
                available.add("uproot")  # starving, with food scarce: it may tear into a plant beside it
        tears = "uproot" in available
        # Food to carry off, with room for it; what it carries to put down; a pile with food in it for this gut.
        if agent.load < agent.capacity:
            if kill or eat_meat:
                available.add("take_meat")
            if flora or tears or fruit_pile or self._nearest_pile(agent, sight, self.cooked_fruit_piles):
                available.add("take_fruit")
            if stone_pile:
                available.add("take_stone")
            if bone_pile:
                available.add("take_bone")
            if wood_pile:
                available.add("take_wood")
        known = lambda action: agent.crafts >> CRAFTS.index(action) & 1
        # A tool beside those it has, one of each kind at most: what it holds in hand goes to its pack (see _arrange).
        # From what it has at hand (see _at_hand); a bow or wagon it cannot finish, worked on with a part it carries.
        if known("make_bone_axe") and not agent.has_tool(BONE_AXE) and self._has_set(agent, 0, neighbors):
            available.add("make_bone_axe")
        if known("make_club") and not agent.has_tool(CLUB) and self._has_set(agent, 2, neighbors):
            available.add("make_club")
        if known("make_stone_axe") and not agent.has_tool(STONE_AXE) and self._has_set(agent, 4, neighbors):
            available.add("make_stone_axe")
        if known("make_bow") and (self._can_finish(agent, "make_bow") or self._can_add(agent, 5)):
            available.add("make_bow")
        if shoot_at is not None:
            available.add("shoot")
        if practise_on is not None:
            available.add("practise")
        if not agent.armour_worn:  # a bone axe or club in hand goes to its pack (see _arrange)
            if known("make_bone_armour") and self._has_set(agent, 1, neighbors):
                available.add("make_bone_armour")
            if known("make_wood_armour") and self._has_set(agent, 3, neighbors):
                available.add("make_wood_armour")
        if gear_pile:
            available.add("take_gear")
        if agent.weapon:
            available.add("drop_weapon")
        if agent.any_tool and not self.sea(agent.x, agent.y):
            available.add("dig")
        axe = agent.has_tool(BONE_AXE) or agent.has_tool(STONE_AXE)
        timber = None  # a plant beside it to fell, bare or bearing, else the bearing one it sees
        if axe:
            timber = next((other for other in neighbors if other.species == "plant" and other.alive), None) or flora
        # A farmed plant, on worked land, the kindest won't fell; a wild one is fair game.
        if timber is not None and not ((timber.x, timber.y) in self.arable and self._convinced(agent, "empathy")):
            available.add("cut")
        if known("make_wagon") and not self.sea(agent.x, agent.y) and (self._can_finish(agent, "make_wagon") or self._can_add(agent, 6)):
            available.add("make_wagon")
        wagon_near = None  # a wagon no one drags, within a step
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            near = self.parked.get(((agent.x + dx) % self.width, agent.y + dy))
            if near:
                wagon_near = near[0]
                break
        if agent.wagon < 0 and wagon_near is not None:
            available.add("hitch")
        if agent.wagon >= 0:
            available.add("unhitch")
        if agent.armour_worn:
            available.add("drop_armour")
        if agent.carried_stone:
            available.add("drop_stone")
        if agent.carried_bone:
            available.add("drop_bone")
        if agent.carried_wood:
            available.add("drop_wood")
        dressable = kill if kill else carrion
        if agent.species == "grazer":
            dressable = self._nearest_carrion(agent, sight)  # it won't eat one, but may dress it
        if dressable:
            available.add("dress")
        if agent.carried_meat + agent.cooked_meat:
            available.add("drop_meat")
        if agent.carried_fruit + agent.cooked_fruit:
            available.add("drop_fruit")
        cooked_fruit = self._nearest_pile(agent, reach, self.cooked_fruit_piles) if self._any_piles else None
        eat_fruit = cooked_fruit if seen(cooked_fruit) else fruit_pile or cooked_fruit
        beside_fire = fire is not None and abs(fire[0] - agent.x) + abs(fire[1] - agent.y) <= 1
        if agent.any_tool and agent.carried_stone + agent.carried_wood and (agent.x, agent.y) not in self.shelters and not self.sea(agent.x, agent.y):
            available.add("construct")
        square = (agent.x, agent.y)
        if self._can_crush(agent):
            if agent.scavenger > 0 and MEAT_PORTION * agent.digestion > 0:
                available.add("eat_marrow")
            if square in self.arable and square not in self.fertilized:
                available.add("fertilize")
        if (axe and dressable is not None and dressable.species != "plant" and not dressable.skinned
                and (self._hide_from(dressable) > agent.hide or agent.load < agent.capacity)):  # to wear, or carry
            available.add("skin")
        envied = 0.0  # how much better the best possessions it sees are than its own
        if GEAR_SENSE == 0 and envy > 0:  # none sensed or felt in the raw gear test
            mine = self._possessions_as(agent, agent)  # each weighed by its own desires
            envied = max([self._possessions_as(other, agent) - mine for other in self._nearby(agent, sight) if other is not agent and other.alive and other.species != "plant"], default=0.0)
            envied = max(0.0, envied)
        # The nearest foe in sight; possessions to claim from those beside it, or to give a friend beside it.
        foes = [abs(other.x - agent.x) + abs(other.y - agent.y) for other in self._nearby(agent, sight)
                if other is not agent and other.alive and other.species != "plant" and self._is_foe(agent, other)]
        foe_closeness = 1.0 - (min(foes) - 1) / max(1, sight) if foes else 0.0
        claim_from = claim = gift_to = gift = None
        cuts = self._cuts.get(agent.species, (2.0, 2.0, 2.0))
        taker = TAKE_LEVEL < 1 and self._take_drive(agent) > cuts[1] and self._fight_of(agent.identifier) is None
        giver = GIVE_LEVEL < 1 and self._give_drive(agent) > cuts[2]
        if taker or giver:
            for other in neighbors:
                if other is agent or not other.alive or other.species == "plant" or other.infant:
                    continue
                if taker and claim_from is None and self._fight_of(other.identifier) is None:
                    better = self._best_possession(other) if GEAR_SENSE == 1 else self._better_possession(agent, other)
                    if better is not None:
                        claim_from, claim = other, better
                if giver and gift_to is None and self._is_friend(agent, other):
                    better = self._better_possession(other, agent)
                    if better is not None:
                        gift_to, gift = other, better
        if claim_from is not None:
            available |= {"demand", "steal"}
        if gift_to is not None:
            available.add("give")
        # An offer: the deal that gains it most, giving what it would miss least, to one that would gain by it.
        trade_with = wanted_good = offered_good = None
        best_gain = 0.0
        clouded = TRADE_MISJUDGE * (1.0 - agent.intelligence)  # as it sees each kind of good, always
        for other in neighbors:
            if other is agent or not other.alive or other.species == "plant" or other.infant or self._is_foe(agent, other):
                continue
            for wanted in range(GOODS):
                if not self._holds(other, wanted):
                    continue
                gain = self._trade_gain(agent, other, wanted) + clouded * trade_bias(agent.identifier, wanted)
                if gain <= best_gain:
                    continue
                offered, least = None, 0.0
                for good in range(GOODS):
                    if good == wanted or not self._holds(agent, good) or self._trade_gain(other, agent, good) <= 0:
                        continue
                    loss = self._good_worth(agent, agent, good) + clouded * trade_bias(agent.identifier, good)
                    if offered is None or loss < least:
                        offered, least = good, loss
                if offered is None or gain <= least:
                    continue
                best_gain, trade_with, wanted_good, offered_good = gain, other, wanted, offered
        if trade_with is not None:
            available.add("offer")
        if agent.has_tool(STONE_AXE) and agent.carried_stone >= ROAD_STONES and square not in self.roads and square not in self.shelters and square not in self.sites and not self.sea(*square):
            available.add("build_road")
        if (agent.carried_stone >= FIRE_STONES or (agent.has_tool(CLUB) and agent.carried_wood > 0)) and not self.sea(agent.x, agent.y):
            available.add("light_fire")
        if agent.carried_seed and agent.browsing > 0:
            available.add("eat_seed")
        if agent.carried_seed + agent.carried_fruit and (agent.x, agent.y) in self.arable:  # a seed, else a whole fruit
            available.add("plant_seed")
        if beside_fire and agent.carried_wood:
            available.add("feed_fire")
        if beside_fire and self._food_to_cook(agent, kill, flora, meat_pile, fruit_pile):
            available.add("cook")
        # fruit eaten from a pile: a predator only cooked (PREDATOR_COOKED_FRUIT)
        fruit_edible = eat_fruit is not None and FRUIT_PORTION * self.fruit_share(agent, self.cooked_fruit_piles.get(eat_fruit, 0) > 0) > 0
        if (eat_meat and MEAT_PORTION * agent.digestion > 0) or fruit_edible:
            available.add("eat_pile")
        if ((agent.carried_meat + agent.cooked_meat > 0 and MEAT_PORTION * agent.digestion > 0) or (agent.carried_fruit + agent.cooked_fruit > 0 and FRUIT_PORTION * agent.browsing > 0)
                or (agent.cooked_fruit > 0 and FRUIT_PORTION * self.fruit_share(agent, True) > 0)):
            available.add("eat_carried")
        fletch_for = None  # arrows: for its own bow, else a bow beside it, with a wood at hand
        if known("make_bow"):
            worn = lambda archer: archer.bow and archer.bow_uses < BOW_USES  # empty, or not full
            fletch_for = agent if worn(agent) else next((other for other in neighbors if other is not agent and other.alive and other.species != "plant"
                                                         and worn(other) and not self._is_foe(agent, other)), None)
            if fletch_for is not None and self._at_hand(agent, -1, neighbors)[2] > 0:
                available.add("craft_arrows")
        store = None
        if herd_middle is not None and agent.carried_meat + agent.carried_fruit + agent.cooked_meat + agent.cooked_fruit > 0:
            store = self._herd_store(agent, herd_middle, sight)
            available.add("store_food")
        if CACHE_SPOIL > 0 and not self.sea(agent.x, agent.y) and agent.carried_meat + agent.carried_fruit > 0:
            available.add("cache")  # see CACHE_SPOIL
        alert_to = None
        if herd and ALERTS:  # with a herd to tell: a grazer of a hunter it sees, a hunter of a fresh kill it sees
            if agent.species == "grazer" and seen_hunter is not None:
                alert_to = seen_hunter
            elif agent.species in ("omnivore", "predator") and seen_kill is not None:
                alert_to = seen_kill
        fed_at = self._remembered(agent, agent.food_memory)
        if not MAP_BLIND and fed_at and agent.food_memory[:2] != (agent.x, agent.y):
            available.add("revisit")  # back to where it last fed, while it remembers
        if not agent.infant and any(child.hunger >= FEED_HUNGER for child in own_young):
            available.add("feed_young")  # once one of its infants about it is hungry, it may feed them
        if students:
            available.add("teach")
        if pupil is not None:
            available.add("tutor")
        # Whom it would address: the nearest in sight it knows (an acquaintance, a parent or its young), else the nearest
        # of its kind. As the C++ version's.
        addressee, kind, known_away, kind_away = None, None, sight + 1, sight + 1
        for other in self._nearby(agent, sight):
            if other is agent or not other.alive or other.brain is None:
                continue
            away = abs(other.x - agent.x) + abs(other.y - agent.y)
            if away > sight:
                continue
            if away < known_away and self.recognises(agent, other):
                addressee, known_away = other, away
            elif away < kind_away and other.species == agent.species:
                kind, kind_away = other, away
        if addressee is None:
            addressee = kind
        # Its word, said to one alone two turns ago and not since answered with a right guess: it may say it again.
        retry_to = None
        if (ADDRESS_RETRIES > 0 and agent.word_turn == self.turn - 2 and agent.address_turn == agent.word_turn
                and agent.address_to >= 0 and agent.word_tries < ADDRESS_RETRIES):
            other = self.find_agent(agent.address_to)
            if (other is not None and other.alive and other is not agent and abs(other.x - agent.x) + abs(other.y - agent.y) <= sight
                    and not (other.learn_turn == self.turn - 1 and other.learn_from == agent.identifier and other.learn_correct)):
                retry_to = addressee = other
        if addressee is not None:
            available.add("address")
            if agent.project_aim >= 0 and not agent.project_confided:
                available.add("confide")  # see CONFIDE_SHARE
        challenge_to = None  # a leader of its own group in sight (see CHALLENGE_GLORY)
        if agent.realm >= 0 and agent.humbled_until <= self.turn and self._fight_of(agent.identifier) is None:
            nearest = sight + 1
            for other in self._nearby(agent, sight):
                if not other.alive or not other.leader or other.realm != agent.realm or other.species != agent.species:
                    continue
                away = abs(other.x - agent.x) + abs(other.y - agent.y)
                if away <= sight and away < nearest and self._fight_of(other.identifier) is None:
                    nearest, challenge_to = away, other
        if challenge_to is not None:
            available.add("challenge")
        if agent.y > 0:
            available.update(("go_north", "walk_north"))
        if agent.y < self.height - 1:
            available.update(("go_south", "walk_south"))

        heard, caller = self._heard(agent)
        learn_by, learn_thing, learn_one = None, -1, -1
        if heard.get("addressed") and caller is not None and POINTING > 0 and LEARN_GAIN > 0 and caller.call >= FIRST_CALL:
            learn_thing = caller.pointed_at(self.turn - 1)
            learn_one = caller.pointed_one_at(self.turn - 1) if learn_thing >= len(OUTSIDE_SENSES) else -1
            if learn_thing >= len(OUTSIDE_SENSES) and learn_one < 0:
                learn_thing = -1
            if learn_thing >= 0:  # a word it may say back, pointing at what it guesses it means
                learn_by = caller
                if learn_thing != POINT_SELF_THING:  # a deed-word is said back as it acts, not by going to say it
                    available.add("learn")  # any one addressed may try; whether it does is its own choice
        heard_from = self._kin_caller(agent)
        lands, land, war = self._land_senses(agent, sight)
        standing, admired, standout = self._standing(agent, sight)
        known_found = self._known_senses(agent, caller, sight)
        senses = make_senses(
            hunger=min(1.0, agent.hunger / 100),
            health=max(0.0, agent.health / agent.max_health),
            grass_here=float(grass_here),
            grass_seen=float(grass is not None),
            grass_closeness=self._closeness(agent, grass, sight),
            mate_near=float(mate is not None),
            mate_closeness=self._closeness(agent, suitor and (suitor.x, suitor.y), sight),
            ready_to_breed=float(agent.cooldown == 0 and agent.in_heat),  # rested, and in heat
            prey_near=min(4, len(prey)) / 4,
            prey_frailty=0.0 if target is None else min(1.0, self._damage(agent, target) / target.health),
            prey_closeness=self._closeness(agent, quarry and (quarry.x, quarry.y), prey_sight),
            prey_pregnant=float(quarry is not None and bool(quarry.womb)),
            threat_near=min(4, len(threats)) / 4,
            threat_danger=0.0 if threat is None else min(1.0, self._damage(threat, agent) / agent.health),
            threat_closeness=self._closeness(agent, hunter and (hunter.x, hunter.y), sight),
            kin_near=min(3, kin) / 3,
            others_near=min(3, others) / 3,
            carrion_closeness=self._closeness(agent, carrion and (carrion.x, carrion.y), sight),
            load=min(1.0, agent.load / agent.capacity),
            meat_carried=agent.carried_meat / agent.load if agent.load else 0.0,
            fruit_carried=agent.carried_fruit / agent.load if agent.load else 0.0,
            meat_pile_closeness=self._pile_closeness(agent, meat_pile, sight),
            fruit_pile_closeness=self._pile_closeness(agent, fruit_pile, sight),
            stone_carried=agent.carried_stone / agent.load if agent.load else 0.0,
            bone_carried=agent.carried_bone / agent.load if agent.load else 0.0,
            wood_carried=agent.carried_wood / agent.load if agent.load else 0.0,
            stone_pile_closeness=self._pile_closeness(agent, stone_pile, sight),
            bone_pile_closeness=self._pile_closeness(agent, bone_pile, sight),
            wood_pile_closeness=self._pile_closeness(agent, wood_pile, sight),
            gear_pile_closeness=self._closeness(agent, gear_pile, sight), fire_closeness=self._closeness(agent, fire, sight), fire_friendly=float(fire is not None and self._fire_friendly(agent, fire)),
            wielding=float(self._gear_force(agent) > 1), armoured=float(agent.armour_worn != 0),
            foe_sheltered=float(any(foe is not None and self._safe_inside(foe) for foe in (target, defend_target))),
            arable_here=float((agent.x, agent.y) in self.arable), boredom=agent.boredom, hide_worn=agent.hide / 3, regarded=agent.regarded, envy=min(1.0, envied), fighting=float(self._fight_of(agent.identifier) is not None), foe_closeness=foe_closeness, cooking_smell=self._cooking_smell(agent, sight), prey_flanked=self._flanked(agent, target or quarry or self._opponent(agent) or claim_from), food_plenty=agent.plenty / (agent.plenty + max(0.0, agent.plenty_known)) if agent.plenty + agent.plenty_known > 0 else 0.5, fertilized_here=float((agent.x, agent.y) in self.fertilized), road_here=1.0 if (agent.x, agent.y) in self.roads else self.road_work.get((agent.x, agent.y), 0) / ROAD_TURNS, seed_carried=float(agent.carried_seed > 0),
            shelter_here=1.0 if (agent.x, agent.y) in self.shelters else self.sites.get((agent.x, agent.y), 0) / SHELTER_UNITS,
            kill_closeness=self._closeness(agent, kill and (kill.x, kill.y), sight),
            plant_closeness=self._closeness(agent, flora and (flora.x, flora.y), sight),
            assailant_near=float(assailant is not None),
            rivalry=agent.rivalry,
            counter_frailty=(0.0 if defend_target is None
                             else min(1.0, self._damage(agent, defend_target) / defend_target.health)),
            herd_near=min(3, herd_near) / 3,
            herd_closeness=(0.0 if herd_middle is None else
                            max(0.0, 1 - (abs(herd_middle[0] - agent.x) + abs(herd_middle[1] - agent.y)) / agent.sight)),
            alarm=float(agent.alarm is not None),
            kill_alert=float(alerted_kill is not None),
            herd_success=agent.seen_success,
            herd_failure=agent.seen_failure,
            climate_discomfort=min(2, discomfort) / 2,
            comfort_closeness=1.0 if not discomfort else self._closeness(agent, comfort, sight),
            age=min(1.0, agent.age / 400),
            **self._time_of_year(),
            latitude=2 * (agent.y + 0.5) / self.height - 1,
            warmth=self._warmth(agent, agent.y),
            warmth_north=self._warmth(agent, max(0, agent.y - sight)),
            warmth_south=self._warmth(agent, min(self.height - 1, agent.y + sight)),
            food_remembered=fed_at,
            danger_remembered=(self._remembered(agent, agent.danger_memory)
                               * max(0.0, self._closeness(agent, agent.danger_memory and agent.danger_memory[:2], sight))),
            home_food=self._home_food_sense(agent),
            home_direction=0.0 if home is None else (1.0 if home[1] > agent.y else -1.0),
            home_distance=home_distance,
            young_near=min(3, young) / 3,
            sea_here=float(agent.wet),
            shore_north=shores[0], shore_south=shores[1], shore_east=shores[2], shore_west=shores[3],
            stamina=agent.stamina / FULL_STAMINA,
            night=float(self.night(agent.x)),
            bow_carried=min(1.0, agent.bow_uses / BOW_USES) if BOW_USES > 0 else 0.0,
            archery=agent.archery,
            **self._parent_senses(agent, sight),
            **heard,
            **{f"memory_{neuron + 1}": held for neuron, held in enumerate(agent.held)},
            **self._map_senses(agent),
            **{name: value for name, value in known_found.items() if name not in ("known_steps", "known_one")},
            student_near=min(3, len(students)) / 3,
            **({} if oldest is None else {
                "elder_age": min(1.0, oldest.age / YEAR_LENGTH), "elder_closeness": self._closeness(agent, (oldest.x, oldest.y), sight),
                "elder_east": max(-1.0, min(1.0, (oldest.x - agent.x) / sight)),
                "elder_south": max(-1.0, min(1.0, (oldest.y - agent.y) / sight))}),
            **lands,
            **standing,
            **{trait: agent.feeling(trait) for trait in TEMPERAMENT},
            **agent.genes,
        )
        pointed, pointed_from, attend_to, watched_by, attend_known = -1, -1, -1, False, False
        if POINTING > 0:  # see ATTENTION; as the C++ version's
            # Seen pointing, heard or not: the nearest in sight whose finger is up, as it called last turn.
            pointer, pointer_closeness = None, 0.0
            watched_by = False
            for other in self._nearby(agent, sight):
                if other.attending == agent.identifier and other.attend_turn == self.turn - 1:  # watched by it
                    senses[POINTED_SENSE + 4] = 1.0
                    watched_by = True
                if other.pointed_at(self.turn - 1) < 0:
                    continue
                near = self._closeness(agent, (other.x, other.y), sight)
                if pointer is None or near > pointer_closeness:
                    pointer, pointer_closeness = other, near
            senses[POINTED_SENSE + 3] = pointer_closeness
            turn_to = caller if caller is not None else pointer
            attend_to = turn_to.identifier if turn_to is not None else -1
            attend_known = turn_to is not None and self.recognises(agent, turn_to)
            # Attending, as it chose last turn: that one's finger, the thing kept clear, all else outside dimmed.
            watched = (self.find_agent(agent.attending) if agent.attend_turn == self.turn - 1 and agent.attending >= 0
                       else None)
            if (watched is not None and watched.alive and watched is not agent
                    and abs(watched.x - agent.x) + abs(watched.y - agent.y) <= sight and self.in_view(agent, watched.x, watched.y)):
                senses[POINTED_SENSE + 2] = 1.0
                attend_to = watched.identifier  # it may keep its focus, or lose it
                attend_known = self.recognises(agent, watched)
                pointed = watched.pointed_at(self.turn - 1)
                if pointed >= 0:
                    pointed_from = watched.identifier
                    if TOLD_MEMORY > 0 and pointed < len(OUTSIDE_SENSES) and senses[OUTSIDE_SENSES[pointed]] <= 0:
                        self._tell_place(agent, watched, pointed)
                    senses[POINTED_SENSE] = 1.0
                    senses[POINTED_SENSE + 1] = (self._closeness(agent, (watched.x, watched.y), sight) if pointed == POINT_SELF_THING
                                                 else self.one_closeness(agent, watched.pointed_one_at(self.turn - 1), sight)
                                                 if pointed == POINT_ONE_THING else senses[OUTSIDE_SENSES[pointed]])
                if ATTENTION > 0:
                    for seen, sense in enumerate(OUTSIDE_SENSES):
                        if seen != pointed:
                            senses[sense] *= 1 - min(1.0, ATTENTION)
        gazer_id, gazer_focus, gazed_at, reflected = -1, -1, False, False
        if GAZE_SENSE > 0 and GAZE_RANGE > 0:  # gaze (see GAZE_SENSE); as the C++ version's
            gazer, nearest = None, 0
            for other in self._nearby(agent, min(sight, GAZE_RANGE)):
                if other.species == "plant":
                    continue
                focus = self._focus_last_turn(other)
                if focus < 0:
                    continue
                steps = abs(other.x - agent.x) + abs(other.y - agent.y)
                if gazer is None or steps < nearest:
                    gazer, gazer_focus, nearest = other, focus, steps
            own = self._focus_last_turn(agent)  # still water beside it: itself as the nearest gaze (see REFLECTION)
            if REFLECTION > 0 and own >= 0 and not self.sea(agent.x, agent.y) and whim(agent.identifier ^ 0x3E7, self.turn) < REFLECTION:
                if any(self.sea(agent.x + dx, agent.y + dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)):
                    gazer, gazer_focus = agent, own
            reflected = gazer is agent
            if gazer is not None:
                senses[GAZE_SENSES + gazer_focus] = 1.0
                gazer_id = gazer.identifier
                gazed_at = gazer_focus == FOCUS_COMPANY if reflected else self._looks_at(gazer, agent)
                senses[GAZE_SENSES + FOCUS_KINDS] = 1.0 if gazed_at else 0.0
        # The self-model (see SELF_FORESIGHT): its agency and surprise as last judged, how surprised it foresaw it would be,
        # its attention schema's foresight of its focus; and the kinds of thing it did not turn its focus to, dimmer.
        senses[AGENCY_SENSE] = agent.agency if AGENCY > 0 else 0.0
        senses[CACHE_WATCHED_SENSE] = 1.0 if agent.cache_watched else 0.0  # see CACHE_SPOIL
        senses[SURGE_SENSE] = agent.surge  # see SURGE_THRESHOLD
        if agent.startle_turn == self.turn - 1:  # see STARTLE_RATE
            senses[STARTLE_SENSE], senses[STARTLE_SENSE + 1], senses[STARTLE_SENSE + 2] = 1.0, agent.startle_east, agent.startle_south
        senses[AGENCY_SENSE + 1] = agent.surprised_u
        senses[AGENCY_SENSE + 2] = agent.unsure
        senses[WORD_KEPT_SENSE] = agent.word_kept if PROMISE_TURNS > 0 else 0.0
        senses[WORD_KEPT_SENSE + 1] = agent.fights_won
        if GEAR_SENSE == 1:  # the raw gear: the bare facts, its own and the claimed-from's, never weighed against each other
            senses[GEAR_SENSES] = self._value_of(agent, WEAPON_POSSESSION) / 2
            senses[GEAR_SENSES + 1] = self._value_of(agent, ARMOUR_POSSESSION)
            if claim_from is not None:
                senses[GEAR_SENSES + 2] = self._value_of(claim_from, WEAPON_POSSESSION) / 2
                senses[GEAR_SENSES + 3] = self._value_of(claim_from, ARMOUR_POSSESSION)
                senses[GEAR_SENSES + 4] = claim_from.hide / 3
        lesion = round(SCHEMA_LESION)  # see SCHEMA_LESION
        if agent.schema_turn == self.turn - 1 and lesion != 1:
            for kind in range(FOCUS_KINDS):
                senses[AGENCY_SENSE + 3 + kind] = agent.schema[(kind + 1) % FOCUS_KINDS if lesion == 2 else kind]
        if FOCUS_DIM > 0 and agent.focus_turn >= 0 and agent.focus >= 0:  # its own focus and how long held, across sleep
            senses[OWN_FOCUS_SENSE + agent.focus] = 1.0
            senses[OWN_FOCUS_SENSE + FOCUS_KINDS] = agent.focus_held / (agent.focus_held + FOCUS_HELD_SCALE)
        if FOCUS_DIM > 0 and agent.focus_turn == self.turn - 1 and agent.focus >= 0:
            for thing, sense in enumerate(OUTSIDE_SENSES):
                if FOCUS_OF[thing] != agent.focus:
                    senses[sense] *= 1 - min(1.0, FOCUS_DIM)
                elif FOCUS_FATIGUE > 0 and agent.focus_held > 1:  # its focus, tired by holding it (see FOCUS_FATIGUE)
                    senses[sense] *= 1 - min(min(1.0, FOCUS_DIM), FOCUS_FATIGUE * (agent.focus_held - 1))
        agent.heed_answer = -1
        word_reward = self._heed_words(agent, senses)  # what it has learnt of each thing, and of words heard, before habit dulls what it sees
        goal_unease, goal_relief = self._pursue(agent, senses, sight, available)  # and its needs and goal, likewise
        # Getting used to things (see HABITUATION). As the C++ version's.
        if HABITUATION > 0:
            weight = min(1.0, HABITUATION)
            rate = min(max(HABITUATION_RATE, 0.0), 1.0)
            for seen, sense in enumerate(OUTSIDE_SENSES):
                level = senses[sense]
                used = agent.used_to[seen]
                fresh = max(0.0, level - used)
                agent.used_to[seen] = used + rate * (level - used)
                senses[sense] = (1.0 - weight) * level + weight * fresh
        # The arena, for experiments only (see ARENA_THINGS, ARENA_BLIND). As the C++ version's.
        if ARENA_THINGS > 0:
            for kept in ARENA_ORDER[int(ARENA_THINGS):]:
                senses[OUTSIDE_SENSES[kept]] = 0.0
        meant = -1
        if LEXICON_SIZE > 0 and caller is not None and caller.call >= FIRST_CALL:  # a word it holds, heard: it knows what is meant
            agent.unknown_turn, agent.unknown_deed = self.turn, caller.prior_choice  # till found among its words (for the probe)
            for word in agent.lexicon:
                if voice_of(word) != heard_voice(agent, caller) or not self.says(caller, word[0], word[1:3]):
                    continue
                senses[MEANT_SENSE] = 1.0
                senses[MEANT_SENSE + 1] = senses[OUTSIDE_SENSES[word[3]]]
                meant = word[3]
                word[5] += 1
                agent.meant_turn, agent.meant_thing = self.turn, word[3]  # to be judged next turn (see LEXICON_HEED)
                agent.meant_close, agent.meant_deed = agent.was_close[word[3]], caller.prior_choice
                agent.word_from = caller.identifier
                agent.meant_liked = self._family(agent, caller) or self._regard_for(agent, caller) > 0
                agent.meant_by_deed = False
                agent.unknown_turn = -1
                break
        if (WISH_THING > 0 and caller is not None and caller.call >= FIRST_CALL and caller.pair_turn == caller.call_turn
                and caller.unit_count > 0 and caller.units[0][0] == UNIT_THING):  # a wish and its thing heard (see WISH_THING)
            second = caller.units[0]
            agent.pair_heard_turn, agent.pair_heard_call, agent.pair_heard_thing = self.turn, second[1], caller.pair_thing
            agent.pair_heard_sounds = [second[2], second[3]]
            agent.pair_known = False
            for word in agent.lexicon:
                if word[0] != second[1] or [word[1], word[2]] != [second[2], second[3]] or voice_of(word) != heard_voice(agent, caller):
                    continue
                agent.pair_known = True
                if agent.meant_turn == self.turn:  # its call already meant a thing to it
                    break
                senses[MEANT_SENSE] = 1.0
                senses[MEANT_SENSE + 1] = senses[OUTSIDE_SENSES[word[3]]]
                meant = word[3]
                word[5] += 1
                agent.meant_turn, agent.meant_thing = self.turn, word[3]
                agent.meant_close, agent.meant_deed = agent.was_close[word[3]], caller.prior_choice
                agent.word_from = caller.identifier
                agent.meant_liked = self._family(agent, caller) or self._regard_for(agent, caller) > 0
                agent.meant_by_deed = False
                agent.unknown_turn = -1
                break
        if DEEDS_SIZE > 0 and caller is not None and caller.call >= FIRST_CALL:  # a deed-word it holds, heard: the deed meant
            for word in agent.deeds:
                if voice_of(word) != heard_voice(agent, caller) or not self.says(caller, word[0], word[1:3]):
                    continue
                senses[MEANT_DEED_SENSE + word[3]] = 1.0
                word[5] += 1
                if agent.meant_turn != self.turn:  # no word for a thing heard in it
                    agent.meant_thing, agent.meant_close = -1, 0.0
                agent.meant_turn, agent.meant_deed, agent.meant_by_deed = self.turn, word[3], True
                agent.word_from = caller.identifier
                agent.meant_liked = self._family(agent, caller) or self._regard_for(agent, caller) > 0
                agent.unknown_turn = -1
                break
        if CONCEPTS_SIZE > 0 and caller is not None and caller.call >= FIRST_CALL:  # a concept-word it holds, heard (see CONCEPTS_SIZE)
            for word in agent.concepts:
                if voice_of(word) != heard_voice(agent, caller) or not self.says(caller, word[0], word[1:3]):
                    continue
                word[5] += 1
                agent.heard_concepts += 1
                agent.concept_heard_turn = self.turn
                agent.word_from = caller.identifier
                break
        annoyed_by = -1
        if ANNOYANCE > 0 and caller is not None and caller.species == agent.species and caller.call >= FIRST_CALL:  # the same again, from the same one
            if caller.identifier == agent.repeat_from and caller.call == agent.repeat_call and list(caller.sounds) == list(agent.repeat_sounds):
                annoyed_by = caller.identifier
            agent.repeat_from, agent.repeat_call, agent.repeat_sounds = caller.identifier, caller.call, list(caller.sounds)
        agent.meant_for_me = agent.meant_for_other = False
        if NAMES_SIZE > 0 and caller is not None and caller.call >= FIRST_CALL:  # a name heard: its own, or of one it knows by it
            if caller.species == agent.species and self.says(caller, agent.own_call, agent.own_sounds):  # its name is in its own voice
                senses[NAMED_SENSE + 3] = 1.0
                agent.called_me_turn = self.turn
            for name in agent.names:
                if voice_of(name) != heard_voice(agent, caller) or not self.says(caller, name[0], name[1:3]):
                    continue
                senses[NAMED_SENSE] = 1.0
                name[5] += 1
                named = self.find_agent(name[3])
                if name[3] == agent.identifier:
                    senses[NAMED_SENSE + 3] = 1.0
                    agent.called_me_turn = self.turn
                elif named is not None and named.alive:
                    near = self.one_closeness(agent, name[3], sight)
                    senses[NAMED_SENSE + 1] = near
                    senses[NAMED_SENSE + 2] = max(-1.0, min(1.0, self._regard_for(agent, named)))
                    agent.called_turn, agent.called_one, agent.called_close = self.turn, name[3], near
                    agent.word_from = caller.identifier
                break
        if WISH_WORDS > 0 and caller is not None and caller.call >= FIRST_CALL and caller is not agent:  # a wish-word it holds, heard
            key = heard_key(agent, caller, word_key(caller.call, caller.sounds))  # in the caller's voice
            agent.wish_recognised = False
            weight = word_weight(agent, caller)  # its dialect and trust, felt before this word is judged
            held = False
            for wish in range(len(WISHES)):
                if agent.wish_word[wish] != key:
                    continue
                senses[HEARD_WISH_SENSE + wish] = min(1.0, WISH_SENSE * agent.wish_sure[wish] * weight)
                agent.wish_recognised = agent.wish_recognised or wish == caller.intent
                held = True
            if TRUST_WEIGHT > 0 and held and caller.intent >= 0:
                judge_speaker(agent, caller.identifier, agent.wish_recognised)
            if held and PROMISE_TURNS > 0 and caller.promise_wish >= 0 and caller.promise_turn == caller.call_turn:
                agent.heard_promise_from, agent.heard_promise_turn = caller.identifier, caller.promise_turn  # its word, held
            if caller.intent >= 0:  # what it wished, to judge this one's deeds against for a while
                agent.wish_heard_from, agent.wish_heard_turn = caller.identifier, self.turn
                agent.wish_heard_wish, agent.wish_heard_word = caller.intent, key
                agent.wish_heard_group = 2 if caller.species != agent.species else 1 if other_dialect(agent, caller) else 0
        if caller is not None:  # a call with its own name is for it; with a name it has for another, for that one
            agent.meant_for_me = senses[NAMED_SENSE + 3] > 0
            agent.meant_for_other = not agent.meant_for_me and agent.called_turn == self.turn
            # a chatterer's words felt the less (see TUNE_OUT), and one of another dialect or little trusted (see TRUST_WEIGHT)
            heed = min(1.0, attention(caller.chatter) * word_weight(agent, caller))
            senses[MEANT_SENSE] *= heed
            for deed in range(len(ACTIONS)):
                senses[MEANT_DEED_SENSE + deed] *= heed
            senses[NAMED_SENSE] *= heed
            senses[NAMED_SENSE + 3] *= heed
        if ARENA_BLIND > 0 and caller is not None and whim(agent.identifier ^ 0x424C4E44, self.turn) < ARENA_BLIND:
            agent.blinded_turn = self.turn
            for sense in OUTSIDE_SENSES:
                senses[sense] = 0.0
            senses[POINTED_SENSE + 1] = 0.0
            senses[MEANT_SENSE + 1] = 0.0
            senses[NAMED_SENSE + 1] = 0.0
        situation = {"meant": meant, "pointed": pointed, "pointed_from": pointed_from, "attend_to": attend_to, "attend_known": attend_known, "watched": watched_by,"envy": envied, "claim_from": claim_from, "claim": claim, "gift_to": gift_to, "gift": gift, "trade_with": trade_with, "wanted": wanted_good, "offered": offered_good, "teacher_steps": -1 if teacher is None else abs(teacher.x - agent.x) + abs(teacher.y - agent.y),
                     "mate": mate, "nurseries": nurseries, "young_near": young, "young": own_young, "prey": target, "threat": threat,
                     "threats": len(threats), "known_one": int(known_found.get("known_one", -1)), "gazer": gazer_id, "gazer_focus": gazer_focus, "gazed_at": gazed_at, "reflected": reflected, "inner_voice": agent.inner_heard_turn == self.turn, "annoyed_by": annoyed_by, "answers": [agent.heed_answer, -1], "babbled": False, "babble_addressed": False, "heard_from": heard_from, "loudest_from": caller, "loudest_sounds": ([caller.call - FIRST_CALL, *caller.sounds] if caller is not None and caller.call >= FIRST_CALL else None), "quarry": quarry, "shoot_at": shoot_at, "practise_on": practise_on, "hunter": hunter, "suitor": suitor, "suitor_at": suitor and (suitor.x, suitor.y),
                     "grass": grass, "grass_here": grass_here, "carrion": carrion, "kill": kill, "flora": flora, "assailant": assailant, "rivalry": agent.rivalry, "kin": kin,
                     "others": others, "defend_target": defend_target, "for_herd": assailant is None,
                     "herd": herd, "herd_near": herd_near, "herd_middle": herd_middle, "store": store, "fletch_for": fletch_for,
                     "exposure": min(2, discomfort) / 2 * agent.exposure_share(here), "uprootable": uprootable, "timber": timber, "eat_meat": eat_meat, "eat_fruit": eat_fruit, "fire": fire, "gear_pile": gear_pile, "gear_kind": gear_kind, "wagon_near": wagon_near, "stone_pile": stone_pile, "bone_pile": bone_pile, "wood_pile": wood_pile, "dressable": dressable, "tears": tears, "meat_pile": meat_pile, "fruit_pile": fruit_pile,
                     "home_distance": home_distance * agent.exposure_share(here),
                     "alert_to": alert_to, "revisit": agent.food_memory and agent.food_memory[:2],
                     "student": students[0] if students else None, "pupil": pupil, "lesson": lesson, "addressee": addressee, "challenge_to": challenge_to, "retry_to": retry_to, "learn_by": learn_by, "learn_thing": learn_thing, "learn_one": learn_one, "learn_word": (caller.call, list(caller.sounds)) if learn_by is not None else None,
                     "calls": [SILENT, *([ALERT_CALL] if alert_to is not None else []), *range(FIRST_CALL, len(CALLS))]}
        situation["land"], situation["war"], situation["ambition"] = land, war, agent.ambition
        situation["admired"], situation["standout"] = admired, standout
        situation["followed"] = agent.followed
        situation["goal_unease"], situation["goal_relief"] = goal_unease, goal_relief
        situation["word_reward"] = word_reward
        situation["inside"] = (2 if ACTIONS[agent.last_choice] == "rest" else 1) if self._under_cover(agent) else 0
        if situation["exposure"] > 0 and (situation["inside"] or self.sheltered(agent) or self._warmed_by_fire(agent, here)):
            situation["spared"], situation["exposure"] = situation["exposure"], 0.0  # kept from the weather, it feels none, only relief
        return senses, [ACTIONS.index(action) for action in ACTIONS if action in available], situation

    def _wellbeing(self, agent: Bitzkey) -> float:
        """How comfortable an animal feels; appetite sets how much hunger hurts."""
        appetite = 0.5 + agent.feeling("appetite")
        spent = min(1.0, max(0.0, 1 - agent.stamina / FULL_STAMINA))
        tired = FATIGUE_UNEASE * (1.5 - agent.feeling("resilience")) * spent ** 3
        return (-appetite * min(100.0, agent.hunger) / 100
                - (1 - max(0.0, agent.health) / agent.max_health) - tired)

    def _pursue(self, agent: Bitzkey, senses, sight: int, available=frozenset()) -> tuple[float, float]:
        """Its needs, what eases each, what it likes, and its goal: the unease and relief it brings this turn. As the C++
        version's."""
        unease = relief = 0.0
        index = SENSES.index
        now = [senses[index("hunger")], 1.0 - senses[index("stamina")], 1.0 - senses[index("health")],
               senses[index("threat_closeness")], 0.0 if solitary(agent.species) else 1.0 - senses[index("herd_closeness")],
               senses[index("climate_discomfort")]]
        now = [min(1.0, max(0.0, float(need))) for need in now]
        # The companions it cares for in sight, kept among the few it learns of ([id, closeness last turn, relief for each
        # need, liked, spark, faded, last seen x, y, turn]); and the deeds it sees done, each as close as the nearest doing it (see DESIRE).
        seen_deeds = [0.0] * len(ACTIONS)
        for other in self._nearby(agent, sight):
            if (other is agent or not other.alive or other.brain is None
                    or abs(other.x - agent.x) + abs(other.y - agent.y) > sight):
                continue
            if 0 <= other.last_choice < len(ACTIONS):
                seen_deeds[other.last_choice] = max(seen_deeds[other.last_choice], self._closeness(agent, (other.x, other.y), sight))
            if not self._family(agent, other) and self._raw_regard_for(agent, other) < REGARD_STRONG:
                continue
            if any(one[0] == other.identifier for one in agent.relief_ones):
                continue
            if len(agent.relief_ones) < RELIEF_ONES:
                agent.relief_ones.append([other.identifier, -1.0, [0.0] * NEEDS, 0.0, 0.0, 0.0, -1, -1, -1, 0])
                continue
            least = None
            for at, one in enumerate(agent.relief_ones):
                if self.one_closeness(agent, one[0], sight) > 0:
                    continue
                if least is None or sum(abs(r) for r in one[2]) < sum(abs(r) for r in agent.relief_ones[least][2]):
                    least = at
            if least is not None:
                agent.relief_ones[least] = [other.identifier, -1.0, [0.0] * NEEDS, 0.0, 0.0, 0.0, -1, -1, -1, 0]
        agent.relief_ones = [one for one in agent.relief_ones if (found := self.find_agent(one[0])) is not None and found.alive]
        # What eased each need since last turn, beyond its usual drift, after what it came nearer and what it did.
        ones_close = [self.one_closeness(agent, one[0], sight) for one in agent.relief_ones]
        lived = agent.has_needs
        if agent.has_needs and RELIEF_RATE > 0:
            rate = min(1.0, RELIEF_RATE)
            for n in range(NEEDS):
                eased = agent.needs[n] - now[n]
                gain = eased - agent.need_drift[n]
                agent.need_drift[n] += rate * (eased - agent.need_drift[n])
                for thing in range(len(OUTSIDE_SENSES)):
                    if agent.moved[thing] > 0:
                        agent.relief_things[n][thing] += rate * (gain - agent.relief_things[n][thing])
                if 0 <= agent.last_choice < len(ACTIONS):
                    agent.relief_deeds[n][agent.last_choice] += rate * (gain - agent.relief_deeds[n][agent.last_choice])
                for one, close in zip(agent.relief_ones, ones_close):
                    if one[1] >= 0 and close > one[1]:
                        one[2][n] += rate * (gain - one[2][n])
        agent.needs, agent.has_needs = now, True
        # Ingenuity (see OPENS_RATE): what is open to it now; and, from what it did and came nearer last turn, what opened what.
        things = len(OUTSIDE_SENSES)
        open_now = [senses[OUTSIDE_SENSES[thing]] >= CLOSE_SEEN for thing in range(things)] + [action in available for action in ACTIONS]
        if agent.has_open and lived and OPENS_RATE > 0:
            rate = min(1.0, OPENS_RATE)
            causes = [thing for thing in range(things) if agent.moved[thing] > 0]
            if 0 <= agent.last_choice < len(ACTIONS):
                causes.append(things + agent.last_choice)
            for source in causes:
                for link in agent.opens:  # shut before and shut still: it did not open it
                    if link[0] == source and not agent.was_open[link[1]] and not open_now[link[1]]:
                        link[2] += rate * (0.0 - link[2])
                for to in range(len(open_now)):  # shut before, open now: it opened it
                    if to == source or agent.was_open[to] or not open_now[to]:
                        continue
                    found = next((link for link in agent.opens if link[0] == source and link[1] == to), None)
                    if found is not None:
                        found[2] += rate * (1.0 - found[2])
                    elif len(agent.opens) < OPENS_LINKS:
                        agent.opens.append([source, to, rate, False])
                    else:
                        weakest = min(range(len(agent.opens)), key=lambda at: agent.opens[at][2])
                        if agent.opens[weakest][2] < rate:
                            agent.opens[weakest] = [source, to, rate, False]
        agent.was_open = open_now
        agent.has_open = True

        def worth(kind: int, target: int, need: int) -> float:
            if kind == GOAL_FOR_THING:
                return agent.relief_things[need][target]
            if kind == GOAL_FOR_DEED:
                return agent.relief_deeds[need][target]
            return next((one[2][need] for one in agent.relief_ones if one[0] == target), 0.0)

        def spark_of(kind: int, target: int) -> float:
            if kind == GOAL_FOR_THING:
                return agent.spark_things[target]
            if kind == GOAL_FOR_DEED:
                return agent.spark_deeds[target]
            return next((one[4] for one in agent.relief_ones if one[0] == target), next((e[2] for e in agent.enemies if e[0] == target), 0.0))

        # Places (see PLACE_MEMORY): where it stood when each thing was close, where each companion it saw stood; come back
        # to a place and find nothing there, forgotten.
        for thing in range(len(OUTSIDE_SENSES)):
            sensed = senses[OUTSIDE_SENSES[thing]]
            if sensed >= CLOSE_SEEN:
                agent.place_x[thing], agent.place_y[thing], agent.place_turn[thing] = agent.x, agent.y, self.turn
            elif sensed <= 0 and agent.place_turn[thing] >= 0 and abs(agent.place_x[thing] - agent.x) + abs(agent.place_y[thing] - agent.y) <= 1:
                agent.place_turn[thing] = -1
        for one, close in zip(agent.relief_ones, ones_close):
            if close > 0 and (other := self.find_agent(one[0])) is not None:
                one[6], one[7], one[8] = other.x, other.y, self.turn

        def remembered(seen_turn: int) -> float:
            if seen_turn < 0 or REMEMBERED_CUE <= 0 or PLACE_MEMORY <= 0:
                return 0.0
            return min(1.0, max(0.0, REMEMBERED_CUE)) * max(0.0, 1.0 - (self.turn - seen_turn) / PLACE_MEMORY)

        def place_of(kind: int, target: int):
            if kind == GOAL_FOR_THING:
                if agent.place_turn[target] >= 0 and self.turn - agent.place_turn[target] <= PLACE_MEMORY:
                    return agent.place_x[target], agent.place_y[target]
            elif kind == GOAL_FOR_ONE:
                for one in agent.relief_ones:
                    if one[0] == target and one[8] >= 0:
                        return one[6], one[7]
                for enemy in agent.enemies:  # an enemy where last seen (see VENDETTA)
                    if enemy[0] == target and enemy[5] >= 0 and self.turn - enemy[5] <= VENDETTA_MEMORY:
                        return enemy[3], enemy[4]
            return None

        def goal_closeness(kind: int, target: int) -> float:
            agent.goal_remembered = False
            close = (senses[OUTSIDE_SENSES[target]] if kind == GOAL_FOR_THING
                     else self.one_closeness(agent, target, sight) if kind == GOAL_FOR_ONE else -1.0)
            if close == 0.0:
                place = place_of(kind, target)
                if place is not None:
                    close = 0.5 / (1.0 + abs(place[0] - agent.x) + abs(place[1] - agent.y))
                    agent.goal_remembered = True
            return close

        # Desire (see DESIRE): each want's spark, lingering, and woken by a cue; and pleasure faded, returning.
        linger, recover = min(1.0, max(0.0, DESIRE_LINGER)), min(1.0, max(0.0, PLEASURE_RETURN))
        heard = min(1.0, max(0.0, HEARD_CUE))
        curious, social = 0.5 + agent.feeling("curiosity"), 0.5 + agent.feeling("sociability")
        heard_last = agent.meant_turn == self.turn - 1  # its words heard last turn (see hearing, after this)
        heard_thing = agent.meant_thing if heard_last and not agent.meant_by_deed else -1
        heard_deed = agent.meant_deed if heard_last and agent.meant_by_deed else -1
        heard_one = agent.called_one if agent.called_turn == self.turn - 1 else -1

        rise = [0.0] * 5  # its wanting woken the more this turn, by cue (see LIKING)

        def wake(spark: float, fade: float, source_was: int, want: float, cue: float, source: int, trait: float) -> tuple[float, float, int]:
            before = spark
            spark *= linger
            if DESIRE > 0 and want > 0 and cue > 0:
                woken = DESIRE * want * cue * trait * (1.0 - fade)
                if woken > spark:
                    spark, source_was = woken, source
                if woken > before:
                    rise[source] += woken - before
            return spark, fade * (1.0 - recover), source_was

        for thing in range(len(OUTSIDE_SENSES)):
            cue, source = max(0.0, float(senses[OUTSIDE_SENSES[thing]])), CUE_SEEN
            if cue <= 0:
                cue, source = remembered(agent.place_turn[thing]), CUE_REMEMBERED
            if thing == heard_thing and heard > cue:
                cue, source = heard, CUE_HEARD
            agent.spark_things[thing], agent.fade_things[thing], agent.spark_from_things[thing] = wake(
                agent.spark_things[thing], agent.fade_things[thing], agent.spark_from_things[thing], agent.want_things[thing], cue, source, curious)
        for deed in range(len(ACTIONS)):
            cue, source = seen_deeds[deed], CUE_SEEN_DONE
            if deed == heard_deed and heard > cue:
                cue, source = heard, CUE_HEARD
            agent.spark_deeds[deed], agent.fade_deeds[deed], agent.spark_from_deeds[deed] = wake(
                agent.spark_deeds[deed], agent.fade_deeds[deed], agent.spark_from_deeds[deed], agent.want_deeds[deed], cue, source, curious)
        for one, close in zip(agent.relief_ones, ones_close):
            cue, source = (close, CUE_SEEN) if close > 0 else (remembered(one[8]), CUE_REMEMBERED)
            if one[0] == heard_one and heard > cue:
                cue, source = heard, CUE_HEARD
            one[4], one[5], one[9] = wake(one[4], one[5], one[9], one[3], cue, source, social)
        if LIKING > 0:  # anticipation: its wanting woken the more, felt (see LIKING)
            scale = LIKING * agent.value(LIKING_VALUE)
            for cue_kind, risen in enumerate(rise):
                if risen > 0:
                    joy = scale * risen
                    agent.reward += joy
                    agent.liked += joy
                    agent.liked_by_cue[cue_kind] += joy
        # Its enemies (see VENDETTA): seen, the grudge faded, the dead let go, and each sparked by sight, place or name.
        fierce, fading = 0.5 + agent.feeling("aggression"), (1.0 / VENDETTA_MEMORY if VENDETTA_MEMORY > 0 else 1.0)
        kept = []
        for enemy in agent.enemies:
            other = self.find_agent(enemy[0])
            if other is None or not other.alive or enemy[1] < 0.01:
                if not enemy[6] and (other is None or not other.alive):
                    agent.vendettas_ended += 1
                continue
            enemy[1] *= 1.0 - fading
            close = self.one_closeness(agent, enemy[0], sight)
            if close > 0:
                enemy[3], enemy[4], enemy[5] = other.x, other.y, self.turn
            cue = close
            if cue <= 0 and enemy[5] >= 0 and VENDETTA_MEMORY > 0:
                cue = min(1.0, max(0.0, REMEMBERED_CUE)) * max(0.0, 1.0 - (self.turn - enemy[5]) / VENDETTA_MEMORY)
            if enemy[0] == heard_one:
                cue = max(cue, heard)
            enemy[2] *= linger
            if VENDETTA > 0 and cue > 0:
                enemy[2] = max(enemy[2], VENDETTA * enemy[1] * cue * fierce)
            kept.append(enemy)
        agent.enemies = kept

        if agent.goal_kind != NO_GOAL:
            met = gone = False
            close = -1.0
            if agent.goal_kind == GOAL_FOR_THING:
                close = goal_closeness(agent.goal_kind, agent.goal_target)
                met = close >= 0.99
            elif agent.goal_kind == GOAL_FOR_ONE:
                other = self.find_agent(agent.goal_target)
                gone = other is None or not other.alive
                close = 0.0 if gone else goal_closeness(agent.goal_kind, agent.goal_target)
                met = not gone and close >= 0.99
            else:
                met = agent.goal_turn < self.turn and agent.last_choice == agent.goal_target
            # A need's goal is pushed by that need; a desire's pulled by its spark, and not let go for a need met; a project's
            # step by its project, gone with it; an instruction by its urgency (see PROJECT_PULL).
            if agent.goal_project and agent.project_aim < 0:
                gone = True
            pulled = agent.goal_desire or agent.goal_project or agent.goal_instructed
            push = (spark_of(agent.goal_kind, agent.goal_target) if agent.goal_desire
                    else agent.goal_urgency if pulled else now[max(0, agent.goal_need)])
            sated = not pulled and push < GOAL_SATED
            patience = agent.feeling("patience")
            if met:
                joy = 0.0 if agent.goal_project or agent.goal_vendetta else GOAL_JOY * agent.goal_urgency * agent.value(GOAL_VALUE)  # a project's step: only progress brings joy
                if agent.goal_instructed:
                    agent.instructions_taken += 1
                if agent.goal_desire:  # as much as its pleasure in it has not faded, and fading the more (PLEASURE_FADE)
                    fade_rate = min(1.0, max(0.0, PLEASURE_FADE))
                    if agent.goal_kind == GOAL_FOR_THING:
                        joy *= 1.0 - agent.fade_things[agent.goal_target]
                        agent.fade_things[agent.goal_target] += fade_rate * (1.0 - agent.fade_things[agent.goal_target])
                    elif agent.goal_kind == GOAL_FOR_DEED:
                        joy *= 1.0 - agent.fade_deeds[agent.goal_target]
                        agent.fade_deeds[agent.goal_target] += fade_rate * (1.0 - agent.fade_deeds[agent.goal_target])
                    else:
                        for one in agent.relief_ones:
                            if one[0] == agent.goal_target:
                                joy *= 1.0 - one[5]
                                one[5] += fade_rate * (1.0 - one[5])
                                break
                    agent.desires_reached += 1
                    agent.desire_reach_turns += self.turn - agent.goal_turn
                relief += joy
                agent.goals_reached += 1
                agent.goal_reach_turns += self.turn - agent.goal_turn
                agent.goal_kind = NO_GOAL
            elif gone or sated:
                agent.goals_dropped += 1
                agent.goal_kind = NO_GOAL
            elif self.turn - agent.goal_turn > GOAL_PATIENCE * (0.5 + patience):
                relief -= GOAL_GIVE_UP
                agent.goals_abandoned += 1
                agent.goal_kind = NO_GOAL
            else:
                if close >= 0 and agent.goal_close >= 0:
                    relief += GOAL_PROGRESS * ((close > agent.goal_close) - (close < agent.goal_close))
                agent.goal_close = close
                agent.goal_urgency = min(GOAL_URGENCY_MAX, agent.goal_urgency + GOAL_RISE * min(1.0, push))
            if agent.goal_kind == NO_GOAL:
                agent.goal_target = agent.goal_need = -1
                agent.goal_urgency, agent.goal_close = 0.0, -1.0
                agent.goal_desire = False
                agent.goal_remembered = False
                agent.goal_project = agent.goal_instructed = agent.goal_vendetta = False
                agent.instructed_by = -1
        # What it liked (see DESIRE): the good it felt since last turn, beyond its usual, after what it came nearer and did.
        if lived and WANTING_RATE > 0:
            rate = min(1.0, WANTING_RATE)
            good = max(0.0, agent.reward - agent.joy_mark - agent.liked)  # liking kept out (see LIKING); its own joys only, not a goal's, lest the sought be liked for being sought
            gain = good - agent.good_drift
            agent.good_drift += rate * (good - agent.good_drift)
            for thing in range(len(OUTSIDE_SENSES)):
                if agent.moved[thing] > 0:
                    agent.want_things[thing] += rate * (gain - agent.want_things[thing])
            if 0 <= agent.last_choice < len(ACTIONS):
                agent.want_deeds[agent.last_choice] += rate * (gain - agent.want_deeds[agent.last_choice])
            for one, close in zip(agent.relief_ones, ones_close):
                if one[1] >= 0 and close > one[1]:
                    one[3] += rate * (gain - one[3])
        for one, close in zip(agent.relief_ones, ones_close):
            one[1] = close
        # Projects (see PROJECT_PULL): the long aims sampled, now and then, and learnt against the good felt since.
        felt_good = max(0.0, agent.reward - agent.joy_mark) if lived else 0.0
        agent.aim_good += felt_good
        patience_now = agent.feeling("patience")
        mind = (patience_now + agent.feeling("curiosity")) / 2.0
        if PROJECT_EVERY > 0 and (self.turn + agent.identifier) % PROJECT_EVERY == 0:
            here_group = self._hostile_realm(agent)
            measured = [self._aim_measure(agent, aim, agent.x, agent.y, here_group, self._chosen_concept(agent, aim), sight) for aim in range(PROJECT_AIMS)]
            if agent.aim_sampled and PROJECT_RATE > 0:
                rate = min(1.0, PROJECT_RATE)
                good = agent.aim_good / PROJECT_EVERY
                gain = good - agent.aim_good_drift
                agent.aim_good_drift += rate * (good - agent.aim_good_drift)
                for aim in range(PROJECT_AIMS):
                    moved = min(1.0, max(-1.0, (measured[aim] - agent.aim_last[aim]) / AIM_SCALE[aim]))
                    agent.aim_value[aim] += rate * (moved * gain - agent.aim_value[aim])
                    together = moved * gain
                    if together != 0.0:
                        agent.aim_agree[aim] += rate * ((1.0 if together > 0 else -1.0) - agent.aim_agree[aim])
            agent.aim_last = measured
            agent.aim_sampled = True
            agent.aim_good = 0.0
            if agent.project_aim < 0 or agent.project_confided:  # the aim it values most, if enough, its own project
                def sure(aim: int) -> float:  # consistency its way (see PROJECT_CONSISTENCY)
                    return abs(agent.aim_agree[aim]) if agent.aim_value[aim] * agent.aim_agree[aim] > 0 else 0.0
                def score(aim: int) -> float:  # fed, no wish to thin its own (see HOSTILITY_IN_WANT)
                    if aim == GROUP_OWN and agent.aim_value[GROUP_OWN] < 0 and not _wanting(agent):
                        return 0.0
                    return abs(agent.aim_value[aim]) * sure(aim)
                best = 0
                for aim in range(1, PROJECT_AIMS):
                    if score(aim) > score(best):
                        best = aim
                best_worth = abs(agent.aim_value[best])
                group = self._hostile_realm(agent)
                targetable = best not in (GROUP_FOES, GROUP_PEACE) or group >= 0
                if PROJECT_MIN > 0 and targetable and best_worth * (0.5 + mind) >= PROJECT_MIN and sure(best) >= PROJECT_CONSISTENCY:
                    agent.project_aim = best
                    agent.project_dir = 1 if agent.aim_value[best] >= 0 else -1
                    agent.project_turn = agent.project_progress_turn = self.turn
                    agent.project_x, agent.project_y, agent.project_group = agent.x, agent.y, group
                    agent.project_concept = self._chosen_concept(agent, best)
                    agent.project_last = measured[best]
                    agent.project_confided, agent.project_from = False, -1
                    agent.project_deeds = [0.0] * len(ACTIONS)
                    agent.project_things = [0.0] * 21
                    agent.projects_taken += 1
        project_kind, project_target, project_pull = NO_GOAL, -1, 0.0
        if agent.project_aim == GROUP_OWN and agent.project_dir < 0 and not _wanting(agent):  # to thin its own, dropped once fed
            agent.project_aim = -1
        if agent.project_aim >= 0:
            m = self._aim_measure(agent, agent.project_aim, agent.project_x, agent.project_y, agent.project_group, agent.project_concept, sight)
            moved = (m - agent.project_last) * agent.project_dir
            if moved > 1e-9:
                relief += PROJECT_PROGRESS
                agent.project_progress_turn = self.turn
                agent.project_progress_turns += 1
            if lived and RELIEF_RATE > 0:
                rate = min(1.0, RELIEF_RATE)
                gain = min(1.0, max(-1.0, moved / AIM_SCALE[agent.project_aim]))
                if 0 <= agent.last_choice < len(ACTIONS):
                    agent.project_deeds[agent.last_choice] += rate * (gain - agent.project_deeds[agent.last_choice])
                for thing in range(21):
                    if agent.moved[thing] > 0:
                        agent.project_things[thing] += rate * (gain - agent.project_things[thing])
            agent.project_last = m
            if self.turn - agent.project_progress_turn > PROJECT_PATIENCE * (0.5 + patience_now):
                if not agent.project_confided:
                    agent.projects_given_up += 1
                agent.project_aim = -1
        if agent.project_aim >= 0:  # the step it would take: to its site first, else what it learnt moves its aim most
            dx, dy = agent.project_x - agent.x, agent.project_y - agent.y
            if AIM_TARGET[agent.project_aim] == TARGET_SITE and abs(dx) + abs(dy) > PROJECT_REACH:
                project_kind = GOAL_FOR_DEED
                project_target = ACTIONS.index(("go_east" if dx > 0 else "go_west") if abs(dx) >= abs(dy) else ("go_south" if dy > 0 else "go_north"))
            else:
                best = GOAL_MIN_RELIEF
                for deed in range(len(ACTIONS)):
                    value = agent.project_deeds[deed]
                    if value >= best and not (project_kind != NO_GOAL and value == best):
                        best, project_kind, project_target = value, GOAL_FOR_DEED, deed
                for thing in range(21):
                    if agent.project_things[thing] > best:
                        best, project_kind, project_target = agent.project_things[thing], GOAL_FOR_THING, thing
            if project_kind != NO_GOAL:
                project_pull = PROJECT_PULL * (0.5 + patience_now) * (CONFIDE_SHARE if agent.project_confided else 1.0)
        # Its leader's instruction (see INSTRUCTED_PULL), shown in its sight last turn or said to it.
        instructed_deed, instructor, instructed_pull, instructed_word = -1, -1, 0.0, False
        if INSTRUCTED_PULL > 0 and agent.follows >= 0:
            for other in self._nearby(agent, sight):
                if abs(other.x - agent.x) + abs(other.y - agent.y) > sight:
                    continue
                if other.identifier != agent.follows and other.project_from != agent.follows:
                    continue
                deed, word = -1, False
                if other.shown_turn == self.turn - 1 and other.shown_step >= 0:
                    deed = other.shown_step
                if (other.plan_open and agent.meant_turn == self.turn - 1 and agent.meant_by_deed and agent.word_from == other.identifier
                        and agent.meant_deed >= 0):
                    deed, word = agent.meant_deed, True
                if deed < 0:
                    continue
                pull_of = INSTRUCTED_PULL * min(1.0, max(0.0, self._regard_for(agent, other)))
                if pull_of > instructed_pull:
                    instructed_pull, instructed_deed, instructor, instructed_word = pull_of, deed, other.identifier, word
        # Its worst need and what eases it most; and its strongest desire. The greater pull is a goal, or a better one.
        worst = -1
        for n in range(NEEDS):
            if now[n] >= GOAL_SATED and (worst < 0 or now[n] > now[worst]):
                worst = n
        kind, target = NO_GOAL, -1
        if worst >= 0:
            best = GOAL_MIN_RELIEF
            candidates = ([(GOAL_FOR_THING, thing) for thing in range(len(OUTSIDE_SENSES))]
                          + [(GOAL_FOR_ONE, one[0]) for one in agent.relief_ones]
                          + [(GOAL_FOR_DEED, deed) for deed in range(len(ACTIONS))])
            for k, t in candidates:
                value = worth(k, t, worst)
                if value >= best and not (kind != NO_GOAL and value == best):
                    kind, target, best = k, t, value
        wish_kind, wish_target = NO_GOAL, -1
        wish_enemy = False
        wish = DESIRE_MIN if DESIRE > 0 else 0.0
        if DESIRE > 0:
            wishes = ([(GOAL_FOR_THING, thing, agent.spark_things[thing]) for thing in range(len(OUTSIDE_SENSES))]
                      + [(GOAL_FOR_ONE, one[0], one[4]) for one in agent.relief_ones]
                      + [(GOAL_FOR_DEED, deed, agent.spark_deeds[deed]) for deed in range(len(ACTIONS))])
            for k, t, spark in wishes:
                if spark >= wish and not (wish_kind != NO_GOAL and spark == wish):
                    wish_kind, wish_target, wish = k, t, spark
            for enemy in agent.enemies:  # a vendetta (see VENDETTA)
                if enemy[2] >= wish and not (wish_kind != NO_GOAL and enemy[2] == wish):
                    wish_kind, wish_target, wish, wish_enemy = GOAL_FOR_ONE, enemy[0], enemy[2], True
        need_pull = now[worst] if kind != NO_GOAL else 0.0
        desired = wish_kind != NO_GOAL and wish > need_pull
        if desired:
            kind, target = wish_kind, wish_target
        pull = wish if desired else need_pull
        held_up = project_pull * (1.0 + PROJECT_RESOLVE * patience_now) / (1.0 + GOAL_RISE * agent.project_waited)
        projected = instructed = False
        if project_kind != NO_GOAL and held_up > pull:
            projected, desired = True, False
            kind, target, pull = project_kind, project_target, held_up
        if instructed_deed >= 0 and instructed_pull > pull:
            instructed, projected, desired = True, False, False
            kind, target, pull = GOAL_FOR_DEED, instructed_deed, instructed_pull
        if projected and worst >= 0:
            agent.project_waited += 1
        elif not projected:
            agent.project_waited = 0
        if kind != NO_GOAL:
            same = (kind == agent.goal_kind and target == agent.goal_target and desired == agent.goal_desire and projected == agent.goal_project
                    and instructed == agent.goal_instructed and (desired or projected or instructed or worst == agent.goal_need))
            adopt = agent.goal_kind == NO_GOAL
            if agent.goal_kind != NO_GOAL and not same:
                margin = 1.0 + GOAL_STUBBORNNESS * 2.0 * agent.feeling("patience")
                held_pulled = agent.goal_desire or agent.goal_project or agent.goal_instructed
                if not desired and not projected and not instructed and not held_pulled:  # need against need: each by how much it eases its need
                    held = now[agent.goal_need] * worth(agent.goal_kind, agent.goal_target, agent.goal_need)
                    offered = need_pull * worth(kind, target, worst)
                else:  # a desire in it: pull against pull
                    held = (spark_of(agent.goal_kind, agent.goal_target) if agent.goal_desire
                            else agent.goal_urgency if held_pulled else now[max(0, agent.goal_need)])
                    offered = pull
                if offered > max(0.0, held) * margin:
                    adopt = True
                    agent.goals_switched += 1
            if adopt:
                agent.goal_kind, agent.goal_target, agent.goal_turn = kind, target, self.turn
                agent.goal_need, agent.goal_desire = (-1 if desired or projected or instructed else worst), desired
                agent.goal_project, agent.goal_instructed = projected, instructed
                agent.goal_vendetta = desired and wish_enemy and kind == GOAL_FOR_ONE and target == wish_target
                if agent.goal_vendetta:
                    agent.vendettas_formed += 1
                agent.instructed_by = instructor if instructed else -1
                if instructed:
                    if instructed_word:
                        agent.instructed_by_word += 1
                    else:
                        agent.instructed_by_sign += 1
                agent.goal_urgency = min(GOAL_URGENCY_MAX, pull)
                agent.goal_close = goal_closeness(kind, target)
                agent.goals_formed += 1
                if desired:
                    agent.desires_formed += 1
                    source = (agent.spark_from_things[target] if kind == GOAL_FOR_THING else agent.spark_from_deeds[target]
                              if kind == GOAL_FOR_DEED else next((one[9] for one in agent.relief_ones if one[0] == target), CUE_NONE))
                    agent.desires_by_cue[min(4, max(0, source))] += 1
        # Ingenuity (see OPENS_RATE): its goal shut to it, the steps it seeks toward it, each what it learnt opens the one above.
        def shut(node: int) -> bool:
            if node < things:
                return senses[OUTSIDE_SENSES[node]] <= 0 and place_of(GOAL_FOR_THING, node) is None
            return not open_now[node]

        root = (agent.goal_target if agent.goal_kind == GOAL_FOR_THING else things + agent.goal_target
                if agent.goal_kind == GOAL_FOR_DEED else -1)
        if root < 0 or agent.goal_turn != agent.chain_goal_turn:  # a new goal, or none, or a companion: no steps of old
            if agent.goal_steps:
                agent.chains_unfinished += 1
            agent.goal_steps = []
            agent.failed_links = []
            agent.chain_goal_turn = -1 if root < 0 else agent.goal_turn
        if root >= 0:
            def above(at: int) -> int:
                return root if at == 0 else agent.goal_steps[at - 1]

            while agent.goal_steps:  # a step reached, done or close, hands back to the one above
                step = agent.goal_steps[-1]
                reached = open_now[step] if step < things else agent.step_turn < self.turn and agent.last_choice == step - things
                if not reached:
                    break
                up = above(len(agent.goal_steps) - 1)
                for link in agent.opens:
                    if link[0] == step and link[1] == up:
                        if not link[3]:
                            agent.links_first_followed += 1
                        link[3] = True
                agent.steps_reached += 1
                agent.goal_steps.pop()
                agent.step_turn = self.turn
            for at in range(len(agent.goal_steps)):  # what it sought a step for, open now: no need of the rest
                if not shut(above(at)):
                    del agent.goal_steps[at:]
                    break
            patience = agent.feeling("patience")
            if agent.goal_steps and self.turn - agent.step_turn > GOAL_PATIENCE * (0.5 + patience) / 2.0:
                # held too long: that step given up, its link weakened and not tried again for this goal
                step, up = agent.goal_steps[-1], above(len(agent.goal_steps) - 1)
                for link in agent.opens:
                    if link[0] == step and link[1] == up:
                        link[2] += min(1.0, max(0.0, OPENS_RATE)) * (0.0 - link[2])
                agent.failed_links.append([step, up])
                agent.goal_steps.pop()
                agent.step_turn = self.turn
                agent.steps_given_up += 1
            mind = (patience + agent.feeling("curiosity")) / 2.0
            depth = 1 + int(math.floor(max(0.0, PLAN_DEPTH) * mind + 0.5))
            while len(agent.goal_steps) < depth:
                current = agent.goal_steps[-1] if agent.goal_steps else root
                if not shut(current):
                    break
                best = None
                for link in agent.opens:
                    if link[1] != current or link[0] == root or link[0] in agent.goal_steps:
                        continue
                    if [link[0], link[1]] in agent.failed_links:
                        continue
                    if link[2] * (0.5 + mind) < OPENS_MIN:
                        continue
                    if best is None or link[2] > best[2]:
                        best = link
                if best is None:
                    break
                if not agent.goal_steps:
                    agent.chains_begun += 1
                agent.goal_steps.append(best[0])
                agent.step_turn = self.turn
        # Asking (see HELPED_JOY): its goal stuck, or come free soon after it called while stuck, one of its kind beside it.
        stuck = root >= 0 and shut(root)
        if agent.goal_kind != NO_GOAL:
            if stuck:
                agent.stuck_turns += 1
            else:
                agent.free_turns += 1
        if stuck and agent.goal_project:
            agent.project_stuck_turns += 1
        if agent.stuck and not stuck and agent.goal_kind != NO_GOAL and agent.goal_turn == agent.stuck_goal_turn:
            called = agent.help_call_turn >= 0 and self.turn - agent.help_call_turn <= HELP_WINDOW
            if agent.goal_project:
                if called:
                    agent.project_unstuck_after_call += 1
                else:
                    agent.project_unstuck_silent += 1
            if called:
                agent.unstuck_after_call += 1
            else:
                agent.unstuck_silent += 1
        agent.stuck = stuck
        if stuck:
            agent.stuck_goal_turn = agent.goal_turn
        if agent.project_aim >= 0:  # its project, sensed (see PROJECT_PULL)
            plan = SENSES.index("plan")
            senses[plan] = 0.5 if agent.project_confided else 1.0
            senses[plan + 1] = 1.0 if self.turn - agent.project_progress_turn <= DAY_LENGTH else 0.0
            target_kind = AIM_TARGET[agent.project_aim]
            if target_kind == TARGET_SITE:
                steps = max(1, abs(agent.project_x - agent.x) + abs(agent.project_y - agent.y))
                senses[plan + 2] = (agent.project_x - agent.x) / steps
                senses[plan + 3] = (agent.project_y - agent.y) / steps
            senses[plan + 4 + target_kind] = 1.0
            senses[plan + 9] = float(agent.project_dir)
        # Felt, and sensed: the goal's urgency and need, but what it seeks now, its step if it has one.
        if agent.goal_kind != NO_GOAL:
            unease = GOAL_UNEASE * agent.goal_urgency
            senses[GOAL_SENSE] = 1.0
            senses[GOAL_SENSE + 1] = agent.goal_urgency / GOAL_URGENCY_MAX
            seek_kind, seek, seek_close = agent.goal_kind, agent.goal_target, agent.goal_close
            if agent.goal_steps:
                step = agent.goal_steps[-1]
                seek_kind, seek = (GOAL_FOR_THING, step) if step < things else (GOAL_FOR_DEED, step - things)
                remembered_goal = agent.goal_remembered
                seek_close = goal_closeness(seek_kind, seek) if seek_kind == GOAL_FOR_THING else -1.0
                agent.goal_remembered = remembered_goal
                deep = float(len(agent.goal_steps))
                senses[GOAL_DESIRE_SENSE + 3] = deep / (deep + 1.0)
            if agent.stuck:  # shut to it (see HELPED_JOY)
                senses[GOAL_DESIRE_SENSE + 4] = 1.0
            if agent.goal_project:
                senses[GOAL_DESIRE_SENSE + 5] = 1.0
            if agent.goal_instructed:
                senses[GOAL_DESIRE_SENSE + 6] = 1.0
            if agent.goal_vendetta:
                senses[GOAL_DESIRE_SENSE + 7] = 1.0
            senses[GOAL_SENSE + 2] = max(0.0, seek_close)
            place = place_of(seek_kind, seek)
            if place is not None:  # its way there
                steps = max(1, abs(place[0] - agent.x) + abs(place[1] - agent.y))
                senses[GOAL_DESIRE_SENSE + 1] = (place[0] - agent.x) / steps
                senses[GOAL_DESIRE_SENSE + 2] = (place[1] - agent.y) / steps
            if agent.goal_desire:
                senses[GOAL_DESIRE_SENSE] = 1.0
            else:
                if agent.goal_need >= 0:
                    senses[GOAL_NEED_SENSE + agent.goal_need] = 1.0
            if seek_kind == GOAL_FOR_THING:
                senses[GOAL_THING_SENSE + seek] = 1.0
            elif seek_kind == GOAL_FOR_ONE:
                senses[GOAL_ONE_SENSE] = 1.0
                other = self.find_agent(agent.goal_target)
                if other is not None:
                    senses[GOAL_SENSE + 3] = max(-1.0, min(1.0, self._regard_for(agent, other)))
                    senses[GOAL_SENSE + 4] = 1.0 if self._family(agent, other) else 0.0
            else:
                senses[GOAL_DEED_SENSE + seek] = 1.0
        return unease, relief

    def inherit_relief(self, child: Bitzkey, mother: Bitzkey, father: Bitzkey | None) -> None:
        """A share of what eased its parents' needs, as if it had learnt it (see RELIEF_INHERIT), and of what they liked
        (see WANTING_INHERIT). As the C++ version's."""
        share, liked = min(1.0, max(0.0, RELIEF_INHERIT)), min(1.0, max(0.0, WANTING_INHERIT))
        if share > 0:
            for n in range(NEEDS):
                for thing in range(len(OUTSIDE_SENSES)):
                    parents = (mother.relief_things[n][thing] + father.relief_things[n][thing]) / 2 if father is not None else mother.relief_things[n][thing]
                    child.relief_things[n][thing] = share * parents
                for deed in range(len(ACTIONS)):
                    parents = (mother.relief_deeds[n][deed] + father.relief_deeds[n][deed]) / 2 if father is not None else mother.relief_deeds[n][deed]
                    child.relief_deeds[n][deed] = share * parents
        if liked > 0:
            for thing in range(len(OUTSIDE_SENSES)):
                parents = (mother.want_things[thing] + father.want_things[thing]) / 2 if father is not None else mother.want_things[thing]
                child.want_things[thing] = liked * parents
            for deed in range(len(ACTIONS)):
                parents = (mother.want_deeds[deed] + father.want_deeds[deed]) / 2 if father is not None else mother.want_deeds[deed]
                child.want_deeds[deed] = liked * parents
        # And what they learnt opens what (see OPENS_INHERIT): a share of each link, the parents' averaged, the strongest kept.
        opened = min(1.0, max(0.0, OPENS_INHERIT))
        child.opens = []
        if opened > 0:
            links = []
            each = 0.5 if father is not None else 1.0
            for parent in (mother, father):
                if parent is None:
                    continue
                for link in parent.opens:
                    found = next((l for l in links if l[0] == link[0] and l[1] == link[1]), None)
                    if found is not None:
                        found[2] += each * link[2]
                    else:
                        links.append([link[0], link[1], each * link[2], False])
            for link in links:
                link[2] *= opened
            links.sort(key=lambda l: -l[2])
            child.opens = links[:OPENS_LINKS]
        aims = min(1.0, max(0.0, PROJECT_INHERIT))  # and what the long aims were worth to them (see PROJECT_INHERIT)
        child.aim_value = [aims * ((mother.aim_value[aim] + father.aim_value[aim]) / 2 if father is not None else mother.aim_value[aim])
                           for aim in range(PROJECT_AIMS)]

    @staticmethod
    def _comfort(agent: Bitzkey, situation: dict) -> float:
        """Company pleases the sociable, and the tolerant count other species as company.
        Hunters close by frighten the fearful, less so the tolerant and those among their herd; the
        intolerant are uneasy around anything unlike them. Herd animals enjoy their herd's company
        and are uneasy with none of it in range, the more so the more fearful they are. Out of its
        home temperature, an animal is uneasy, the more so the further, and less if hardy to it."""
        tolerance = agent.feeling("tolerance")
        instinct = agent.herd_instinct
        herd_near = min(3, situation.get("herd_near", 0)) / 3
        company_around = min(3.0, situation["kin"] + tolerance * situation["others"])
        company = COMPANY_JOY * agent.feeling("sociability") * company_around / 3
        dread = Simulation._dread(agent, situation)
        unease = UNEASE * (1 - tolerance) * min(3, situation["others"]) / 3
        crowded = (RIVAL_UNEASE * (1 - 0.5 * tolerance) * situation.get("rivalry", 0.0)
                   * (1 + DOMINANCE_EASE * (1 - 2 * agent.feeling("dominance"))))  # the submissive feel it most
        herding = HERD_JOY * instinct * herd_near
        if not situation.get("herd", True) and not solitary(agent.species):  # a loner misses no herd
            herding -= HERD_LONELINESS * instinct
        herding *= 0.5 + agent.fearfulness  # the fearful feel their herd, and its absence, most
        # and more the further home lies, so every step toward it is felt, not only the last.
        exposed = CLIMATE_UNEASE * situation.get("exposure", 0.0) + HOMEWARD_UNEASE * situation.get("home_distance", 0.0)
        # A parent is glad of its own young close by, the more so the more empathetic.
        parental = PARENT_JOY * (0.5 + agent.feeling("empathy")) * min(3, situation.get("young_near", 0)) / 3
        # At ease in its own land and uneasy away from it; glad of a war clearly being won, and troubled by one being lost.
        belonging = (LAND_COMFORT * situation.get("land", 0.0) + WAR_MORALE * situation.get("war", 0.0)
                     + LAND_AMBITION * situation.get("ambition", 0.0)  # drawn to a disliked group's land
                     # glad to be held a friend by those about it, and at ease near the one it esteems most
                     + STANDING_JOY * (0.5 + agent.feeling("dominance")) * situation.get("admired", 0.0)
                     + FOLLOW_COMFORT * (0.5 + 0.5 * (agent.feeling("trust") + agent.feeling("sociability"))) * situation.get("standout", 0.0)
                     + LEADER_JOY * agent.rank_factor * situation.get("followed", 0.0))  # a leader glad of its followers about it, the more the higher its rank
        return company - dread - unease - crowded + herding - exposed + parental + belonging

    @staticmethod
    def _dread(agent: Bitzkey, situation: dict) -> float:
        """Hunters close by frighten the fearful, less so the tolerant and those among their herd."""
        tolerance = agent.feeling("tolerance")
        herd_near = min(3, situation.get("herd_near", 0)) / 3
        return (FEAR_DREAD * agent.fearfulness * (1 - 0.5 * tolerance) * min(2, situation["threats"]) / 2
                * max(0.0, 1 - HERD_SAFETY * agent.herd_instinct * herd_near * (1 + LAND_HERD if situation.get("land", 0.0) > 0 else 1.0)))

    def _hearth(self, agent: Bitzkey, situation: dict) -> float:
        """A fire of its own or its herd's is a comfort to see; one it doesn't know frightens it (see FIRE_PANIC).
        Kept from the weather, it is glad of what keeps it; and a shelter is a comfort to rest in, whatever the weather."""
        fire = situation.get("fire")
        hearth = FIRE_COMFORT if fire and self._fire_friendly(agent, fire) else 0.0
        hearth += PROTECTION_JOY * situation.get("spared", 0.0) + SHELTER_COMFORT * situation.get("inside", 0) / 2
        known = self._known_senses(agent, None, agent.sight)
        regard, skill, steps = known.get("known_regard", 0.0), known.get("known_skill", 0.0), known.get("known_steps", -1)
        # Leadership: one it holds skilled close by, the elder who taught it, and, with danger in sight, one to follow,
        # whose sparing of its dread is felt as relief.
        if skill >= SKILL_HELD:
            hearth += SKILL_COMFORT * skill * (0.5 + agent.feeling("curiosity"))
        if 0 <= situation.get("teacher_steps", -1) <= ELDER_REACH:
            hearth += ELDER_COMFORT * (0.5 + agent.feeling("trust"))
        if 0 <= steps <= FOLLOW_REACH and (regard >= REGARD_STRONG or skill >= SKILL_HELD):
            hearth += (1 + PROTECTION_JOY) * FOLLOW_SAFETY * self._dread(agent, situation)
        hearth -= ENVY_UNEASE * self._envy_of(agent) * situation.get("envy", 0.0)
        hearth += GEAR_EASE * agent.gear_held  # at ease with a weapon in hand and armour on, while it keeps them
        hearth += situation.get("goal_relief", 0.0) - situation.get("goal_unease", 0.0)  # its goal (see GOAL_JOY)
        hearth += situation.get("word_reward", 0.0)  # a word heard, heeded (see LEXICON_HEED)
        if regard >= REGARD_STRONG:
            return hearth + REGARD_COMFORT * regard * (0.5 + agent.feeling("trust"))
        if regard <= -REGARD_STRONG:
            return hearth + REGARD_COMFORT * regard * (0.5 + agent.fearfulness)
        return hearth

    @staticmethod
    def _discount(agent: Bitzkey) -> float:
        """How much the future counts against the present, a turn: more for the patient. The discounts and trace
        decays are set for a turn of a FORESIGHT_DAY-turn day, and kept to the same span of days whatever the day's
        length."""
        return per_turn(IMPATIENT_DISCOUNT + (PATIENT_DISCOUNT - IMPATIENT_DISCOUNT) * agent.feeling("patience"))

    @staticmethod
    def _trace_decay(agent: Bitzkey) -> float:
        """How much of a choice's credit carries on to the next, a turn, beside the discount: more for the clever."""
        return per_turn(brain_rules.TRACE_DECAY + (brain_rules.SMART_TRACE_DECAY - brain_rules.TRACE_DECAY) * agent.intelligence)

    @staticmethod
    def _learning_rate(agent: Bitzkey) -> float:
        """How fast its brain learns: LEARNING_FLOOR at the least, and more with its intellect, boosted further the
        cleverer it is; a predator's PREDATOR_LEARNING times as fast, an omnivore's with half that bonus."""
        sharpness = agent.intelligence
        hunter = {"predator": PREDATOR_LEARNING, "omnivore": 1 + (PREDATOR_LEARNING - 1) / 2}.get(agent.species, 1.0)
        # An infant learns faster still, CHILD_PLASTICITY more again at the highest inborn intellect, in proportion below.
        plastic = 1 + CHILD_PLASTICITY * agent.inborn["intellect"] / TRAIT_MAX if agent.infant else 1.0
        surging = 1 + max(0.0, SURGE_LEARN) * agent.surge  # a surge quickens it (see SURGE_LEARN)
        return LEARNING_RATE * (LEARNING_FLOOR + sharpness * (1 + LEARNING_BOOST * sharpness)) * hunter * plastic * surging

    def _learn(self, agent: Bitzkey, target: float, outcome: float, replay: bool = False) -> None:
        """Learn from its own last choice, by TD(lambda), so the choices before it share in what came of it; its
        `outcome` (what came of it, before the future's worth) sets how much it counts. With `replay`, it then
        re-learns from its most recent experiences, as many as its intellect allows, and remembers this one."""
        rate = self._learning_rate(agent)
        weight = lesson_weight(agent.last_choice, outcome)
        agent.brain.learn_traced(agent.last_senses, agent.last_choice, target, rate * weight,
                                 self._discount(agent), decay=self._discount(agent) * self._trace_decay(agent))
        if not replay:
            return
        if DIARY_ENTRIES > 0 and agent.diary and rate > 0:
            senses, choice, remembered, counted = agent.diary[self.turn % len(agent.diary)][0]
            agent.brain.learn(senses, choice, remembered, rate * counted)
        self._note_entry(agent, (agent.last_senses, agent.last_choice, target, weight), abs(outcome))
        count = REPLAY_PER_INTELLECT * thinking_intellect(agent.inborn["intellect"], agent.species)
        for senses, choice, remembered, counted in agent.memories[-count:] if count else ():  # the latest, up to count
            agent.brain.learn(senses, choice, remembered, rate * counted)
        if count:
            agent.memories.append((agent.last_senses, agent.last_choice, target, weight))
            del agent.memories[:-count]

    @staticmethod
    def recognises(one: Bitzkey, other: Bitzkey) -> bool:
        """Whether one knows another: an acquaintance, either parent, or its young. As the C++ version's."""
        if other.identifier in (one.mother, one.father) or one.identifier in (other.mother, other.father):
            return True
        return any(known.identifier == other.identifier for known in one.known)

    @staticmethod
    def willing_to_learn(agent: Bitzkey) -> float:
        """How willing it is to learn from another, by its sociability and intellect: 1 for the middling (see
        SHOWN_LEARNING). As the C++ version's."""
        return (0.5 + agent.feeling("sociability")) * (0.5 + agent.intelligence)

    def _foresee(self, agent: Bitzkey, change: Sequence[float], now: Sequence[float]) -> None:
        """One thing it foresaw, taught what came: one lesson a turn, whichever thing's turn it is, as the C++ version's;
        and of the outside, one thing in turn: how near it senses it now, from what it sensed (OUTSIDE_FORESIGHT)."""
        thing = self.turn % len(FORESEEN)
        rate = self._learning_rate(agent) * FORESIGHT_LEARNING
        if rate > 0 and OUTSIDE_FORESIGHT > 0:  # and the thing that came or went the most
            seen = self.turn % len(OUTSIDE_FORESEEN)
            most, moved = -1, 0.0
            for other, sense in enumerate(OUTSIDE_SENSES):
                by = abs(now[sense] - agent.last_senses[sense])
                if other != seen and by > moved:
                    most, moved = other, by
            for thing_seen in (seen, most):
                if thing_seen >= 0:
                    agent.brain.learn(agent.last_senses, OUTSIDE + thing_seen, now[OUTSIDE_SENSES[thing_seen]], rate * OUTSIDE_FORESIGHT)
            # Shown: attending, it read a finger last turn; what it was shown is learnt the more the more sociable and clever.
            if SHOWN_LEARNING > 0 and agent.pointed_turn == self.turn - 1 and agent.pointed_thing >= 0:
                shown = agent.pointed_thing
                agent.brain.learn(agent.last_senses, OUTSIDE + shown, now[OUTSIDE_SENSES[shown]],
                                  rate * OUTSIDE_FORESIGHT * SHOWN_LEARNING * self.willing_to_learn(agent))
        if rate > 0:
            agent.brain.learn(imagining(agent.last_senses, agent.last_choice), FORESIGHT + thing, change[thing], rate)
            if agent.last_call >= 0:  # and what it called, or its silence, as if it had pictured that: what follows a call
                agent.brain.learn(imagining(agent.last_senses, imagined_call(agent.last_call)), FORESIGHT + thing, change[thing], rate)

    def _know_itself(self, agent: Bitzkey, target: float, change: Sequence[float]) -> None:
        """The self-model's lessons (see SELF_FORESIGHT), each taught by what then came, one of each kind a turn, by turns
        as foresight's: what the world does anyway (AGENCY); the choice it in the end made, and how surprised it was; the
        choice of the one it knows nearest (OTHER_FORESIGHT); its focus, by how its turn went, and its schema of that focus
        (FOCUS_DIM). As the C++ version's know_itself."""
        base = self._learning_rate(agent)
        rate = base * FORESIGHT_LEARNING

        def lesson(output: int, aim: float, at: float) -> None:
            if at > 0:
                agent.brain.learn(agent.last_senses, output, aim, at)

        bit = self.turn % IMAGINED_BITS
        thing = self.turn % len(FORESEEN)
        lesson(FORESIGHT + thing, change[thing], rate * AGENCY)
        if 0 <= agent.last_choice < len(ACTIONS):
            lesson(OWN_CHOICE + bit, 1.0 if agent.last_choice >> bit & 1 else -1.0, rate * SELF_FORESIGHT)
        if agent.surprised_turn == self.turn:
            lesson(UNSURE_OUTPUT, agent.surprised_u, rate * SELF_FORESIGHT)
        if agent.other_target >= 0:
            other = self.find_agent(agent.other_target)
            if other is not None and other.alive and other.chosen_turn == self.turn - 1 and 0 <= other.last_choice < len(ACTIONS):
                lesson(OTHER_CHOICE + bit, 1.0 if other.last_choice >> bit & 1 else -1.0, rate * OTHER_FORESIGHT)
        if FOCUS_DIM > 0 and agent.focus_turn == self.turn - 1 and agent.focus >= 0:
            lesson(FOCUS + agent.focus, target, base)
            if agent.hold_turn == self.turn - 1 and agent.hold_choice >= 0:  # see CAPTURE_RATE
                lesson(HOLD + agent.hold_choice, target, base)
            kind = self.turn % FOCUS_KINDS
            if SCHEMA_FORECAST <= 0:
                lesson(SCHEMA + kind, 1.0 if kind == agent.focus else 0.0, rate * SELF_FORESIGHT)
            elif agent.forecast_senses_turn == self.turn - 2 and agent.forecast_senses is not None and rate * SELF_FORESIGHT > 0:
                agent.brain.learn(agent.forecast_senses, SCHEMA + kind, 1.0 if kind == agent.focus else 0.0, rate * SELF_FORESIGHT)
        if OTHER_FOCUS_FORESIGHT > 0 and agent.other_focus_turn == self.turn - 1 and agent.gazer >= 0:  # see OTHER_FOCUS_FORESIGHT
            other = self.find_agent(agent.gazer)
            if other is not None and other.alive:
                focus = self._focus_last_turn(other)
                if focus >= 0:
                    for kind in range(FOCUS_KINDS):  # every kind each turn, so it learns in time
                        lesson(OTHER_FOCUS + kind, 1.0 if kind == focus else 0.0, rate * OTHER_FOCUS_FORESIGHT)

    def _focus_last_turn(self, other: Bitzkey) -> int:
        """The focus it had last turn, -1 none (see GAZE_SENSE). As the C++ version's."""
        if other.focus_turn == self.turn - 1:
            return other.focus
        if other.focus_turn == self.turn:
            return other.prior_focus
        return -1

    def _kind_to(self, watcher: Bitzkey, seen: Bitzkey) -> int:
        """The kind of thing `seen` is to `watcher`, -1 none (see GAZE_SENSE). As the C++ version's."""
        if seen.species == "plant":
            return -1
        if self._preys_on(watcher, seen):
            return FOCUS_FOOD
        if self._preys_on(seen, watcher) or self._is_foe(watcher, seen):
            return FOCUS_DANGER
        if seen.species == watcher.species:
            return FOCUS_COMPANY
        return -1

    def _looks_at(self, watcher: Bitzkey, seen: Bitzkey) -> bool:
        """Whether its focus last turn was on `seen`: the kind `seen` is to it, and the nearest of that kind. As the C++ version's."""
        focus = self._focus_last_turn(watcher)
        if focus < 0 or self._kind_to(watcher, seen) != focus:
            return False
        steps = abs(seen.x - watcher.x) + abs(seen.y - watcher.y)
        for other in self._nearby(watcher, min(steps, watcher.sight)):
            if other is seen:
                continue
            if abs(other.x - watcher.x) + abs(other.y - watcher.y) < steps and self._kind_to(watcher, other) == focus:
                return False
        return True

    def _imagine(self, agent: Bitzkey, senses: Sequence[float], options: Sequence[int], valued: Sequence[float], situation: dict) -> dict[int, list[float]]:
        """What it foresees would come of each of its best-valued options, if it is free to think."""
        if (IMAGINATION <= 0 or FORESIGHT_LEARNING <= 0 or len(options) < 2 or agent.exhausted or (SLEEP and self.resting_time(agent))
                or situation["hunter"] or situation["threats"] or situation["assailant"] or agent.hunger >= 100):
            return {}
        best = sorted(options, key=lambda option: -valued[option])[:IMAGINED_OPTIONS]
        return {option: list(agent.brain.values(imagining(senses, option))[FORESIGHT:FORESIGHT + len(FORESEEN)]) for option in best}

    def _rein_in(self, agent: Bitzkey, senses: Sequence[float], valued: Sequence[float]) -> None:
        """Any choice or call its brain now values beyond the Value limit, taught back to the limit: the lessons it learns
        toward are held within it, but what they teach one output spreads to the rest through the neurons they share. As
        the C++ version's."""
        if VALUE_LIMIT <= 0 or agent.brain is None:
            return
        rate = self._learning_rate(agent)
        if rate <= 0:
            return
        for output in range(MEMORY_GATES):
            if abs(valued[output]) > VALUE_LIMIT:
                agent.brain.learn(senses, output, max(-VALUE_LIMIT, min(VALUE_LIMIT, valued[output])), rate)

    def _parent_lessons(self, child: Bitzkey, target: float, call_target: float) -> list[tuple]:
        """A child hearing its parent call: the call, in the parent's situation, valued as its own best call, to copy;
        and what the parent then did, in its own senses holding the call, valued as its own turn, to take in."""
        if (CHILD_CALL_LEARNING <= 0 or not child.infant or child.heard_turn != self.turn or child.heard_from < 0
                or child.heard_from not in (child.mother, child.father)):
            return []
        parent = self.find_agent(child.heard_from)
        if parent is None or not parent.alive or parent.last_senses is None:
            return []
        copied = self._copied_call_target(child, parent, call_target)
        where = child.last_senses if COPY_OWN_SENSES else parent.last_senses
        lessons = [(where, output, copied) for output in self._utterance_outputs(parent) if output >= 0] if parent.last_call >= FIRST_CALL else []
        return lessons + [(child.last_senses, parent.last_choice, target)]

    def _naming_itch(self, agent: Bitzkey, senses: Sequence[float], situation: dict, valued: Sequence[float],
                     idle: bool) -> tuple[bool, int, list[float]]:
        """Naming: how far what it senses of the outside is from what it foresaw last turn; its itch builds by its greatest
        surprise, as the C++ version's. Returns (itchy, the thing that most surprised it (for the probe alone), surprise)."""
        surprise = [0.0] * len(OUTSIDE_SENSES)
        most, startled = 0.0, -1
        if NAMING > 0 and not idle and agent.has_foresaw:
            for thing, sense in enumerate(OUTSIDE_SENSES):
                off = max(0.0, min(1.0, abs(senses[sense] - agent.foresaw[thing])))
                surprise[thing] = off
                if off > most:
                    most, startled = off, thing
            agent.outside_surprise = sum(surprise) / len(OUTSIDE_SENSES)
        if not idle:  # what it foresees now, to be surprised by next turn
            agent.foresaw = [float(valued[OUTSIDE + thing]) for thing in range(len(OUTSIDE_SENSES))]
            agent.has_foresaw = True
        else:
            agent.has_foresaw = False
        if idle:
            return False, -1, surprise
        may_itch = (situation.get("herd_near", 0) > 0 and not situation.get("panic") and not situation.get("frozen")
                    and not (CUES and agent.struck_turn >= self.turn - 1)
                    and not (CUES and whim(agent.identifier ^ 0x5A17, self.turn) >= agent.intelligence))
        itchy = NAMING > 0 and may_itch and most > 0
        agent.itch = min(1.0, NAMING_KEEP * agent.itch + (most if itchy else 0.0))
        return itchy, startled, surprise
    def _copy_cue(self, listener: Bitzkey) -> None:
        """With cues, one that hears and sees another of its kind call as it acts may take that sound as its cue for it."""
        if not CUES or CUE_COPY <= 0 or listener.heard_turn != self.turn or listener.heard_from < 0:
            return
        caller = self.find_agent(listener.heard_from)
        if caller is None or not caller.alive or caller.last_senses is None or caller.last_call < FIRST_CALL or caller.species != listener.species:
            return
        if caller.call_kind == 1:
            return  # a cry tells of pain, not of what it did
        if abs(caller.x - listener.x) + abs(caller.y - listener.y) > self._sight_now(listener) or not self.in_view(listener, caller.x, caller.y):
            return  # heard, but not seen
        if whim(listener.identifier ^ 0xC0B1, self.turn) >= CUE_COPY:
            return
        listener.cues[caller.last_choice] = caller.last_call

    def _hush_lessons(self, child: Bitzkey) -> list[tuple]:
        """A young one that called with a parent in sight: its call taught how much that parent would now rather keep quiet
        than call, as (senses, output, target); only a parent that has come to prefer quiet hushes. As the C++ version's."""
        if PARENT_HUSH <= 0 or CHILD_CALL_LEARNING <= 0 or not child.infant or child.last_call < FIRST_CALL:
            return []
        if self._learning_rate(child) <= 0:
            return []
        hushing = None
        for identifier in (child.mother, child.father):
            parent = self.find_agent(identifier) if identifier is not None and identifier >= 0 else None
            if parent is None or not parent.alive or parent.quiet_wish <= 0:
                continue
            if abs(parent.x - child.x) + abs(parent.y - child.y) > self._sight_now(parent) or not self.in_view(parent, child.x, child.y):
                continue  # it must see its young call
            if hushing is None or parent.quiet_wish > hushing.quiet_wish:
                hushing = parent
        if hushing is None:
            return []
        value = limited_value(-PARENT_HUSH * hushing.quiet_wish)
        return [(child.last_senses, output, value) for output in self._utterance_outputs(child) if output >= 0]

    def _body_language_lessons(self, listener: Bitzkey, target: float, call_target: float) -> list[tuple]:
        """One that sees the caller of its kind it hears, reading what it meant by its intellect (see BODY_LANGUAGE): the
        call, in the caller's situation, to make; and what the caller then did, in its own senses, to take in; and what
        the caller pointed at, as its point."""
        if BODY_LANGUAGE <= 0 or listener.heard_turn != self.turn or listener.heard_from < 0:
            return []
        if CHILD_CALL_LEARNING > 0 and listener.infant and listener.heard_from in (listener.mother, listener.father):
            return []  # its parent's call, learnt as a child learns it
        caller = self.find_agent(listener.heard_from)
        if caller is None or not caller.alive or caller.last_senses is None or caller.last_call < FIRST_CALL:
            return []
        if abs(caller.x - listener.x) + abs(caller.y - listener.y) > self._sight_now(listener) or not self.in_view(listener, caller.x, caller.y):
            return []  # heard, but not seen
        if whim(~listener.identifier, self.turn) >= BODY_LANGUAGE * listener.mind["intellect"]:
            return []  # seen, but not read
        copied = self._copied_call_target(listener, caller, call_target)
        where = listener.last_senses if COPY_OWN_SENSES else caller.last_senses
        lessons = [*((where, output, copied) for output in self._utterance_outputs(caller) if output >= 0),  # its whole call
                   (listener.last_senses, caller.last_choice, target)]  # what the caller then did
        pointed = caller.pointed_at(self.turn - 1)
        if 0 <= pointed < len(OUTSIDE_SENSES):  # what the caller pointed at as it called: one of the outside things
            point_output = POINT + pointed
            lessons += [(where, point_output, copied) for output in self._utterance_outputs(caller) if output >= 0]
        return lessons

    @staticmethod
    def _utterance2_outputs(agent: Bitzkey) -> list[int]:
        """Its last call's second word's outputs, or its stop after the first word. As the C++ version's."""
        outputs = [-1, -1, -1]
        if CALL_WORDS < 2 or agent.last_call < FIRST_CALL:
            return outputs
        if agent.last_call2 < FIRST_CALL:
            outputs[0] = word2_output(0, -1)
            return outputs
        outputs[0] = word2_output(0, agent.last_call2 - FIRST_CALL)
        for place in range(1, min(CALL_LENGTH, MAX_SOUNDS)):
            outputs[place] = word2_output(place, agent.last_sounds2[place - 1])
            if agent.last_sounds2[place - 1] < 0:
                break
        return outputs

    @staticmethod
    def says(caller: Bitzkey, call: int, sounds) -> bool:
        """Whether a word of its call is this one. As the C++ version's."""
        if call < FIRST_CALL:
            return False
        return ((caller.call == call and list(caller.sounds) == list(sounds))
                or (caller.call2 == call and list(caller.sounds2) == list(sounds)))

    @staticmethod
    def _utterance_outputs(agent: Bitzkey) -> list[int]:
        """The outputs its last call is learnt by: its first sound's (or silence's, or the alert's), then where it went on to,
        or stopped, at each later place offered; -1 for places it never reached. As the C++ version's."""
        outputs = [-1, -1, -1]
        if agent.last_call < 0:
            return outputs
        outputs[0] = call_output(agent.last_call)
        if agent.last_call < FIRST_CALL:
            return outputs
        for place in range(1, min(CALL_LENGTH, MAX_SOUNDS)):  # each later place offered: a sound, or stopping
            outputs[place] = sound_output(place, agent.last_sounds[place - 1])
            if agent.last_sounds[place - 1] < 0:
                break
        return outputs

    @staticmethod
    def _keep_habit(agent: Bitzkey, senses) -> None:  # noqa: see _SITUATION
        """Weighs its call against its habits (see CALL_HABIT), then remembers it. As the C++ version's."""
        agent.habit_pull = 0.0
        if agent.call < FIRST_CALL:
            return
        scaled = read_senses(np.asarray(senses, dtype=float)) * 60.0
        now = np.clip(np.where(scaled >= 0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5)), -127, 127).astype(np.int8)
        said = (agent.call - FIRST_CALL, agent.sounds[0], agent.sounds[1])
        if CALL_HABIT > 0 and len(agent.habits) >= HABIT_NEIGHBOURS:
            # situations alike by what it senses of itself and the world, not what it heard, its memory, goals, plans or
            # what it pictures. As the C++ version's.
            mine_part = now[_SITUATION].astype(np.int64)
            mine = math.sqrt(float(np.dot(mine_part, mine_part)))
            alike, at_large = [], 0.0
            for habit_senses, habit_said in agent.habits:
                part = habit_senses[_SITUATION].astype(np.int64)
                theirs = math.sqrt(float(np.dot(part, part)))
                dot = float(np.dot(mine_part, part))
                match = sum(a == b for a, b in zip(said, habit_said)) / MAX_SOUNDS
                alike.append((dot / (mine * theirs) if mine > 0 and theirs > 0 else 0.0, match))
                at_large += match
            at_large /= len(alike)
            alike.sort(key=lambda pair: -pair[0])  # stable, as the C++ version's
            agent.habit_pull = sum(match for _, match in alike[:HABIT_NEIGHBOURS]) / HABIT_NEIGHBOURS - at_large
        agent.habits.append((now, said))
        del agent.habits[:-CALL_HABITS]

    @staticmethod
    def _silence_target(agent: Bitzkey, call_target: float) -> float | None:
        """What keeping quiet would have brought, after a call (see SILENCE_LESSON). As the C++ version's."""
        if SILENCE_LESSON <= 0 or agent.last_call < FIRST_CALL:
            return None
        # The whole turn without the call's habit and cost; by the Call baseline, silence's own part, nothing.
        heard = SPEAK_AS_HEARD * agent.silence_understood  # what hearing nothing would have told it
        whole = limited_value(agent.call_whole) - CALL_HABIT * agent.habit_pull - SPEAK_AS_HEARD * agent.call_understood + heard + Simulation._call_cost(agent)
        return limited_value((1 - CALL_BASELINE) * whole + CALL_BASELINE * heard)

    @staticmethod
    def hearing_itself(agent: Bitzkey) -> list[list[float]]:
        """Speak as heard: its senses as it made its last call, with the hunter, prey and meat it saw put out of them,
        hearing in turn nothing, then each of the five sounds alone, then (when it ran to more sounds) its own whole call:
        each from beside it, of its kind. As the C++ version's."""
        quiet = list(agent.last_senses)
        for sense in OUTSIDE_SENSES:
            quiet[sense] = 0.0
        for call in range(1, CALL_COUNT + 1):
            for part in ("", "_east", "_south", "_kin"):
                quiet[SENSES.index(f"heard_call_{call}{part}")] = 0.0
        for place in range(MAX_SOUNDS):
            for sound in range(CALL_COUNT):
                quiet[utterance_sense(place, sound)] = 0.0
        for name in VOICE_SENSES:
            quiet[SENSES.index(name)] = 0.0
        quiet[POINTED_SENSE] = quiet[POINTED_SENSE + 1] = quiet[POINTED_SENSE + 2] = quiet[POINTED_SENSE + 3] = 0.0
        quiet[MEANT_SENSE] = quiet[MEANT_SENSE + 1] = 0.0
        for part in range(4):
            quiet[NAMED_SENSE + part] = 0.0
        for deed in range(len(ACTIONS)):
            quiet[MEANT_DEED_SENSE + deed] = 0.0
        for wish in range(len(WISHES)):
            quiet[HEARD_WISH_SENSE + wish] = 0.0
        for place in range(MAX_SOUNDS):
            for sound in range(CALL_COUNT):
                quiet[utterance2_sense(place, sound)] = 0.0
        own = call_tag(agent, agent)  # heard, its call carries its own tag

        def hear(senses: list[float], place: int, sound: int) -> None:
            for name, value in zip(VOICE_SENSES, own):
                senses[SENSES.index(name)] = value
            senses[SENSES.index(f"heard_call_{sound + 1}")] = 1.0
            senses[SENSES.index(f"heard_call_{sound + 1}_kin")] = 1.0
            senses[utterance_sense(place, sound)] = 1.0

        heard = [quiet]
        for sound in range(CALL_COUNT):  # each sound alone
            heard.append(list(quiet))
            hear(heard[-1], 0, sound)
        if agent.last_call >= FIRST_CALL and agent.last_sounds[0] >= 0:  # its own, when it ran to more than one sound
            heard.append(list(quiet))
            hear(heard[-1], 0, agent.last_call - FIRST_CALL)
            for place in range(1, MAX_SOUNDS):
                if agent.last_sounds[place - 1] < 0:
                    break
                hear(heard[-1], place, agent.last_sounds[place - 1])
        return heard

    @staticmethod
    def understood(agent: Bitzkey, heard: Sequence[Sequence[float]]) -> float:
        """How much nearer what it saw of the outside its foresight comes hearing its own call than on the mean of hearing
        nothing or any one sound (`heard`, its brain's values for each of hearing_itself's senses). As the C++ version's."""
        if agent.last_call < FIRST_CALL or len(heard) < 1 + CALL_COUNT:
            return 0.0
        own = len(heard) - 1 if len(heard) > 1 + CALL_COUNT else 1 + agent.last_call - FIRST_CALL
        return Simulation._heard_fit(agent, heard[own]) - Simulation._heard_mean(agent, heard)

    @staticmethod
    def understood_silence(agent: Bitzkey, heard: Sequence[Sequence[float]]) -> float:
        """The same for hearing nothing (the first of `heard`): what silence is taught beside a call, so that calls and
        silence are weighed alike. As the C++ version's."""
        if agent.last_call < FIRST_CALL or len(heard) < 1 + CALL_COUNT:
            return 0.0
        return Simulation._heard_fit(agent, heard[0]) - Simulation._heard_mean(agent, heard)

    @staticmethod
    def _heard_fit(agent: Bitzkey, values: Sequence[float]) -> float:
        """How near what it saw of the outside its foresight comes, hearing as `values` were valued: the nearer, the higher.
        A call told in surprise (Naming) weighs each thing by how much it surprised the caller."""
        if agent.named >= 0 and agent.named_turn == agent.call_turn:
            weights = [agent.surprised[thing] + 1e-3 for thing in range(len(OUTSIDE_SENSES))]  # none wholly out
            off = sum(weight * abs(values[OUTSIDE + thing] - agent.last_senses[sense]) for thing, (weight, sense) in enumerate(zip(weights, OUTSIDE_SENSES)))
            return -off / sum(weights)
        off = 0.0
        for seen, sense in enumerate(OUTSIDE_SENSES):
            off += abs(values[OUTSIDE + seen] - agent.last_senses[sense]) / len(OUTSIDE_SENSES)
        return -off

    @staticmethod
    def _heard_mean(agent: Bitzkey, heard: Sequence[Sequence[float]]) -> float:
        """The mean of that for hearing nothing and each sound alone, the first 1 + CALL_COUNT of `heard`."""
        mean = 0.0
        for option in range(1 + CALL_COUNT):
            mean += Simulation._heard_fit(agent, heard[option]) / (1 + CALL_COUNT)
        return mean

    @staticmethod
    def _call_cost(agent: Bitzkey) -> float:
        """The hunger its last call's sounds cost (the alert one), as hunger weighs in its wellbeing; a whisper costs nothing.
        As the C++ version's."""
        if VOLUME > 0 and agent.volume == WHISPER:
            return 0.0
        sounds = 1 if agent.last_call >= ALERT_CALL else 0
        if agent.last_call >= FIRST_CALL:
            sounds += sum(sound >= 0 for sound in agent.last_sounds)
        return (0.5 + agent.feeling("appetite")) * CALL_COST * sounds / 100 + (CALL_EFFORT if sounds > 0 else 0.0)  # and its effort

    @staticmethod
    def _copied_call_target(learner: Bitzkey, caller: Bitzkey, call_target: float) -> float:
        """A call copied from another, valued as that one valued it, by the Call baseline. As the C++ version's."""
        return limited_value(call_target + CALL_BASELINE * (caller.call_part - learner.call_part))

    def _speak_units(self, actions: list) -> None:
        """Each that called this turn goes on, unit by unit (see MESSAGE_UNITS). As the C++ version's."""
        def word_of(agent, unit, choice):
            def find(words, thing):
                return next((word for word in words if word[3] == thing), None)
            if unit == UNIT_THING:
                return find(agent.lexicon, agent.point) if 0 <= agent.point < len(OUTSIDE_SENSES) else None
            if unit == UNIT_DEED:
                return find(agent.deeds, agent.point_one if agent.point == POINT_SELF_THING else choice)
            if unit == UNIT_NAME:
                return find(agent.names, agent.point_one) if agent.point == POINT_ONE_THING else None
            if unit == UNIT_CONCEPT:
                return find(agent.concepts, self.concept_on_mind(agent))
            return None
        speaking = []
        for agent, action, _ in actions:
            agent.unit_count, agent.units_stopped = 0, False
            if agent.call >= FIRST_CALL and agent.call_turn == self.turn and agent.brain is not None:
                agent.units_turn = self.turn
                speaking.append((agent, ACTIONS.index(action) if isinstance(action, str) else action))
                if agent.pair_turn == self.turn:  # its thing word first, after its wish word (see WISH_THING)
                    agent.units[0] = [UNIT_THING, agent.pair_call, agent.pair_sounds[0], agent.pair_sounds[1]]
                    agent.unit_count = 1
        for place in range(min(MESSAGE_UNITS, MAX_UNITS)):
            going_on = []
            for agent, choice in speaking:
                if agent.unit_count >= min(MESSAGE_UNITS, MAX_UNITS):  # said all it may (a pair begun for it)
                    continue
                valued = list(agent.brain.values(with_said(agent.last_senses, agent.units, agent.unit_count)))
                outputs = [unit_output(UNIT_STOP), *(unit_output(UNIT_SOUND + sound) for sound in range(CALL_COUNT))]
                outputs += [unit_output(unit) for unit in (UNIT_THING, UNIT_DEED, UNIT_NAME, UNIT_CONCEPT) if word_of(agent, unit, choice) is not None]
                odds = choice_odds(valued, outputs, CALL_TEMPERATURE)
                roll, picked = whim(agent.identifier ^ (0x554E4954 + place), self.turn), outputs[0]
                for output in outputs:
                    roll -= odds.get(output, 0.0)
                    picked = output
                    if roll < 0:
                        break
                unit = picked - unit_output(0)
                if unit == UNIT_STOP:
                    agent.units_stopped = True
                    continue
                word = word_of(agent, unit, choice) if unit >= UNIT_THING else None
                agent.units[agent.unit_count] = [unit, word[0], word[1], word[2]] if word is not None else [unit, FIRST_CALL + unit - UNIT_SOUND, -1, -1]
                agent.unit_count += 1
                going_on.append((agent, choice))
            speaking = going_on

    @staticmethod
    def _sounds_made(agent: Bitzkey) -> int:
        """How many sounds its current call has, 0 silent or alerting."""
        if agent.call < FIRST_CALL:
            return 0
        made = 1 + sum(sound >= 0 for sound in agent.sounds)
        if agent.units_turn == agent.call_turn:  # and its message's units
            made += sum(1 + (unit[2] >= 0) + (unit[3] >= 0) for unit in agent.units[:agent.unit_count])
        return made

    def _gauge_understanding(self, plans: list) -> None:
        """Each caller, of each who read its finger last turn: how much less surprised by the thing pointed at that one is
        now, against its foresight made as it heard, than it was as it heard (see POINTING). As the C++ version's."""
        for plan in plans:
            plan[0].understood_sum, plan[0].understood_count = 0.0, 0
            plan[0].learn_bonus = plan[0].word_understood = 0.0
            plan[0].corrected_gain, plan[0].corrected_thing, plan[0].corrected_one = 0.0, -1, -1
        if POINTING <= 0 and UNDERSTOOD <= 0:
            return
        for hearer, senses, _, _ in plans:
            if (hearer.pointed_turn != self.turn - 1 or hearer.pointed_off < 0 or not hearer.has_foresaw
                    or hearer.pointed_thing < 0 or hearer.pointed_thing >= len(OUTSIDE_SENSES)):
                continue
            caller = self.find_agent(hearer.pointed_by)
            if caller is None or not caller.alive or caller is hearer:
                continue
            thing = hearer.pointed_thing
            off = max(0.0, min(1.0, abs(senses[OUTSIDE_SENSES[thing]] - hearer.foresaw[thing])))
            caller.understood_sum += hearer.pointed_off - off
            caller.understood_count += 1
            hearer.word_understood = hearer.pointed_off - off
        for plan in plans:  # a wrong guess said back two turns ago, and the speaker since said the word again to it
            learner = plan[0]
            if LEARN_CORRECTED <= 0 or LEARN_GAIN <= 0 or learner.learn_turn != self.turn - 2 or learner.learn_correct:
                continue
            speaker = self.find_agent(learner.learn_from)
            if (speaker is None or not speaker.alive or speaker.word_turn != self.turn - 1 or speaker.word_tries <= 0
                    or speaker.address_to != learner.identifier or speaker.word_point < 0 or speaker.word_call != learner.learn_call):
                continue
            learner.corrected_gain = LEARN_CORRECTED * LEARN_GAIN * LEARN_MATCH * minds_met(learner, speaker)
            learner.corrected_thing, learner.corrected_one = speaker.word_point, speaker.word_one
            word = (speaker.word_call, list(speaker.word_sounds), speaker.word_point)  # agreed, once corrected
            self.accord(learner, speaker, *word, False, speaker.word_one)
            self.accord(speaker, learner, *word, False, speaker.word_one)
            self._witness_word(learner, speaker, *word, speaker.word_one)
        for plan in plans:  # a word said back last turn, and guessed right: worth as much to the one who said it
            learner = plan[0]
            if LEARN_GAIN <= 0 or learner.learn_turn != self.turn - 1 or not learner.learn_correct:
                continue
            understood = learner.word_understood if learner.pointed_by == learner.learn_from else 0.0
            speaker = self.find_agent(learner.learn_from)
            there = speaker is not None and speaker.alive and speaker is not learner
            learner.learn_gain = LEARN_GAIN * max(LEARN_MATCH, understood) * (minds_met(learner, speaker) if there else max(1, int(learner.mind["intellect"])))
            if there:
                speaker.learn_bonus += learner.learn_gain
                word = (learner.learn_call, list(learner.learn_sounds), learner.learn_thing)  # agreed: both lexicons, and onlookers'
                self.accord(learner, speaker, *word, False, learner.learn_one)
                self.accord(speaker, learner, *word, False, learner.learn_one)
                self._witness_word(learner, speaker, *word, learner.learn_one)

    def _credit_callers(self, plans: list, lessons: dict[int, tuple]) -> None:
        """How each one's turn went against what it expected of its choice, shared with the caller of its kind it heard as
        it chose, by that caller's care for it: kin wholly, a friend by its regard, any other a quarter (see CALL_EMPATHY)."""
        # And, with Intent, which deeds its hearers did, how many did what it intended, and how its own turn went.
        wishing = INTENT > 0 or WISH_LEARNING > 0
        for plan in plans:
            agent = plan[0]
            agent.call_credit, agent.call_listeners, agent.wishes_done, agent.intent_met = 0.0, 0, 0, 0
            agent.intent_scale_sum = 0.0
            agent.arena_credit, agent.arena_listeners = 0.0, 0
            agent.influence_credit, agent.influence_hearers = 0.0, 0
            agent.order_credit, agent.order_hearers = 0.0, 0
            agent.wish_judged, agent.wish_advantage = False, 0.0
        if wishing:
            for index, lesson in lessons.items():
                agent = plans[index][0]
                if agent.call_held and agent.chosen_turn == self.turn - 1:
                    agent.wish_judged, agent.wish_advantage = True, lesson[0] - agent.chosen_value
        # Wish-words (see WISH_WORDS): a hearer whose deed met the wish it heard within the window; each takes up the word.
        for plan in plans if WISH_WORDS > 0 else ():
            listener = plan[0]
            if (listener.last_senses is None or listener.chosen_turn != self.turn - 1 or listener.wish_heard_from < 0
                    or listener.wish_heard_wish < 0 or listener.wish_met_turn == listener.wish_heard_turn
                    or listener.chosen_turn < listener.wish_heard_turn or listener.chosen_turn - listener.wish_heard_turn >= WISH_WINDOW):
                continue
            caller = self.find_agent(listener.wish_heard_from)
            if caller is None or not caller.alive or caller is listener:
                continue
            wish = listener.wish_heard_wish
            first = listener.chosen_turn == listener.wish_heard_turn
            if not (self.deeds_of(listener, caller) >> wish) & 1:
                continue
            listener.wish_met_turn = listener.wish_heard_turn
            learn_wish_word(caller, wish, listener.wish_heard_word % WORD_KEYS, WISH_ADOPT)  # in its own voice
            learn_wish_word(listener, wish, listener.wish_heard_word, WISH_ADOPT * (DIALECT_LEARN if listener.wish_heard_group == 1 else 1.0))
            if listener.pair_heard_turn == listener.wish_heard_turn and not listener.pair_known and listener.pair_heard_thing >= 0:
                self.accord(listener, caller, listener.pair_heard_call, list(listener.pair_heard_sounds), listener.pair_heard_thing, False, -1)  # see WISH_THING
            if not first and HEEDED_JOY > 0 and (wish != WISH_BREED or caller.can_breed):  # met late: heeded all the same
                care = 1.0 if self._family(caller, listener) else max(0.25, self._regard_for(caller, listener))
                caller.reward += HEEDED_JOY * SOCIAL_SCALE * self._social_intel_scale(listener, caller) * care * caller.value(TALK_VALUE)
        if CALL_EMPATHY <= 0 and not wishing and ARENA_PAYOFF <= 0 and INFLUENCE_JOY <= 0 and INFLUENCE_LESSON <= 0 and ORDER_JOY <= 0 and ORDER_LESSON <= 0:
            return
        for index, lesson in lessons.items():
            listener = plans[index][0]
            if listener.call_heeded < 0 or listener.chosen_turn != self.turn - 1:
                continue
            caller = self.find_agent(listener.call_heeded)
            if caller is None or not caller.alive or caller is listener:
                continue
            if ((INFLUENCE_JOY > 0 or INFLUENCE_LESSON > 0) and listener.influence_turn == listener.chosen_turn
                    and caller.influence_hearers < INFLUENCE_HEARERS and (not INFLUENCE_USEFUL or lesson[0] - listener.chosen_value >= 0)):
                moved = listener.influence_given  # its call's influence on this one (see INFLUENCE_JOY)
                caller.influence_hearers += 1
                caller.influence_credit += moved
                caller.influence_life += moved
                caller.influence_moved += moved > 0.05
                caller.reward += INFLUENCE_JOY * moved * SOCIAL_SCALE * self._social_intel_scale(listener, caller) * caller.value(TALK_VALUE)
            if ((ORDER_JOY > 0 or ORDER_LESSON > 0) and listener.order_turn == listener.chosen_turn and listener.order_from == caller.identifier
                    and caller.order_hearers < INFLUENCE_HEARERS):  # its word order, against this one's habit of hearing
                caller.order_hearers += 1
                caller.order_credit += listener.order_agreed
                caller.reward += ORDER_JOY * listener.order_agreed * SOCIAL_SCALE * self._social_intel_scale(listener, caller) * caller.value(TALK_VALUE)
                tally = self.message_tally.setdefault(caller.species, {"order_judged": 0, "order_moved": 0.0})
                tally["agree_credited"] = tally.get("agree_credited", 0) + 1
                tally["agree_credit"] = tally.get("agree_credit", 0.0) + listener.order_agreed
            if not caller.call_held:
                continue
            if ARENA_PAYOFF > 0 and listener.blinded_turn == listener.chosen_turn:  # the call was all it had
                caller.arena_credit += lesson[0] - listener.chosen_value
                caller.arena_listeners += 1
            care = 1.0 if self._family(caller, listener) else max(0.25, self._regard_for(caller, listener))
            scale = SOCIAL_SCALE * self._social_intel_scale(listener, caller)
            if CALL_EMPATHY > 0:
                caller.call_credit += care * scale * (lesson[0] - listener.chosen_value)
            caller.call_listeners += 1
            if not wishing:
                continue
            deeds = self.deeds_of(listener, caller)
            caller.wishes_done |= deeds
            if caller.held_intent >= 0:
                caller.intent_met += (deeds >> caller.held_intent) & 1
                if (deeds >> caller.held_intent) & 1:
                    caller.intent_scale_sum += self._social_intel_scale(listener, caller)
                    if (HEEDED_JOY > 0 and caller.intent_met <= INFLUENCE_HEARERS
                            and (caller.held_intent != WISH_BREED or caller.can_breed)):  # heeded (see HEEDED_JOY); to breed only when ready
                        caller.reward += HEEDED_JOY * scale * care * caller.value(TALK_VALUE)
                    if caller.held_intent == WISH_BREED and WISHED_MATING_JOY > 0:  # it may yet come to a mating
                        listener.breed_wish_from, listener.breed_wish_turn = caller.identifier, self.turn
                        listener.breed_come_deed = listener.last_choice
                        listener.breed_come_senses = np.array(listener.last_senses, dtype=float, copy=True)
                        caller.breed_wish_senses = np.array(caller.call_senses, dtype=float, copy=True) if caller.call_senses is not None else None
                        caller.breed_wish_outputs = list(caller.call_outputs)
                    if LISTEN_INTENT > 0:
                        listener_regard = min(1.0, max(0.0, self._regard_for(listener, caller)))
                        regard_multiplier = 1.0 + LISTEN_INTENT_REGARD * listener_regard
                        listener.reward += LISTEN_INTENT * scale * care * regard_multiplier
                elif CALL_PRICE > 0:
                    # Ignoring a caller's intent costs the listener, scaled by regard and social scale.
                    listener_regard = min(1.0, max(0.0, self._regard_for(listener, caller)))
                    if listener_regard > 0.0:
                        listener.reward -= CALL_PRICE * scale * care * listener_regard

    def _wish_fits(self, agent: Bitzkey, wish: int, choice) -> bool:
        """Whether what `agent` does, or is, answers `wish` (see WISH_FIT)."""
        name = ACTIONS[choice] if isinstance(choice, int) and 0 <= choice < len(ACTIONS) else str(choice)
        giving = name in ("give", "offer")
        fits = {"wish_flee": name == "flee", "wish_rest": name == "rest",
                "wish_eat": name in ("eat", "forage", "browse", "uproot", "scavenge", "feast", "eat_pile", "eat_carried", "eat_seed", "eat_marrow"),
                "wish_fight": name in ("hunt", "attack", "defend", "shoot"), "wish_attack_that": name in ("hunt", "attack", "shoot"),
                "wish_defend": name == "defend" or (agent.struck_turn >= 0 and agent.struck_turn >= self.turn - 1),
                "wish_build": name in ("construct", "build_road"), "wish_breed": name == "breed" or agent.can_breed,
                "wish_feed": agent.hunger >= 50 or giving or name == "feed_young", "wish_trade": giving,
                "wish_near": name.startswith(("go_", "walk_")), "wish_away": name.startswith(("go_", "walk_"))}
        return fits.get(WISHES[wish], True)

    def deeds_of(self, hearer: Bitzkey, caller: Bitzkey) -> int:
        """The deeds of `hearer`'s last choice, as `caller`'s wishes name them, a bit for each (see INTENT)."""
        choice, deeds = hearer.last_choice, 0
        name = ACTIONS[choice] if 0 <= choice < len(ACTIONS) else ""
        headings = {"go_north": (0, -1), "go_south": (0, 1), "go_east": (1, 0), "go_west": (-1, 0),
                    "walk_north": (0, -1), "walk_south": (0, 1), "walk_east": (1, 0), "walk_west": (-1, 0)}
        if name in headings:  # nearer the caller, or further off, by which way it set out
            dx, dy = headings[name]
            east = (caller.x - hearer.x + self.width // 2) % self.width - self.width // 2
            toward = dx * east + dy * (caller.y - hearer.y)
            if toward > 0:
                deeds |= 1 << WISHES.index("wish_near")
                if BREED_WISH_READY <= 0 or hearer.can_breed:  # coming near a caller who would breed, ready itself: understood
                    deeds |= 1 << WISH_BREED
            if toward < 0:
                deeds |= 1 << WISHES.index("wish_away")
        kinds = {"flee": "wish_flee", "rest": "wish_rest", "give": "wish_trade", "offer": "wish_trade",
                 **{eat: "wish_eat" for eat in ("eat", "forage", "browse", "uproot", "scavenge", "feast", "eat_pile",
                                                "eat_carried", "eat_seed", "eat_marrow")},
                 **{fight: "wish_fight" for fight in ("hunt", "attack", "defend", "shoot")}}
        if name in kinds:
            deeds |= 1 << WISHES.index(kinds[name])
        on = hearer.acted_on
        near_caller = abs(caller.x - hearer.x) + abs(caller.y - hearer.y)
        if name == "breed" and on == caller.identifier:
            deeds |= 1 << WISH_BREED
        if name in ("hunt", "attack", "shoot"):  # what the caller pointed at: that one, or one of that kind of thing
            pointed = caller.held_point
            if ((pointed == POINT_ONE_THING and on >= 0 and on in (caller.point_one, caller.prior_point_one))
                    or (on >= 0 and pointed in (OUTSIDE_THINGS.index("threat"), OUTSIDE_THINGS.index("prey"), OUTSIDE_THINGS.index("foe")))):
                deeds |= 1 << WISH_ATTACK_THAT
        if name in ("give", "offer") and on == caller.identifier:
            deeds |= 1 << WISH_FEED
        if name == "feed_young" and hearer.identifier in (caller.mother, caller.father) and near_caller <= 1:
            deeds |= 1 << WISH_FEED
        if name == "defend" and near_caller <= 3:  # struck at one beside the caller
            deeds |= 1 << WISH_DEFEND
        if name in ("construct", "build_road"):
            deeds |= 1 << WISH_BUILD
        return deeds

    def instinct_wish(self, agent: Bitzkey, panic: bool) -> int:
        """What moves one of little intellect to call by instinct (see INSTINCT_INTELLECT), most urgent first; -1 for
        nothing. As the C++ version's."""
        if INSTINCT_INTELLECT < 0 or agent.species == "plant" or agent.mind["intellect"] > INSTINCT_INTELLECT:
            return -1
        if agent.struck_turn >= 0 and agent.struck_turn >= self.turn - 1:
            return WISH_DEFEND
        if agent.panicked or panic:
            return WISH_FLEE
        if agent.hunger >= 100:
            return WISH_FEED
        if agent.can_breed:
            return WISH_BREED
        return -1

    def choose_wish(self, agent: Bitzkey, values, panic: bool) -> int:
        """Its brain's likeliest wish, but by instinct never to breed when it cannot, and as moved. As the C++ version's."""
        instinctive = INSTINCT_INTELLECT >= 0 and agent.mind["intellect"] <= INSTINCT_INTELLECT
        ready, intent = agent.can_breed, -1
        for wish in range(len(WISHES)):
            if wish == WISH_BREED and instinctive and not ready:
                continue
            if intent < 0 or values[WISH + wish] > values[WISH + intent]:
                intent = wish
        moved = self.instinct_wish(agent, panic) if instinctive else -1
        return moved if moved >= 0 else intent

    def _call_harm_lessons(self, agent: Bitzkey) -> list[tuple]:
        """Struck soon after it called: the call it made taught the harm, against what it sensed as it made it (see
        CALL_HARM). As the C++ version's."""
        if CALL_HARM <= 0 or agent.struck_turn < 0 or agent.struck_turn <= agent.harm_taught_turn:
            return []
        agent.harm_taught_turn = agent.struck_turn
        if agent.voiced_turn < 0 or agent.voiced_turn > agent.struck_turn or agent.struck_turn - agent.voiced_turn > CALL_HARM_TURNS:
            return []
        if not agent.habits or agent.brain is None:
            return []
        rate = self._learning_rate(agent)
        if rate <= 0:
            return []
        habit_senses, said = agent.habits[-1]  # its last call, as it sensed it then
        senses = (habit_senses.astype(float) / 60.0 - _READ_SHIFT) / _READ_SCALE
        outputs = [call_output(FIRST_CALL + said[0])]
        for place in range(1, MAX_SOUNDS):  # each place after the first: the sound it added, or its stop
            outputs.append(sound_output(place, said[place]))
            if said[place] < 0:
                break
        value = limited_value(-CALL_HARM)
        return [(senses, output, value, rate) for output in outputs]

    @staticmethod
    def _record_enemy(agent: Bitzkey, enemy: int, grudge: float) -> None:
        """One that harmed it or its own (see VENDETTA). As the C++ version's."""
        if enemy < 0 or enemy == agent.identifier or agent.brain is None or grudge <= 0:
            return
        for known in agent.enemies:
            if known[0] == enemy:
                known[1] = max(known[1], grudge)
                return
        if len(agent.enemies) < ENEMIES:
            agent.enemies.append([enemy, grudge, 0.0, -1, -1, -1, False])
            return
        least = min(range(len(agent.enemies)), key=lambda at: agent.enemies[at][1])
        if agent.enemies[least][1] < grudge:
            agent.enemies[least] = [enemy, grudge, 0.0, -1, -1, -1, False]

    def _hostile_realm(self, agent: Bitzkey) -> int:
        """The colour group it regards worst, if below nothing; -1 none. As the C++ version's."""
        found, worst = -1, 0.0
        for identifier in sorted(self.realms):
            if identifier == agent.realm:
                continue
            ring = self.realms[identifier].ring
            for faction in agent.factions:
                if faction.ring == ring and faction.regard < worst:
                    worst, found = faction.regard, identifier
        return found

    @staticmethod
    def _chosen_concept(agent: Bitzkey, aim: int) -> int:
        """The craft it has tried most of those it knows, or the thing of the word it uses most. As the C++ version's."""
        if aim == CONCEPT_CRAFT:
            best = -1
            for craft in range(len(agent.craft_tries)):
                if agent.crafts >> craft & 1 and (best < 0 or agent.craft_tries[craft] > agent.craft_tries[best]):
                    best = craft
            return best
        if aim == CONCEPT_WORD:
            best = None
            for word in agent.lexicon:
                if best is None or word[5] > best[5]:
                    best = word
            return best[3] if best is not None else -1
        return -1

    def _aim_measure(self, agent: Bitzkey, aim: int, x: int, y: int, group: int, idea: int, sight: int) -> float:
        """A long aim's quantity now (see PROJECT_PULL). As the C++ version's."""
        if AIM_TARGET[aim] == TARGET_SITE:
            count = 0.0
            for dy in range(-PROJECT_REACH, PROJECT_REACH + 1):
                for dx in range(-PROJECT_REACH, PROJECT_REACH + 1):
                    cx, cy = x + dx, y + dy
                    if not (0 <= cx < self.width and 0 <= cy < self.height):
                        continue
                    cell = (cx, cy)
                    if aim == SITE_BUILT:
                        count += (cell in self.shelters) + (cell in self.works)
                    elif aim == SITE_ROADS:
                        count += cell in self.roads
                    elif aim == SITE_FIRES:
                        count += self.fires.get(cell, (0,))[0] > self.turn
                    elif aim == SITE_STORES:
                        count += (self.meat_piles.get(cell, 0) + self.fruit_piles.get(cell, 0) + self.cooked_meat_piles.get(cell, 0)
                                  + self.cooked_fruit_piles.get(cell, 0))
                    elif aim == SITE_KIND and abs(dx) + abs(dy) <= PROJECT_REACH:
                        count += sum(other.alive and other.species == agent.species for other in self._cells.get(cell, ()))
            return count
        if aim in (GROUP_FOES, GROUP_OWN):
            realm = self.realms.get(agent.realm if aim == GROUP_OWN else group)
            return float(realm.members) if realm is not None else 0.0
        if aim == GROUP_PEACE:
            realm = self.realms.get(group)
            if realm is None:
                return 0.0
            return next((faction.regard for faction in agent.factions if faction.ring == realm.ring), 0.0)
        if aim == SELF_GEAR:
            return float(agent.wielding + agent.wearing + agent.bow + len(agent.spare_tools))
        if aim == SELF_SKILLS:
            return float(sum((agent.crafts >> craft & 1) + (agent.craft_tries[craft] >= CRAFT_TRIES) for craft in range(len(agent.craft_tries))))
        if aim == SELF_STANDING:
            return float(agent.followers + agent.rank)
        word = None
        if aim == CONCEPT_WORD:
            for each in agent.lexicon:
                if each[3] == idea and (word is None or each[5] > word[5]):
                    word = each
            if word is None:
                return 0.0
        count = 0.0
        for other in self._nearby(agent, sight):
            if abs(other.x - agent.x) + abs(other.y - agent.y) > sight:
                continue
            if aim == KIN_FAMILY:
                count += self._family(agent, other)
                continue
            if other.species != agent.species:
                continue
            if aim == CONCEPT_CRAFT:
                count += idea >= 0 and bool(other.crafts >> idea & 1)
            elif aim == CONCEPT_CUSTOM:
                count += other.cooked_known > 0
            elif aim == CONCEPT_WORD:
                count += any(each[3] == word[3] and each[0] == word[0] and each[1] == word[1] and each[2] == word[2] and voice_of(each) == voice_of(word) for each in other.lexicon)
        return count

    def _call_help_lessons(self, agent: Bitzkey) -> list[tuple]:
        """Helped soon after it called while stuck: the call it made then taught the joy, against what it sensed as it
        called (see HELPED_JOY). As the C++ version's."""
        if HELPED_JOY <= 0 or agent.helped_turn < 0 or agent.helped_turn <= agent.help_taught_turn:
            return []
        agent.help_taught_turn = agent.helped_turn
        if agent.voiced_turn < 0 or agent.voiced_turn != agent.help_call_turn:  # its last call the one it made stuck
            return []
        if not agent.habits or agent.brain is None:
            return []
        rate = self._learning_rate(agent)
        if rate <= 0:
            return []
        habit_senses, said = agent.habits[-1]
        senses = (habit_senses.astype(float) / 60.0 - _READ_SHIFT) / _READ_SCALE
        outputs = [call_output(FIRST_CALL + said[0])]
        for place in range(1, MAX_SOUNDS):
            outputs.append(sound_output(place, said[place]))
            if said[place] < 0:
                break
        value = limited_value(HELPED_JOY * agent.feeling("sociability") * agent.value(HELP_VALUE))
        return [(senses, output, value, rate) for output in outputs]

    def _hawk_lessons(self, agent: Bitzkey) -> list[tuple]:
        """A hawked deal: the seller's call and the buyer's move taught, once each (see HAWK_JOY). As the C++ version's."""
        if HAWK_JOY <= 0 or agent.brain is None:
            return []
        rate = self._learning_rate(agent)
        lessons = []
        if agent.sold_turn >= 0 and agent.sold_turn > agent.sold_taught_turn:
            agent.sold_taught_turn = agent.sold_turn
            if agent.sold_call is not None and agent.sold_gain > 0 and rate > 0:
                habit_senses, said = agent.sold_call
                senses = (np.asarray(habit_senses).astype(float) / 60.0 - _READ_SHIFT) / _READ_SCALE
                value = limited_value(HAWK_JOY * agent.sold_gain * agent.feeling("sociability") * agent.value(TRADE_VALUE))
                lessons.append((senses, call_output(FIRST_CALL + said[0]), value, rate))
                for place in range(1, MAX_SOUNDS):
                    output = sound_output(place, said[place])
                    if output is not None and output >= 0:
                        lessons.append((senses, output, value, rate))
                    if said[place] < 0:
                        break
        if agent.bought_turn >= 0 and agent.bought_turn > agent.bought_taught_turn:
            agent.bought_taught_turn = agent.bought_turn
            if HAWK_BUYER and agent.bought_gain > 0 and rate > 0 and agent.hawk_deed >= 0 and agent.hawk_senses is not None:
                value = limited_value(HAWK_JOY * agent.bought_gain * agent.feeling("curiosity") * agent.value(TRADE_VALUE))
                lessons.append((np.asarray(agent.hawk_senses, dtype=float), agent.hawk_deed, value, rate))
        return lessons

    def _woo_lessons(self, agent: Bitzkey) -> list[tuple]:
        """A wooed mating: the caller's call and the comer's move taught, once each (see WOO_JOY). As the C++ version's."""
        if (WOO_JOY <= 0 and WISHED_MATING_JOY <= 0) or agent.brain is None:
            return []
        rate = self._learning_rate(agent)
        value = limited_value(mating_joy(agent, WOO_JOY))
        lessons = []
        if WOO_JOY > 0 and agent.wooed_turn >= 0 and agent.wooed_turn > agent.wooed_taught_turn:
            agent.wooed_taught_turn = agent.wooed_turn
            if agent.wooed_call is not None and rate > 0:
                habit_senses, said = agent.wooed_call
                senses = (np.asarray(habit_senses).astype(float) / 60.0 - _READ_SHIFT) / _READ_SCALE
                lessons.append((senses, call_output(FIRST_CALL + said[0]), value, rate))
                for place in range(1, MAX_SOUNDS):
                    output = sound_output(place, said[place])
                    if output is not None and output >= 0:
                        lessons.append((senses, output, value, rate))
                    if said[place] < 0:
                        break
        if WISHED_MATING_JOY > 0 and agent.wished_mating_turn >= 0 and agent.wished_mating_turn > agent.wished_mating_taught_turn:
            agent.wished_mating_taught_turn = agent.wished_mating_turn  # its wish to breed, and its sounds, which brought a mate
            if rate > 0 and agent.breed_wish_senses is not None:
                wished = limited_value(mating_joy(agent, WISHED_MATING_JOY))
                senses = np.asarray(agent.breed_wish_senses, dtype=float)
                lessons.append((senses, WISH + WISH_BREED, wished, rate))
                lessons += [(senses, output, wished, rate) for output in agent.breed_wish_outputs if output >= 0]
        if WISHED_MATING_JOY > 0 and agent.wished_came_turn >= 0 and agent.wished_came_turn > agent.wished_came_taught_turn:
            agent.wished_came_taught_turn = agent.wished_came_turn  # the deed with which it met a wish to breed, which brought a mating
            if rate > 0 and agent.breed_come_deed >= 0 and agent.breed_come_senses is not None:
                lessons.append((np.asarray(agent.breed_come_senses, dtype=float), agent.breed_come_deed,
                                limited_value(mating_joy(agent, WISHED_MATING_JOY)), rate))
        if WOO_JOY > 0 and agent.came_turn >= 0 and agent.came_turn > agent.came_taught_turn:
            agent.came_taught_turn = agent.came_turn
            if WOO_COMER and rate > 0 and agent.woo_deed >= 0 and agent.woo_senses is not None:
                lessons.append((np.asarray(agent.woo_senses, dtype=float), agent.woo_deed, value, rate))
        return lessons

    def _settled_call(self, agent: Bitzkey) -> list[tuple]:
        """Its held call lesson, with what it did to its listeners, as lessons of (senses, output, target, rate)."""
        relieved, agent.relieved = agent.relieved, False  # one who heard it was then less surprised: the itch passes
        if relieved:
            agent.itch = 0.0
        harm = self._call_harm_lessons(agent) + self._call_help_lessons(agent) + self._hawk_lessons(agent) + self._woo_lessons(agent)
        if not agent.call_held:
            return harm
        agent.call_held = False
        rate = self._learning_rate(agent)
        if rate <= 0 or agent.call_senses is None:
            return harm
        target = agent.held_call_target
        if CALL_PRICE > 0:
            target -= CALL_PRICE * SOCIAL_SCALE
        if relieved:
            target += NAMING_RELIEF
        if agent.call_listeners > 0:
            target += CALL_EMPATHY * agent.feeling("empathy") * agent.call_credit / agent.call_listeners
        if agent.call_listeners > 0 and agent.held_intent >= 0:
            target += INTENT * agent.intent_scale_sum * SOCIAL_SCALE / agent.call_listeners
        if agent.arena_listeners > 0:
            target += ARENA_PAYOFF * agent.arena_credit / agent.arena_listeners
        target += INFLUENCE_LESSON * agent.influence_credit  # how far it moved its hearers (see INFLUENCE_JOY)
        target += ORDER_LESSON * agent.order_credit  # said as its hearers are used to hearing (see ORDER_JOY)
        pointed = agent.held_point >= 0 and agent.understood_count > 0
        understood = agent.understood_sum / agent.understood_count if pointed else 0.0  # how much less surprised, on average
        target += UNDERSTOOD * understood
        learnt = agent.learn_bonus + agent.held_learn  # its word said back right: as its sayer, and as the one who said it back
        target += learnt + agent.corrected_gain  # and its wrong guess, corrected: worth a share
        target = limited_value(target)
        lessons = harm + [(agent.call_senses, output, target, rate) for output in agent.call_outputs + agent.call2_outputs if output >= 0]
        for place in range(min(MAX_UNITS, agent.held_unit_count + (1 if agent.held_units_stopped else 0))):  # and each unit
            unit = agent.held_units[place][0] if place < agent.held_unit_count else UNIT_STOP
            lessons.append((with_said(agent.call_senses, agent.held_units, place), unit_output(unit), target, rate))
        if WISH_LEARNING > 0 and agent.wish_judged:  # its wishes: each deed its hearers did, by how its own turn went
            value = limited_value(agent.wish_advantage)
            lessons += [(agent.call_senses, WISH + wish, value, rate * WISH_LEARNING)
                        for wish in range(len(WISHES)) if agent.wishes_done & (1 << wish)]
        if POINTING > 0 and agent.held_point >= 0 and (pointed or learnt != 0.0):  # what it pointed at: by how well it was understood
            lessons.append((agent.call_senses, point_output(agent.held_point), limited_value(UNDERSTOOD * understood + learnt), rate * POINTING))
        if POINTING > 0 and agent.corrected_thing >= 0 and agent.corrected_gain > 0:  # corrected: the thing meant, as its point
            lessons.append((agent.call_senses, point_output(agent.corrected_thing), limited_value(agent.corrected_gain), rate * POINTING))
        return lessons

    def _learn_batch(self, batch: BrainBatch, lessons: list[tuple | None], agents: list[Bitzkey] | None = None) -> None:
        """_learn, with replays, for every brain of a batch at once, each (agent, target, outcome, call target) or None
        for a brain with nothing to learn this turn; then the weights go back to the brains. Last, each learns from its
        call, if it chose one, as from an action untraced: what came of the turn, and the best call open now."""
        size = len(lessons)
        senses = np.zeros((size, len(SENSES)))
        actions, targets = np.zeros(size, dtype=int), np.zeros(size)
        rates, decays, taking = np.zeros(size), np.zeros(size), np.zeros(size, dtype=bool)
        replays: list[list[tuple]] = [[] for _ in range(size)]
        # Its call of two turns ago, now its listeners' turn is judged, then its last call's, each sound alike.
        calls: list[list[tuple]] = [self._settled_call(agent) for agent in agents] if agents is not None else [[] for _ in range(size)]
        for row, lesson in enumerate(lessons):
            if lesson is None:
                continue
            agent, target, outcome, call_target = lesson
            rate = self._learning_rate(agent)
            if agent.last_call >= 0:
                outputs = self._utterance_outputs(agent)
                if CALL_EMPATHY > 0 or INTENT > 0 or WISH_LEARNING > 0 or POINTING > 0 or UNDERSTOOD > 0:  # feeling for or wanting of its listeners, it holds
                    agent.call_senses, agent.call_outputs = agent.last_senses, outputs  # the lesson a turn, till theirs is judged
                    agent.call2_outputs = self._utterance2_outputs(agent)
                    agent.held_call_target, agent.call_held, agent.held_intent = call_target, rate > 0, agent.intent
                    agent.held_units = [list(unit) for unit in agent.units]  # its message's units (see MESSAGE_UNITS)
                    agent.held_unit_count = agent.unit_count if agent.units_turn == self.turn - 1 else 0
                    agent.held_units_stopped = agent.units_turn == self.turn - 1 and agent.units_stopped
                    agent.held_point = agent.pointed_at(self.turn - 1)
                    agent.held_learn = agent.learn_gain if agent.learn_correct and agent.learn_turn == self.turn - 1 else 0.0
                else:
                    calls[row] += [(agent.last_senses, output, call_target, rate) for output in outputs + self._utterance2_outputs(agent) if output >= 0]
                quiet = self._silence_target(agent, call_target)
                if quiet is not None:  # and what keeping quiet would have brought
                    calls[row].append((agent.last_senses, call_output(SILENT), quiet, rate * SILENCE_LESSON))
            if ATTEND_LEARNING > 0 and agent.attend_choice in (ATTEND_YES, ATTEND_NO):  # whether it attended, by the turn
                calls[row].append((agent.last_senses, ATTEND + agent.attend_choice, target,
                                   rate * ATTEND_LEARNING * self.willing_to_learn(agent)))
            if VOLUME > 0 and agent.last_call >= ALERT_CALL and 0 <= agent.volume_choice < VOLUME_CHOICES:  # how loud, as its call
                calls[row].append((agent.last_senses, VOLUME_OUTPUT + agent.volume_choice, call_target, rate))
            weight = lesson_weight(agent.last_choice, outcome)
            senses[row], actions[row], targets[row] = agent.last_senses, agent.last_choice, target
            rates[row] = rate * weight
            decays[row] = self._discount(agent) * self._trace_decay(agent)
            taking[row] = rates[row] > 0
            count = REPLAY_PER_INTELLECT * thinking_intellect(agent.inborn["intellect"], agent.species)
            if DIARY_ENTRIES > 0 and agent.diary and rate > 0:
                entry_senses, choice, remembered, counted = agent.diary[self.turn % len(agent.diary)][0]
                replays[row].append((entry_senses, choice, remembered, rate * counted))
            self._note_entry(agent, (agent.last_senses, agent.last_choice, target, weight), abs(outcome))
            if count:
                replays[row] += [(remembered_senses, choice, remembered, rate * counted)
                                for remembered_senses, choice, remembered, counted in agent.memories[-count:]]
                agent.memories.append((agent.last_senses, agent.last_choice, target, weight))
                del agent.memories[:-count]
        if taking.any():
            batch.learn_traced(senses, actions, targets, rates, decays, taking)
        for turn in range(max(map(len, replays), default=0)):  # every brain's first replay, then its second, and so on
            senses, rates = np.zeros((size, len(SENSES))), np.zeros(size)
            for row, replayed in enumerate(replays):
                if turn < len(replayed):
                    senses[row], actions[row], targets[row], rates[row] = replayed[turn]
            batch.learn(senses, actions, targets, rates)
        for turn in range(max(map(len, calls), default=0)):  # every brain's first call lesson, then its second, and so on
            senses, rates = np.zeros((size, len(SENSES))), np.zeros(size)
            for row, called in enumerate(calls):
                if turn < len(called):
                    senses[row], actions[row], targets[row], rates[row] = called[turn]
            batch.learn(senses, actions, targets, rates)
        taught = [self._parent_lessons(lesson[0], lesson[1], lesson[3]) if lesson is not None else [] for lesson in lessons]
        for turn in range(max(map(len, taught), default=0)):  # a child's lessons from its parent's call
            senses, rates = np.zeros((size, len(SENSES))), np.zeros(size)
            for row, parent_lessons in enumerate(taught):
                if turn < len(parent_lessons):
                    senses[row], actions[row], targets[row] = parent_lessons[turn]
                    rates[row] = self._learning_rate(lessons[row][0]) * CHILD_CALL_LEARNING
            batch.learn(senses, actions, targets, rates)
        hushed = [self._hush_lessons(lesson[0]) if lesson is not None else [] for lesson in lessons]
        for turn in range(max(map(len, hushed), default=0)):  # a young one's call, hushed by its parent
            senses, rates = np.zeros((size, len(SENSES))), np.zeros(size)
            for row, hush in enumerate(hushed):
                if turn < len(hush):
                    senses[row], actions[row], targets[row] = hush[turn]
                    rates[row] = self._learning_rate(lessons[row][0]) * CHILD_CALL_LEARNING
            batch.learn(senses, actions, targets, rates)
        read = [self._body_language_lessons(lesson[0], lesson[1], lesson[3]) if lesson is not None else [] for lesson in lessons]
        for lesson in lessons:  # and, with cues, a cue taken on from a caller seen
            if lesson is not None:
                self._copy_cue(lesson[0])
        for turn in range(max(map(len, read), default=0)):  # and from a caller seen, its body language read
            senses, rates = np.zeros((size, len(SENSES))), np.zeros(size)
            for row, seen in enumerate(read):
                if turn < len(seen):
                    senses[row], actions[row], targets[row] = seen[turn]
                    rates[row] = self._learning_rate(lessons[row][0])
            batch.learn(senses, actions, targets, rates)
        batch.write_back()
        for lesson in lessons:  # and back in time: what its memory held, which the choice read, taught to the gates that wrote it
            if lesson is None:
                continue
            agent, target = lesson[0], lesson[1]
            steps = min(len(agent.past), MEMORY_STEPS)
            if steps > 0 and MEMORY_LEARNING > 0:
                agent.brain.learn_memory(agent.last_senses, agent.past[:steps], agent.last_choice, target,
                                         self._learning_rate(agent) * MEMORY_LEARNING)

    def _dies_of_age(self, agent: Bitzkey) -> bool:
        """Past AGEING of its lifespan, the chance of dying each turn grows with age, so that about
        half live to their lifespan and almost none beyond 1.3 times it."""
        onset = AGEING * agent.lifespan
        if agent.age <= onset:
            return False
        steepness = 2 * math.log(2) / (agent.lifespan - onset) ** 2
        return self.random.random() < steepness * (agent.age - onset)

    def deaths_so_far(self) -> list[Death]:
        """Every death of the last RECENT_DEATH_TURNS turns."""
        return list(self.death_records.values())

    def _die(self, agent: Bitzkey, cause: str, killer: Bitzkey | None = None, activity: str | None = None) -> None:
        """Record a death, with what killed it and what the killer was doing. The body becomes carrion holding
        the energy it had left: a starved body leaves nothing, and a killed one half, as the killer has already
        eaten. Dying of old age is not held against the brain's last choice."""
        if killer is not None and killer.species != "plant" and agent.species != "plant":
            self._deed_seen(killer, 0.0, agent, "victory")
        self.death_records[agent.identifier] = Death(cause, agent.species, self.turn,
                                                     None if killer is None else killer.identifier,
                                                     None if killer is None else killer.species, activity,
                                                     agent.age // DAY_LENGTH)
        self._death_order.append((self.turn, agent.identifier))
        self.death_tally.add(self.death_records[agent.identifier])
        if killer is not None and killer.species != "plant" and agent.species != "plant":  # a victory: its mark, and a war's tally
            self._earn_mark(killer, agent)
            self._tally_war(killer, agent)
        if killer is not None and agent.womb and killer.species in ("predator", "omnivore"):
            # A hunter that killed a mother carrying young feels remorse for it.
            if killer.alive and killer.brain is not None:
                killer.reward -= PREGNANT_REMORSE * (0.5 + killer.feeling("empathy"))
        if killer is not None and HUNTER_RESTRAINT > 0 and agent.species != "plant" and killer.alive and killer.brain is not None and self._is_prey(killer, agent):
            # A hunter that kills where few others of its prey are left in its sight is uneasy for it.
            left = sum(1 for other in self._nearby(killer, killer.sight) if other is not agent and other.alive and self._is_prey(killer, other))
            killer.reward -= HUNTER_RESTRAINT * max(0.0, 1.0 - left / PREY_PLENTY)
        if agent.infant:  # its parents grieve, wherever they are, and learn from it what came before
            for identifier in (agent.mother, agent.father):
                parent = self.find_agent(identifier) if identifier >= 0 else None
                if parent is not None and parent.alive and parent.brain is not None:
                    parent.reward -= PARENT_GRIEF * (0.5 + parent.feeling("empathy"))
        # Its herd sees a sudden death fail; a slow one (old age, starving or the cold or heat) is not its last choice's
        # doing. Its own brain learns nothing from it, as it goes with it.
        if agent.brain is not None and agent.last_senses is not None and cause not in SLOW_DEATHS:
            self._witness(agent, -DEATH_PENALTY)
        elif agent.brain is not None and agent.last_senses is not None and cause == "starved" and FAMINE_LESSON > 0:
            self._witness(agent, -DEATH_PENALTY * FAMINE_LESSON)  # a famine's lesson
        agent.brain = None
        agent.memories = []
        agent.diary = []
        agent.womb, agent.due_turn = [], None  # the young it carried die with it
        agent.health = min(agent.health, 0.0)  # whatever the cause, a recorded death leaves it dead
        agent.died_turn = self.turn
        agent.last_action = cause
        nourished = 0.0 if agent.species == "plant" else max(0.0, 1 - agent.hunger / 100)
        agent.meat = ((CARRION_MEAT + CARRION_MEAT_FOR_SIZE * agent.physique("size")) * nourished
                      * (0.5 if cause == "killed" else 1))
        agent.rot = agent.meat / max(1, CORPSE_TURNS - FRESH_KILL_TURNS)  # it rots once no longer fresh
        agent.portions = 0 if agent.species == "plant" else 1 + agent.trait("size")
        self._add_to_pile(self.meat_piles, (agent.x, agent.y), agent.carried_meat)  # what it carried falls where it died
        self._add_to_pile(self.fruit_piles, (agent.x, agent.y), agent.carried_fruit)
        self._add_to_pile(self.cooked_meat_piles, (agent.x, agent.y), agent.cooked_meat)
        self._add_to_pile(self.cooked_fruit_piles, (agent.x, agent.y), agent.cooked_fruit)
        self._add_to_pile(self.stone_piles, (agent.x, agent.y), agent.carried_stone)
        self._add_to_pile(self.bone_piles, (agent.x, agent.y), agent.carried_bone)
        self._add_to_pile(self.wood_piles, (agent.x, agent.y), agent.carried_wood + (1 + agent.trait("size") if agent.species == "plant" else 0))  # a dead plant is wood
        if agent.weapon:  # and what it wielded and wore
            self._drop_gear((agent.x, agent.y), GEAR_KINDS[agent.weapon - 1], agent.weapon_uses)
        if agent.armour_worn:
            self._drop_gear((agent.x, agent.y), GEAR_KINDS[agent.armour_worn + 2], agent.armour_uses)
        if agent.bow:
            self._drop_gear((agent.x, agent.y), "bow", BOW_USES - agent.bow_uses)  # as worn as it was, empty or not
        for kind, uses in agent.spare_tools:
            self._drop_gear((agent.x, agent.y), GEAR_KINDS[kind - 1], uses)
        agent.spare_tools, agent.spare_hides = [], []  # the body keeps the one worn
        if agent.wagon >= 0:  # its wagon stands where it fell
            wagon = self.wagons[agent.wagon]
            wagon[2] = -1
            self.parked.setdefault((wagon[0], wagon[1]), []).append(agent.wagon)
            agent.wagon = -1
        agent.weapon = NO_WEAPON
        agent.armour_worn = NO_ARMOUR
        agent.bow, agent.bow_uses = False, 0
        agent.carried_meat = agent.carried_fruit = agent.cooked_meat = agent.cooked_fruit = agent.carried_stone = agent.carried_bone = agent.carried_wood = 0
        if agent.species != "plant":
            self._kills.setdefault((agent.x, agent.y), []).append(agent)
        self.deaths += 1
        causes = self.death_causes.setdefault(agent.species, {})
        causes[cause] = causes.get(cause, 0) + 1
        if agent.species == "plant":
            self._plants -= 1
        else:
            self._population -= 1

    # Actions

    def _act(self, agent: Bitzkey, action: str, situation: dict) -> None:
        """Call, act, remember where it fed, and tire (see ACTIVE_SHARE)."""
        agent.chatter *= CHATTER_FADE
        if situation.get("annoyed_by", -1) >= 0:  # said again what it said before: held the less well (see ANNOYANCE)
            chatterer = self.find_agent(situation["annoyed_by"])
            if chatterer is not None:
                self._note_deed(agent, chatterer, -1.0, ANNOYANCE, "plain", True)
            situation["annoyed_by"] = -1
        tally = self.initiative_tally.setdefault(agent.species, {"calls": 0, "babbled": 0, "babble_addressed": 0, "answered_back": 0, "answered_heeded": 0})
        tally["calls"] += agent.call >= FIRST_CALL and agent.call_turn == self.turn
        tally["babbled"] += bool(situation.get("babbled"))
        tally["babble_addressed"] += bool(situation.get("babble_addressed"))
        situation["babbled"] = situation["babble_addressed"] = False
        answers = situation.get("answers", [-1, -1])
        for kind, answered_from in enumerate(answers):  # those it answered feel it (see ANSWERED_JOY)
            answers[kind] = -1
            caller = self.find_agent(answered_from) if answered_from >= 0 and ANSWERED_JOY > 0 else None
            if caller is None or caller is agent or not caller.alive:
                continue
            if caller.answered_turn != self.turn:
                caller.answered_turn, caller.answered_count = self.turn, 0
            exchange = (CONVERSE_JOY > 0 and agent.replied_to != caller.identifier and caller.replied_to == agent.identifier
                        and caller.replied_turn >= 0 and self.turn - caller.replied_turn <= CONVERSE_WINDOW)  # see CONVERSE_JOY
            agent.replied_to, agent.replied_turn = caller.identifier, self.turn
            if exchange:
                agent.exchanges += 1
                caller.exchanges += 1
                agent.reward += CONVERSE_JOY * agent.feeling("sociability") * agent.value(TALK_VALUE)
                caller.reward += CONVERSE_JOY * caller.feeling("sociability") * caller.value(TALK_VALUE)
            if caller.answered_count >= ANSWERS_A_TURN:
                continue
            caller.answered_count += 1
            caller.reward += ANSWERED_JOY * caller.feeling("sociability") * caller.value(TALK_VALUE)
            caller_tally = self.initiative_tally.setdefault(caller.species, {"calls": 0, "babbled": 0, "babble_addressed": 0, "answered_back": 0, "answered_heeded": 0})
            caller_tally["answered_heeded" if kind == 0 else "answered_back"] += 1
        kind = _HELP_KINDS.get(action, -1)  # help tried (see HELPED_JOY), looked at once all have acted
        if kind == HELP_LED and HAWK_JOY > 0 and agent.heard_from >= 0 and agent.last_senses is not None:  # see HAWK_JOY
            caller = self.find_agent(agent.heard_from)
            if caller is not None and caller is not agent:
                far = abs(caller.x - agent.x) + abs(caller.y - agent.y)
                if far > 1:
                    agent.hawk_to, agent.hawk_deed, agent.hawk_move_turn, agent.hawk_far = caller.identifier, ACTIONS.index(action), self.turn, far
                    agent.hawk_senses = list(agent.last_senses)
        if (kind == HELP_LED and WOO_JOY > 0 and agent.heard_from >= 0 and agent.last_senses is not None
                and agent.can_breed):  # a move made, ready to breed, on hearing a caller from afar (see WOO_JOY)
            caller = self.find_agent(agent.heard_from)
            if caller is not None and caller is not agent:
                far = abs(caller.x - agent.x) + abs(caller.y - agent.y)
                if far > 1:
                    agent.woo_to, agent.woo_deed, agent.woo_move_turn, agent.woo_far = caller.identifier, ACTIONS.index(action), self.turn, far
                    agent.woo_senses = list(agent.last_senses)
        if kind >= 0 and agent.heard_from >= 0 and agent.last_senses is not None and (HELPED_JOY > 0 or HELPING_JOY > 0):
            agent.help_to, agent.help_deed, agent.help_kind, agent.help_turn = agent.heard_from, ACTIONS.index(action), kind, self.turn
            agent.help_pending, agent.help_senses = False, list(agent.last_senses)
        agent.plan_open = agent.project_aim >= 0  # its project's step shown in sight (see INSTRUCTED_PULL)
        if (agent.plan_open and (agent.goal_project or agent.goal_instructed) and agent.goal_kind == GOAL_FOR_DEED
                and ACTIONS.index(action) == agent.goal_target):
            agent.shown_step, agent.shown_turn = agent.goal_target, self.turn
        if agent.call != SILENT and agent.call_turn == self.turn:  # its call, as it sets about its action
            if WOO_JOY > 0 and agent.can_breed:  # called ready to breed (see WOO_JOY)
                agent.woo_call_turn = self.turn
            if WISH_WORDS > 0 and agent.call >= FIRST_CALL and agent.intent >= 0:  # see WISH_WORDS
                key = word_key(agent.call, agent.sounds)
                held = agent.wish_word[agent.intent]
                if WISH_HABIT_KEEP <= 0 or held == key:  # see WISH_HABIT_KEEP
                    learn_wish_word(agent, agent.intent, key, WISH_HABIT)
            if agent.call >= FIRST_CALL:  # its talk, for the probe (see CONVERSE_JOY)
                agent.talk_calls += 1
                agent.idle_calls += agent.hunger < 50 and agent.health > 75 and not agent.stuck and agent.struck_turn < self.turn - 1  # no need, no danger
                agent.said_things += agent.lexicon_spoke_turn == self.turn
                agent.said_deeds += agent.deed_spoke_turn == self.turn
                agent.said_names += agent.name_spoke_turn == self.turn
                agent.said_concepts += agent.concept_spoke_turn == self.turn
            if HAWK_JOY > 0 and any(self._holds(agent, good) for good in range(GOODS)):  # holding a good it might offer
                agent.hawk_call_turn = self.turn
            if agent.stuck:  # called while its goal was stuck (see HELPED_JOY)
                agent.stuck_calls += 1
                agent.project_stuck_calls += agent.goal_project
                agent.help_call_turn = self.turn
            elif agent.goal_kind != NO_GOAL:
                agent.free_calls += 1
            # each sound costs, in hunger and in stamina, the dearer the more it has called of late (see HOARSE)
            sounds = max(1, self._sounds_made(agent)) * (1.0 + HOARSE * agent.chatter)
            agent.hunger = min(100.0, agent.hunger + CALL_COST * sounds)
            agent.stamina = max(0.0, agent.stamina - agent.fatigue(CALL_FATIGUE * sounds))
            agent.chatter += 1.0
            if agent.call == ALERT_CALL and situation["alert_to"] is not None:
                self._alert(agent, situation["alert_to"])
        passed = len(agent.trail)
        agent.desire = [desire * DESIRE_FADE for desire in agent.desire]
        had = self._possessions_as(agent, agent)
        ready_before = self._ready_sets(agent)
        hunger_before = agent.hunger
        fight = self._fight_of(agent.identifier) if action != "flee" else None
        opponent = self.find_agent(fight[1] if fight[0] == agent.identifier else fight[0]) if fight else None
        if opponent is not None and opponent.alive:
            self._brawl(agent, opponent)  # in a fight, it fights, unless it flees
        else:
            caller = self.find_agent(agent.answer_to) if agent.answer_to >= 0 and self.turn - agent.answer_turn <= DAY_LENGTH else None
            if caller is not None and not caller.alive:
                caller = None
            caller_had, had_reward = (caller.reward if caller is not None else 0.0), agent.reward
            self._do(agent, action, situation)
            if caller is not None:
                self._answered(agent, caller, agent.reward - had_reward, caller.reward - caller_had)
        if agent.last_action in FED:
            agent.food_memory = (agent.x, agent.y, self.turn)
        if agent.last_action in MEALS:
            agent.reward -= self._gluttony_unease(agent, hunger_before)  # a meal it had no need of, felt as the less gluttonous feel it
        if not agent.alive:
            return
        if READY_JOY > 0:  # glad to hold all that a thing it knows needs, and as sorry to break the set, but by using or giving it
            ready_now = self._ready_sets(agent)
            agent.reward += self._ready_worth(agent, ready_now & ~ready_before)
            if action not in CRAFTS and action not in ("craft_arrows", "construct", "build_road", "give", "offer"):
                agent.reward -= self._ready_worth(agent, ready_before & ~ready_now)
        gained = self._possessions_as(agent, agent) - had
        if gained > 0:
            agent.reward += ENVY_JOY * self._envy_of(agent) * gained  # the envious, glad of better
        if self._garb_of(agent.hide) > 0:
            self._deed_seen(agent, self._garb_of(agent.hide), None, "garb")  # its garb, seen
        if agent.rank > 0 and TITLE_REGARD > 0:
            self._deed_seen(agent, TITLE_REGARD * agent.rank, None, "title")  # its title, seen
        if agent.mark and MARK_REGARD > 0:
            self._deed_seen(agent, self._mark_worth(agent.mark), None, "mark")  # and its mark
        if agent.last_action == "rested":
            agent.stamina = min(FULL_STAMINA, agent.stamina + rest_recovery())
            return
        # Tired by what it did: each square it went (flying, the more so), each blow struck, and keeping aloft over the sea.
        # A step from a road square costs ROAD_EASE of one, and is remembered and enjoyed the more, the more it is known.
        by_road = sum(1 for cell in agent.trail[passed:] if tuple(cell) in self.roads)
        cells = len(agent.trail) - passed - by_road * (1 - ROAD_EASE)
        if by_road:
            agent.road_known = min(1.0, agent.road_known + by_road / DAY_LENGTH)
            agent.reward += ROAD_JOY * agent.road_known
        if agent.wagon >= 0:  # its wagon follows, and each step drags it
            cells *= 1 + WAGON_DRAG
            self.wagons[agent.wagon][0], self.wagons[agent.wagon][1] = agent.x, agent.y
        cost = ACTION_FATIGUE + cells * STEP_FATIGUE * (FLIGHT_FATIGUE if agent.terrain == "avian" else 1.0)
        if agent.last_action in ("attacked", "pounced", "defended"):
            cost += STRIKE_FATIGUE
        if agent.last_action in ("laid road", "finished a road", "joined shelters by road"):
            cost += ROAD_FATIGUE
        if agent.aloft_at_sea:
            cost += HOVER_FATIGUE
        agent.stamina = max(0.0, agent.stamina - agent.fatigue(cost))
        if agent.aloft_at_sea and agent.exhausted:
            agent.health = 0
            self._die(agent, "drowned")  # too tired to stay aloft, with nowhere to land

    def _novelty(self, agent: Bitzkey, option: int) -> float:
        """How fresh an option is to an animal: 1 if untried or BOREDOM_HORIZON turns past, 0 if just done."""
        tried = agent.last_tried.get(ACTIONS[option], 0)
        return min(1.0, (self.turn + 1 - tried) / BOREDOM_HORIZON) if tried else 1.0

    @staticmethod
    def _hungry_meal(agent: Bitzkey, option: int) -> bool:
        return agent.hunger >= 50 and ACTIONS[option] in ("eat", "forage", "browse", "uproot", "scavenge", "feast", "eat_pile", "eat_carried", "eat_seed")

    def _do(self, agent: Bitzkey, action: str, situation: dict) -> None:
        if agent.species != "plant":
            self._discover(agent)
        on = situation.get({"hunt": "quarry", "attack": "prey", "defend": "defend_target", "shoot": "shoot_at", "breed": "mate",
                            "give": "gift_to", "offer": "trade_with"}.get(action, ""))  # whom this deed is done to (see deeds_of)
        agent.acted_on = on.identifier if isinstance(on, Bitzkey) else -1
        if action == "eat":
            cell = (agent.x, agent.y)
            if not self.grass.get(cell):  # another got here first
                agent.last_action = "found it eaten"
                return
            self.grass[cell] -= 1
            if self.grass[cell] == 0:
                del self.grass[cell]
            agent.nourish(GRASS_MEAL * agent.grazing)
            if agent.last_action == "foraged":
                self._experience(agent, "foraged_meal")
            agent.last_action = "ate"
            self._last_bite(agent)
        elif action == "forage":
            self._move_toward(agent, *situation["grass"])
            agent.last_action = "foraged"
        elif action == "browse":
            self._browse(agent, situation["flora"])
            if situation["herd_middle"] is not None and agent.last_action == "browsed":  # kept from its herd
                agent.reward -= SELFISH_JOY * self._generosity(agent)
        elif action == "uproot":
            self._uproot(agent, situation["uprootable"])
        elif action == "feast":
            self._feast(agent, situation["kill"])
            if situation["herd_middle"] is not None and agent.last_action == "feasted":
                agent.reward -= SELFISH_JOY * self._generosity(agent)
        elif action == "scavenge":
            self._scavenge(agent, situation["carrion"])
        elif action == "rest" and situation.get("frozen"):
            agent.last_action = "froze"  # paralysed by fear: nothing done, nothing gained
        elif action == "rest":
            agent.hunger = max(0, agent.hunger - agent.burn / 2)  # burns less, but eases no hunger
            agent.heal(0.015)
            agent.last_action = "rested"
            if (agent.x, agent.y) in self.shelters:  # a turn inside, remembered: it learns what a shelter is for
                agent.shelter_known = min(1.0, agent.shelter_known + 1.0 / DAY_LENGTH)
        elif action == "court":
            # Toward where it saw its suitor; the suitor itself is looked at only if it was seen within sight (the mating
            # call reaches further), as one further off can't come within reach this turn. As the C++ version.
            suitor = situation["suitor"]
            seen = situation.get("suitor_at") or (suitor.x, suitor.y)
            near = abs(seen[0] - agent.x) + abs(seen[1] - agent.y) <= MAX_SIGHT
            self._move_toward(agent, *seen)
            agent.last_action = "courted"
            if (near and suitor.alive and abs(suitor.x - agent.x) + abs(suitor.y - agent.y) <= MATE_REACH
                    and self._may_breed(agent, suitor)):
                agent.reward += mating_joy(agent, COURT_JOY)  # courted into reach, to breed
        elif action == "breed":
            mate = situation["mate"]
            if not (mate.alive and mate.can_breed and agent.can_breed
                    and abs(mate.x - agent.x) + abs(mate.y - agent.y) <= MATE_REACH):
                agent.last_action = "was spurned"  # its mate died, moved off or bred with another first
                if BLIND_BREEDING > 0 and mate.alive and REFUSED_REGARD > 0:  # asked when not ready: refused, and thought less of
                    self._note_deed(mate, agent, -1.0, REFUSED_REGARD, "plain", True, False)
                return
            agent.last_action = "mated"  # before breeding, so a parent that dies of it says so
            self._breed(agent, mate)
        elif action == "hunt":
            quarry = situation["quarry"]
            self._move_toward(agent, quarry.x, quarry.y,
                              agent.steps + (HUNT_STEPS if agent.species == "predator" else 0))  # predators chase further
            agent.last_action = "hunted"
            if quarry.alive and abs(quarry.x - agent.x) + abs(quarry.y - agent.y) <= 1:
                self._attack(agent, quarry, "hunting")
                if agent.alive:
                    agent.last_action = "pounced"
        elif action == "attack":
            prey = situation["prey"]
            if not (prey.alive and self._beside(agent, prey)):
                agent.last_action = "missed"  # it fell or got away first
                return
            self._attack(agent, prey)
        elif action == "defend":
            target = situation["defend_target"]
            if not target.alive:
                agent.last_action = "missed"
                return
            strikes = agent.species != "grazer" or agent.trait("strength") > GRAZER_DEFENCE_STRENGTH
            if agent.bow_uses > 0 and (not strikes or not self._beside(agent, target)):  # shot at: out of reach, or too weak to strike
                self._shoot(agent, target, False)
                return
            if not self._beside(agent, target):  # out of reach, with no arrows: charged, and struck once there
                self._move_toward(agent, target.x, target.y)
                agent.last_action = "charged"
                if not self._beside(agent, target):
                    return
            self._defend(agent, target, for_herd=situation["for_herd"])
        elif action == "herd":
            self._move_toward(agent, *situation["herd_middle"])
            agent.last_action = "herded"
        elif action == "store_food":
            self._provision(agent, situation["store"])
        elif action == "cache":
            self._cache_food(agent)
        elif action == "craft_arrows":
            self._craft_arrows(agent, situation["fletch_for"])
        elif action == "revisit":
            self._move_toward(agent, *situation["revisit"])
            agent.last_action = "revisited"
        elif action == "feed_young":
            self._feed_young(agent, situation["young"])
        elif action == "teach":
            self._teach(agent, situation["student"])
        elif action == "hitch":
            self._hitch(agent, situation["wagon_near"])
        elif action == "unhitch":
            self._unhitch(agent)
        elif action == "tutor":
            self._tutor(agent, situation["pupil"], situation["lesson"])
        elif action == "address":
            agent.last_action = "spoke to one" if self._speak_beside(agent, situation["addressee"]) else "went to speak to one"
        elif action == "learn":
            agent.last_action = "said a word back" if self._speak_beside(agent, situation["learn_by"]) else "went to say a word back"
        elif action == "challenge":  # a leader of its own group challenged, beside it (see CHALLENGE_GLORY)
            leader = situation.get("challenge_to")
            if leader is None or agent.humbled_until > self.turn:
                agent.last_action = "had none to challenge"
            else:
                away = abs(leader.x - agent.x) + abs(leader.y - agent.y)
                if away > 1:
                    self._move_toward(agent, leader.x, leader.y, min(agent.steps, away - 1))
                if abs(leader.x - agent.x) + abs(leader.y - agent.y) <= 1 and leader.alive and self._fight_of(leader.identifier) is None:
                    self._fights_begun.append([agent.identifier, leader.identifier, CHALLENGE_FIGHT, False])
                    agent.challenges_made += 1
                    agent.last_action = "challenged a leader"
                else:
                    agent.last_action = "went to challenge"
        elif action == "confide":  # its plan shared with one beside it (see CONFIDE_SHARE)
            other = situation.get("addressee")
            if other is None or agent.project_aim < 0:
                agent.last_action = "had no plan to share"
            elif not self._speak_beside(agent, other):
                agent.last_action = "went to share its plan"
            else:
                agent.last_action = "shared its plan"
                agent.confided += 1
                aim = agent.project_aim
                regard = min(1.0, max(0.0, self._regard_for(other, agent)))
                other.aim_value[aim] += min(1.0, max(0.0, CONFIDE_SHARE)) * agent.aim_value[aim] * regard
                other.confided_to += 1
                self.teach_values(other, self.shown_values(agent), 1.0 if self._family(other, agent) else regard)  # see VALUE_TEACH
                idea_words = [w for w in (self.concept_word(agent, aim), self.concept_word(agent, self.top_value_concept(agent))) if w is not None]
                if self._family(other, agent) or self._regard_for(other, agent) > 0:  # its words for its aim and top value (see CONCEPTS_SIZE)
                    for w in idea_words:
                        self.take_concept(other, w, LEXICON_FAMILY if self._family(other, agent) else regard, heard_voice(other, agent))
                if CONFIDE_WORDS:  # the words its plan and goal need, taken up as words settled are (see CONFIDE_WORDS)
                    deed_words = [list(w) for w in agent.deeds if 0 <= w[3] < len(ACTIONS) and (agent.project_deeds[w[3]] > 0 or (agent.goal_kind == GOAL_FOR_DEED and agent.goal_target == w[3]))]
                    thing_words = [list(w) for w in agent.lexicon if 0 <= w[3] < 21 and (agent.project_things[w[3]] > 0 or (agent.goal_kind == GOAL_FOR_THING and agent.goal_target == w[3]))]
                    for deed, words in ((True, deed_words), (False, thing_words)):
                        tally = (self.deed_tally if deed else self.lexicon_tally)[other.species]
                        for w in words:
                            before = tally["agreed"] + tally["overridden"]
                            self.accord(other, agent, w[0], [w[1], w[2]], POINT_SELF_THING if deed else w[3], False, w[3] if deed else -1)
                            tally["confided"] += tally["agreed"] + tally["overridden"] - before
                if other.project_aim < 0 or other.project_confided:
                    other.project_aim, other.project_dir = aim, agent.project_dir
                    other.project_x, other.project_y = agent.project_x, agent.project_y
                    other.project_group, other.project_concept = agent.project_group, agent.project_concept
                    other.project_turn = other.project_progress_turn = self.turn
                    other.project_last = self._aim_measure(other, aim, other.project_x, other.project_y, other.project_group,
                                                           other.project_concept, self._sight_now(other))
                    other.project_confided, other.project_from = True, agent.identifier
                    other.project_deeds = list(agent.project_deeds) if CONFIDE_STEPS else [0.0] * len(ACTIONS)  # the steps (see CONFIDE_STEPS)
                    other.project_things = list(agent.project_things) if CONFIDE_STEPS else [0.0] * 21
        elif action == "take_meat":
            self._take_meat(agent, situation)
        elif action == "take_fruit":
            self._take_fruit(agent, situation)
        elif action == "drop_meat":
            if agent.carried_meat > 0:
                agent.carried_meat -= 1
                self._add_to_pile(self.meat_piles, (agent.x, agent.y), 1)
                agent.last_action = "dropped meat"
            elif agent.cooked_meat > 0:
                agent.cooked_meat -= 1
                self._add_to_pile(self.cooked_meat_piles, (agent.x, agent.y), 1)
                agent.last_action = "dropped meat"
            else:  # gone since it chose: spoilt, eaten or passed on
                agent.last_action = "had nothing to drop"
        elif action == "drop_fruit":
            if agent.carried_fruit > 0:
                agent.carried_fruit -= 1
                self._add_to_pile(self.fruit_piles, (agent.x, agent.y), 1)
                agent.last_action = "dropped fruit"
            elif agent.cooked_fruit > 0:
                agent.cooked_fruit -= 1
                self._add_to_pile(self.cooked_fruit_piles, (agent.x, agent.y), 1)
                agent.last_action = "dropped fruit"
            else:
                agent.last_action = "had nothing to drop"
        elif action in ("take_stone", "take_bone", "take_wood"):
            self._take_material(agent, situation[action[5:] + "_pile"], action[5:])
        elif action in ("drop_stone", "drop_bone", "drop_wood"):
            material = action[5:]
            if getattr(agent, "carried_" + material) <= 0:  # a friend crafting beside it used it since it chose
                agent.last_action = "had nothing to drop"
            else:
                setattr(agent, "carried_" + material, getattr(agent, "carried_" + material) - 1)
                self._add_to_pile(getattr(self, material + "_piles"), (agent.x, agent.y), 1)
                agent.last_action = "dropped " + material
        elif action == "dress":
            self._dress(agent, situation["dressable"])
        elif action in CRAFTS:
            self._make_gear(agent, action)
        elif action == "shoot":
            self._shoot(agent, situation["shoot_at"], False)
        elif action == "practise":
            self._shoot(agent, situation["practise_on"], True)
        elif action == "cut":
            self._cut(agent, situation["timber"])
        elif action == "dig":
            self._dig(agent)
        elif action == "eat_seed":
            self._eat_seed(agent)
        elif action == "plant_seed":
            self._plant_seed(agent)
        elif action == "construct":
            self._construct(agent)
        elif action == "build_road":
            self._build_road(agent)
        elif action == "skin":
            self._skin(agent, situation["dressable"])
        elif action == "demand":
            self._demand(agent, situation["claim_from"], situation["claim"])
        elif action == "steal":
            self._steal(agent, situation["claim_from"], situation["claim"])
        elif action == "give":
            self._give(agent, situation["gift_to"], situation["gift"])
        elif action == "offer":
            self._offer(agent, situation["trade_with"], situation["wanted"], situation["offered"])
        elif action == "eat_marrow":
            self._eat_marrow(agent)
        elif action == "fertilize":
            self._fertilize(agent)
        elif action == "light_fire":
            self._light_fire(agent)
        elif action == "feed_fire":
            self._feed_fire(agent, situation["fire"])
        elif action == "cook":
            self._cook_at_hand(agent, situation)
        elif action == "take_gear":
            self._take_gear(agent, situation["gear_pile"], situation["gear_kind"])
        elif action == "drop_weapon":
            self._drop_gear((agent.x, agent.y), GEAR_KINDS[agent.weapon - 1], agent.weapon_uses)
            agent.weapon, agent.weapon_uses = NO_WEAPON, 0
            self._arrange(agent)  # another it carries to hand
            if not agent.wielding:  # as glum as gaining it was glad, unless a bow is still in hand
                agent.reward -= DON_JOY * TOOL_JOY
            agent.last_action = "dropped gear"
        elif action == "drop_armour":
            self._drop_gear((agent.x, agent.y), GEAR_KINDS[agent.armour_worn + 2], agent.armour_uses)
            agent.armour_worn, agent.armour_uses = NO_ARMOUR, 0
            agent.reward -= DON_JOY * ARMOUR_JOY  # as glum as gaining it was glad
            agent.last_action = "dropped gear"
        elif action == "eat_pile":
            self._eat_pile(agent, situation)
        elif action == "eat_carried":
            self._eat_carried(agent)
            if situation["herd_middle"] is not None and agent.last_action == "ate what it carried":
                agent.reward -= SELFISH_JOY * self._generosity(agent)
        elif action in HEADINGS:
            dx, dy, walk, went = HEADINGS[action]
            cells = 1 if walk else agent.steps
            moved = spent = 0  # as far as it goes before the map's edge (north and south) or a full square
            for step in range(1, cells + 1):
                x, y = (agent.x + dx * step) % self.width, agent.y + dy * step
                if not 0 <= y < self.height or not self._can_enter(agent, (x, y)) or self._room_in((x, y), agent) < agent.space:
                    break
                moved = step
                spent += self.slowness(x, y)  # a thicket or a river takes longer (see THICKET_SLOW, RIVER_SLOW)
                if spent >= cells:
                    break
            if moved:
                self._move(agent, (agent.x + dx * moved) % self.width, agent.y + dy * moved)
            if walk:
                agent.hunger = max(0, agent.hunger - agent.burn * WALK_REST)  # burns less, but eases no hunger
            else:
                self._effort(agent, moved)
                self._exhausted(agent)
            if moved:  # setting off pleases the curious; walking into a wall doesn't
                agent.reward += CURIOSITY_JOY * agent.feeling("curiosity")
            agent.last_action = went
        elif action == "flee":
            if situation["hunter"] and self._garb_of(agent.hide) > 0:
                self._deed_seen(agent, 0.0, None, "lie")  # a warrior's garb, running from a fight
            assailant = situation.get("assailant")
            if self._fight_of(agent.identifier) is not None or (assailant is not None and self._same_kind(agent, assailant)):
                self._deed_seen(agent, 0.0, None, "coward")  # fleeing a fight, or one of its own kind
            if situation["hunter"]:
                self._move_away(agent, situation["hunter"])
            else:
                self._move_toward(agent, max(0, min(self.width - 1, 2 * agent.x - situation["fire"][0])), max(0, min(self.height - 1, 2 * agent.y - situation["fire"][1])))
            agent.last_action = "panicked" if situation.get("panic") else "fled"

    def _browse(self, agent: Bitzkey, plant: Bitzkey) -> None:
        """Go to the plant and, once alongside, eat a fruit: far more filling than grass, and more
        so from a bigger plant. The plant is unhurt, and may be picked while it has fruit."""
        self._move_toward(agent, plant.x, plant.y)
        if not plant.alive or abs(plant.x - agent.x) + abs(plant.y - agent.y) > 1 or self.fruit_left(plant) <= 0:
            agent.last_action = "sought plants"
            return
        agent.nourish((PLANT_MEAL + PLANT_MEAL_FOR_SIZE * plant.physique("size")) * agent.browsing * self._plant_yield(plant))
        plant.fruit = self.fruit_left(plant) - 1  # a fruit picked, the plant unhurt
        plant.picked_by = agent.identifier
        self._tend(plant.x, plant.y)
        agent.reward += HARVEST_JOY
        agent.last_action = "browsed"
        self._deed_seen(agent, 0.0, None, "culture", culture="sowing")  # fruit picked without uprooting
        if plant.physique("weapons") > 0:
            self._defend(plant, agent)  # a plant can't flee, but an armed one strikes back
        self._last_bite(agent)

    def _morning_fruit(self, plant: Bitzkey) -> int:
        """The fruit a plant bears this morning: more on worked land, more again fed bone, the bone spent."""
        if (plant.x, plant.y) not in self.arable:
            return 1
        if (plant.x, plant.y) not in self.fertilized:
            return ARABLE_FRUIT
        self.fertilized.discard((plant.x, plant.y))  # the bone spent on it
        return ARABLE_FRUIT * FERTILIZED_FRUIT

    def _add_scruples(self, agent: Bitzkey, valued: list[float], situation: dict) -> None:
        empathy = EMPATHY_SCRUPLE * agent.feeling("empathy")
        tolerance = TOLERANCE_SCRUPLE * agent.feeling("tolerance")
        valued[UPROOT] -= empathy
        timber = situation.get("timber")
        if timber is not None and (timber.x, timber.y) in self.arable:  # a farmed plant; a wild one is fair game
            valued[ACTIONS.index("cut")] -= empathy
        quarry, prey, kill = situation.get("quarry"), situation.get("prey"), situation.get("kill")

        def tender(one: Bitzkey | None) -> bool:
            return one is not None and (one.infant or bool(one.womb))

        if agent.species == "predator":
            if tender(quarry):
                valued[HUNT] -= empathy
            if tender(prey):
                valued[ATTACK] -= empathy
            if tender(kill):
                valued[FEAST] -= empathy
        if quarry is not None and not self._is_prey(agent, quarry):  # a foe, not food
            valued[HUNT] -= tolerance
        if prey is not None and not self._is_prey(agent, prey):
            valued[ATTACK] -= tolerance

    @staticmethod
    def duty(agent: Bitzkey) -> float:
        """Sense of duty, 0..7: 1 is chance (see DUTY_SWAY). As the C++ version's."""
        bond = (agent.feeling("loyalty") + agent.feeling("kinship") + agent.feeling("sociability")) / 3.0
        return min(float(TRAIT_MAX), max(0.0, TRAIT_MAX * bond * (1.0 - agent.feeling("dominance"))))

    @staticmethod
    def _gluttony(agent: Bitzkey) -> float:
        """A half, plus half its appetite, less half its kinship, 0..1."""
        return min(1.0, max(0.0, 0.5 + 0.5 * agent.feeling("appetite") - 0.5 * agent.feeling("kinship")))

    @staticmethod
    def _gluttony_unease(agent: Bitzkey, hunger_before: float) -> float:
        sated = min(1.0, max(0.0, 1.0 - hunger_before / GLUTTONY_HUNGER))  # 1 not hungry at all, 0 at GLUTTONY_HUNGER
        return GLUTTONY_UNEASE * (1.0 - Simulation._gluttony(agent)) * sated

    @staticmethod
    def _generosity(agent: Bitzkey) -> float:
        """The strongest of its patience, sociability and empathy, less that of its dominance, aggression and appetite."""
        return (max(agent.feeling("patience"), agent.feeling("sociability"), agent.feeling("empathy"))
                - max(agent.feeling("dominance"), agent.feeling("aggression"), agent.feeling("appetite")))

    def _herd_store(self, agent: Bitzkey, middle: tuple[int, int], sight: int) -> tuple[int, int]:
        """The food piles, fires and shelters it sees, the one nearest its herd's middle; else that middle, to begin one."""
        best, best_far = None, 0
        sx, sy = self.tie_side(agent)
        for dx, dy in SEEN_WITHIN[sight]:
            cell = (agent.x + sx * dx, agent.y + sy * dy)
            if not (0 <= cell[0] < self.width and 0 <= cell[1] < self.height):
                continue
            if not (self.meat_piles.get(cell, 0) > 0 or self.fruit_piles.get(cell, 0) > 0 or self.cooked_meat_piles.get(cell, 0) > 0
                    or self.cooked_fruit_piles.get(cell, 0) > 0 or self.fires.get(cell, (0,))[0] > self.turn or cell in self.shelters):
                continue
            far = abs(cell[0] - middle[0]) + abs(cell[1] - middle[1])
            if best is None or far < best_far:
                best, best_far = cell, far
        return best if best is not None else middle

    def _provision(self, agent: Bitzkey, store: tuple[int, int]) -> None:
        """Its food brought to its herd's store and put down: beside a fire, else on the store itself."""
        reach = 1 if self.fires.get(store, (0,))[0] > self.turn else 0
        far = lambda: abs(store[0] - agent.x) + abs(store[1] - agent.y)
        if far() > reach:
            self._move_toward(agent, *store)
        if far() > reach:
            agent.last_action = "carried food to its herd"
            return
        if agent.carried_meat + agent.carried_fruit + agent.cooked_meat + agent.cooked_fruit <= 0:  # gone since it chose
            agent.last_action = "had nothing to store"
            return
        here = (agent.x, agent.y)
        self._add_to_pile(self.meat_piles, here, agent.carried_meat)
        self._add_to_pile(self.fruit_piles, here, agent.carried_fruit)
        self._add_to_pile(self.cooked_meat_piles, here, agent.cooked_meat)
        self._add_to_pile(self.cooked_fruit_piles, here, agent.cooked_fruit)
        agent.carried_meat = agent.carried_fruit = agent.cooked_meat = agent.cooked_fruit = 0
        agent.reward += SHARE_JOY * self._generosity(agent)  # glad to share, or, the greedy, uneasy
        if any(other is not agent and other.alive and self._is_friend(agent, other) for other in self._nearby(agent, agent.sight)):
            agent.reward += KIN_SHARE_JOY * agent.feeling("kinship")  # a friend there to share with: glad by its kinship, greedy or not
        if STASH_MEMORY > 0 and agent.told_follow[0] < 0:  # its own store remembered (see STASH_MEMORY)
            meat, fruit = self.meat_piles.get(here, 0), self.fruit_piles.get(here, 0)
            if meat + fruit > 0:
                agent.told_place = ("meat" if meat >= fruit else "fruit", agent.x, agent.y, self.turn + STASH_MEMORY)
        agent.last_action = "stored food for its herd"

    def _uproot(self, agent: Bitzkey, plant: Bitzkey) -> None:
        """A starving grazer, with food scarce about it, tears into a plant beside it, recovering from
        a bite or not: it eats UPROOT_MEALS of a feast on a body of the plant's size, and the plant
        loses UPROOT_BITE health, often all it has. An armed plant still strikes back."""
        if not plant.alive:  # another got to it first
            agent.last_action = "sought plants"
            return
        feast = FRESH_KILL_MEALS * (KILL_MEAL + KILL_MEAL_FOR_SIZE * plant.physique("size"))
        agent.nourish(UPROOT_MEALS * feast * self._plant_yield(plant))
        plant.health -= UPROOT_BITE
        plant.cooldown = PLANT_RECOVERY
        agent.reward -= UPROOT_SORROW * (0.5 + agent.feeling("empathy"))  # sorry to have torn into it
        agent.last_action = "uprooted"
        if not plant.alive:
            self._die(plant, "uprooted", agent, "uprooting")
        elif plant.physique("weapons") > 0:
            self._defend(plant, agent)
        self._last_bite(agent)

    def _opponent(self, agent: Bitzkey) -> Bitzkey | None:
        """The one it is fighting over a possession, if any."""
        fight = self._fight_of(agent.identifier)
        if fight is None:
            return None
        other = self.find_agent(fight[1] if fight[0] == agent.identifier else fight[0])
        return other if other is not None and other.alive else None

    def _flanked(self, agent: Bitzkey, target: Bitzkey | None) -> float:
        """Its pack beside the one it would strike: prey, its opponent in a fight, or a rival it would take from."""
        return 0.0 if target is None else min(2, self._pack_beside(agent, target)) / 2

    def _pack_beside(self, agent: Bitzkey, prey: Bitzkey) -> int:
        """Its pack-mates beside the prey, but itself."""
        return sum(1 for other in self._nearby(prey, 1) if other is not agent and self._herd_mate(agent, other))

    def _food_about(self, agent: Bitzkey) -> float:
        """Its food within FORAGE_RADIUS, for its sense of plenty."""
        hunts, grazes = agent.species in ("predator", "omnivore"), agent.species != "predator"
        food = sum(1 for other in self._nearby(agent, FORAGE_RADIUS)
                   if (hunts and self._is_prey(agent, other)) or (grazes and other.species == "plant"))
        if grazes:
            for dx in range(-FORAGE_RADIUS, FORAGE_RADIUS + 1):
                reach = FORAGE_RADIUS - abs(dx)
                food += sum(1 for dy in range(-reach, reach + 1) if self.grass.get((agent.x + dx, agent.y + dy), 0) > 0)
        return float(food)

    def _food_in_sight(self, agent: Bitzkey) -> bool:
        """Any grass or living plant within its sight."""
        if self.grass.get((agent.x, agent.y), 0) > 0 or self._nearest_grass(agent, agent.sight) is not None:
            return True
        return any(other.species == "plant" for other in self._nearby(agent, agent.sight))

    def _last_bite(self, agent: Bitzkey) -> None:
        """Uneasy if what it ate left no grass or plant in its sight."""
        if LAST_BITE > 0 and not self._food_in_sight(agent):
            agent.reward -= LAST_BITE

    def _feed_young(self, parent: Bitzkey, young: list[Bitzkey]) -> None:
        """Its infants within its sight fed full, at no cost to it, and it glad of it, the more the hungrier they were."""
        parent.last_action = "fed its young"
        for child in young:
            if not child.alive:
                continue
            parent.reward += FEEDING_JOY * (0.5 + parent.feeling("empathy")) * min(100.0, child.hunger) / 100
            child.hunger = 0
            self._note_deed(child, parent, FEEDING_DEED)
            self._deed_seen(parent, FEEDING_DEED, child)
            parent.reward += self._help_felt(parent, self._regard_for(parent, child))

    @staticmethod
    def _first_chance(elder: Bitzkey, student: Bitzkey) -> bool:
        """An infant untaught, and this its parent."""
        return student.infant and not student.infant_taught and elder.identifier in (student.mother, student.father)

    def _willing_student(self, elder: Bitzkey, student: Bitzkey) -> bool:
        """Its elder feeble with age; and it bright enough, awake, trusting enough, never taught, young enough for
        this elder, and with nothing against it."""
        if elder.brain is not None and student.brain is not None and self._first_chance(elder, student):
            return not self.resting_time(student)
        return (elder.brain is not None and student.brain is not None and elder.age > AGEING * elder.lifespan
                and student.inborn["intellect"] >= STUDENT_INTELLECT
                and student.age <= STUDENT_AGE * elder.age and student.taught_by < 0
                and student.feeling("trust") >= STUDENT_TRUST and not self.resting_time(student)
                and not any(known.identifier == elder.identifier and known.regard < 0 for known in student.known))

    def _teach(self, elder: Bitzkey, student: Bitzkey) -> None:
        """Its student given a copy of its brain, cut to the student's own; what the student knew is gone."""
        elder.last_action = "taught"
        first_chance = self._first_chance(elder, student)
        if not student.alive or (not first_chance and student.taught_by >= 0):  # a student is the first teacher's
            return
        student.brain = elder.brain.resized(student.brain.depth, student.brain.width)
        if first_chance:
            student.infant_taught = True
        else:
            student.taught_by = elder.identifier
        student.crafts |= elder.crafts  # and what it can make, as far as it has got at each
        student.craft_tries = [max(pair) for pair in zip(student.craft_tries, elder.craft_tries)]
        elder.reward += TEACHING_JOY * (0.5 + elder.feeling("empathy"))
        self._note_deed(student, elder, TEACHING_DEED, 1.0, "skill")
        self._deed_seen(elder, TEACHING_DEED, student, "skill")
        elder.reward += self._help_felt(elder, self._regard_for(elder, student))

    def _alert(self, agent: Bitzkey, about: Bitzkey) -> None:
        """Alert its herd within its sight: a grazer to the hunter it sees, so they may flee it from
        further than they would; a hunter to the fresh kill it sees, so they may come to feast on it. A
        herd-mate heeds it only from TRUST_REACH times its trust times its own sight away, or nearer."""
        heeded = False
        for other in self._nearby(agent, agent.sight):
            regard = self._regard_for(other, agent)
            trust = other.feeling("trust")
            belief = trust + regard * (0.5 + trust) if regard >= REGARD_STRONG else trust  # a friend's carries further
            if (self._herd_mate(agent, other) and regard > -REGARD_STRONG and abs(other.x - agent.x) + abs(other.y - agent.y)
                    <= TRUST_REACH * belief * other.sight):
                heeded = True
                self._note_deed(other, agent, ALERT_DEED)
                if agent.species == "grazer":
                    if other.alarm is None:
                        other.alarm = about.identifier
                else:
                    other.kill_alert = (about.x, about.y)
        if heeded:  # a pleasure only when a herd-mate took it in
            agent.reward += ALERT_JOY
            agent.call_pleasure += ALERT_JOY  # its call's own

    def _scavenge(self, agent: Bitzkey, corpse: Bitzkey) -> None:
        """Go to the carrion and, once alongside, eat a portion, its share of the meat left; a
        carrion-eater's gut gets the most from it. The last portion eaten, the body is gone."""
        self._move_toward(agent, corpse.x, corpse.y)
        if abs(corpse.x - agent.x) + abs(corpse.y - agent.y) > 1 or corpse.portions <= 0:
            agent.last_action = "sought carrion"
            return
        bite = corpse.meat / corpse.portions
        corpse.meat -= bite
        agent.nourish(bite * agent.digestion, meat=True)
        agent.last_action = "scavenged"
        self._eat_portion(corpse)

    def _feast(self, agent: Bitzkey, corpse: Bitzkey) -> None:
        """Go to the fresh kill and, once alongside, eat a portion of it: a whole feast, FRESH_KILL_MEALS
        times the meal of making the kill, so a large body is many feasts. It isn't scavenging; the carrion
        left shrinks by the portion's share. The last portion eaten, the body is gone."""
        self._move_toward(agent, corpse.x, corpse.y)
        if (abs(corpse.x - agent.x) + abs(corpse.y - agent.y) > 1 or not self._fresh(corpse) or corpse.meat <= 0
                or corpse.portions <= 0):
            agent.last_action = "sought a kill"  # out of reach, or already eaten
            return
        agent.nourish(FRESH_KILL_MEALS * (KILL_MEAL + KILL_MEAL_FOR_SIZE * corpse.physique("size")), meat=True)
        if agent.species == "predator":
            agent.reward += FEAST_JOY
        corpse.meat -= corpse.meat / corpse.portions
        agent.last_action = "feasted"
        self._eat_portion(corpse)

    def _tend(self, x: int, y: int) -> None:
        if (x, y) in self.arable:
            self.tended[(x, y)] = self.turn

    def _go_fallow(self) -> None:
        """Worked land untended FALLOW_YEARS gone wild, its bone with it."""
        if FALLOW_YEARS <= 0:
            return
        untended = FALLOW_YEARS * YEAR_LENGTH
        for cell in [cell for cell in self.arable if self.turn - self.tended.get(cell, 0) >= untended]:
            self.arable.discard(cell)
            self.fertilized.discard(cell)
            self.tended.pop(cell, None)

    def _spoil_piles(self) -> None:
        """Those left PILE_LASTS corpses' lifetimes since their last drop are gone."""
        life = PILE_LASTS * CORPSE_TURNS
        for piles in (self.meat_piles, self.fruit_piles):
            meat = piles is self.meat_piles
            for cell in [cell for cell in piles if cell not in self.shelters and self.turn - self.pile_turns.get((*cell, meat), 0) >= life]:
                del piles[cell]

    def _rot_materials(self) -> None:
        for cell in [cell for cell in self.sites if self.turn - self.site_turns.get(cell, 0) >= SITE_TURNS]:
            units, stone = self.sites.pop(cell), self.site_stone.pop(cell, 0)  # fallen in, its stone and wood lie where it stood
            self._add_to_pile(self.stone_piles, cell, stone)
            self._add_to_pile(self.wood_piles, cell, units - stone)
        life = PILE_LASTS * CORPSE_TURNS * WOOD_LASTS
        for piles, kind in ((self.bone_piles, "bone"), (self.wood_piles, "wood")):
            for cell in [cell for cell in piles if cell not in self.shelters and self.turn - self.pile_turns.get((*cell, kind), 0) >= life]:
                del piles[cell]

    def _add_to_pile(self, piles: dict[tuple[int, int], int], cell: tuple[int, int], portions: int) -> None:
        if portions > 0:
            self.pile_turns[(*cell, "wood" if piles is self.wood_piles else "bone" if piles is self.bone_piles else piles is self.meat_piles)] = self.turn
        left = piles.get(cell, 0) + portions
        if left > 0:
            piles[cell] = left
        else:
            piles.pop(cell, None)

    def _take_meat(self, agent: Bitzkey, situation: dict) -> None:
        """A portion from the nearer of a pile and a fresh kill, carried off rather than eaten."""
        if not situation["meat_pile"] and not situation["kill"]:
            self._take_cooked(agent, situation["eat_meat"], True)
            return
        pile, corpse = situation["meat_pile"], situation["kill"]
        far = lambda x, y: abs(x - agent.x) + abs(y - agent.y)
        if pile and (not corpse or far(*pile) <= far(corpse.x, corpse.y)):
            self._move_toward(agent, *pile)
            if far(*pile) > 1 or self.meat_piles.get(pile, 0) <= 0:
                agent.last_action = "sought a pile"
                return
            self._add_to_pile(self.meat_piles, pile, -1)
            self._windfall_eaten(agent, pile)
        else:
            self._move_toward(agent, corpse.x, corpse.y)
            if far(corpse.x, corpse.y) > 1 or not self._fresh(corpse) or corpse.meat <= 0 or corpse.portions <= 0:
                agent.last_action = "sought a kill"
                return
            corpse.meat -= corpse.meat / corpse.portions
            self._eat_portion(corpse)
        agent.carried_meat += 1
        agent.last_action = "took meat"

    def _take_fruit(self, agent: Bitzkey, situation: dict) -> None:
        """A portion from the nearer of a pile and a plant, or torn from one it may uproot. As browsing
        or uprooting wound a plant, its fruit carried off rather than eaten."""
        pile, tears = situation["fruit_pile"], situation["tears"]
        plant = situation["uprootable"] if tears else situation["flora"]
        far = lambda x, y: abs(x - agent.x) + abs(y - agent.y)
        if pile and (not plant or far(*pile) <= far(plant.x, plant.y)):
            self._move_toward(agent, *pile)
            if far(*pile) > 1 or self.fruit_piles.get(pile, 0) <= 0:
                agent.last_action = "sought a pile"
                return
            self._add_to_pile(self.fruit_piles, pile, -1)
            self._windfall_eaten(agent, pile)
            agent.carried_fruit += 1
            agent.last_action = "took fruit"
            return
        if not tears:
            self._move_toward(agent, plant.x, plant.y)
        if not plant.alive or far(plant.x, plant.y) > 1 or (not tears and self.fruit_left(plant) <= 0):
            agent.last_action = "sought plants"
            return
        if tears:
            plant.health -= UPROOT_BITE
            plant.cooldown = PLANT_RECOVERY
            agent.reward -= UPROOT_SORROW * (0.5 + agent.feeling("empathy"))
        else:
            plant.fruit = self.fruit_left(plant) - 1  # a fruit picked, the plant unhurt
            plant.picked_by = agent.identifier
            self._tend(plant.x, plant.y)
            agent.reward += HARVEST_JOY
            self._deed_seen(agent, 0.0, None, "culture", culture="sowing")
        agent.carried_fruit += 1
        agent.last_action = "took fruit"
        if not plant.alive:
            self._die(plant, "uprooted", agent, "uprooting")
        elif plant.physique("weapons") > 0:
            self._defend(plant, agent)

    def _eat_pile(self, agent: Bitzkey, situation: dict) -> None:
        """A portion of whichever pile in sight would fill it more, going to it first."""
        meat = MEAT_PORTION * agent.digestion if situation["eat_meat"] else 0.0
        fruit = FRUIT_PORTION * self.fruit_share(agent, True) if situation["eat_fruit"] else 0.0
        eats_meat = meat >= fruit
        pile = situation["eat_meat"] if eats_meat else situation["eat_fruit"]
        piles = self.cooked_meat_piles if eats_meat else self.cooked_fruit_piles  # the cooked first
        if piles.get(pile, 0) <= 0:
            piles = self.meat_piles if eats_meat else self.fruit_piles
        self._move_toward(agent, *pile)
        if (abs(pile[0] - agent.x) + abs(pile[1] - agent.y) > 1 or piles.get(pile, 0) <= 0
                or (piles is self.fruit_piles and self.fruit_share(agent, False) <= 0)):
            agent.last_action = "sought a pile"
            return
        self._add_to_pile(piles, pile, -1)
        self._windfall_eaten(agent, pile)
        cooked = piles is self.cooked_meat_piles or piles is self.cooked_fruit_piles
        if piles is self.fruit_piles:
            self._keep_seed(agent)
        agent.nourish((meat if eats_meat else fruit) * (COOKED_FOOD if cooked else 1.0), meat=eats_meat)
        self._taste(agent, cooked)
        if piles is (self.cooked_fruit_piles if agent.species == "predator" else self.cooked_meat_piles):
            self._lean_to_meat(agent, MARROW_LEAN * max(0.0, COOKED_LEAN))  # see COOKED_LEAN
        agent.last_action = "ate from a pile"

    @staticmethod
    def _taste(agent: Bitzkey, cooked: bool) -> None:
        """The delight of a cooked portion, or the letdown of a raw one once it knows better."""
        tasty = TASTE_JOY * agent.feeling("appetite")  # its sense of taste, the keener the hungrier its nature
        if not cooked:
            agent.reward -= tasty + RAW_DISTASTE * agent.cooked_known
            return
        agent.reward += tasty
        agent.cooked_known = min(1.0, agent.cooked_known + COOKED_TASTE)
        agent.reward += COOKED_JOY * (0.5 + agent.cooked_known)

    def _cooking_smell(self, agent: Bitzkey, sight: int) -> float:
        """Closeness of the nearest cooking smelt, cooked food or a fire cooked on within the day; 0 none."""
        if not self._any_piles and not self.fires:
            return 0.0
        reach = min(MAX_SIGHT, max(sight, round(sight * SMELL_REACH)))

        def smells(cell: tuple[int, int]) -> bool:
            return (self.cooked_meat_piles.get(cell, 0) > 0 or self.cooked_fruit_piles.get(cell, 0) > 0
                    or (self.fires.get(cell, (0,))[0] > self.turn and self.cooked_on.get(cell, -DAY_LENGTH - 1) + DAY_LENGTH > self.turn))
        if smells((agent.x, agent.y)):
            return 1.0
        sx, sy = self.tie_side(agent)
        for dx, dy in SEEN_WITHIN[reach]:
            cell = (agent.x + sx * dx, agent.y + sy * dy)
            if smells(cell):
                return self._closeness(agent, cell, reach)
        return 0.0

    def _eat_carried(self, agent: Bitzkey) -> None:
        """A portion of whichever it carries would fill it more."""
        has_meat = agent.carried_meat + agent.cooked_meat > 0
        has_fruit = (agent.carried_fruit + agent.cooked_fruit > 0 if self.fruit_share(agent, False) > 0
                     else agent.cooked_fruit > 0 and self.fruit_share(agent, True) > 0)
        if not has_meat and not has_fruit:  # gone since it chose: spoilt, or passed on
            agent.last_action = "found nothing carried"
            return
        meat = MEAT_PORTION * agent.digestion * (COOKED_FOOD if agent.cooked_meat > 0 else 1.0) if has_meat else 0.0
        fruit = FRUIT_PORTION * self.fruit_share(agent, agent.cooked_fruit > 0) * (COOKED_FOOD if agent.cooked_fruit > 0 else 1.0) if has_fruit else 0.0
        eats_meat = has_meat and (not has_fruit or meat >= fruit)
        self._taste(agent, (agent.cooked_meat if eats_meat else agent.cooked_fruit) > 0)
        if eats_meat:  # the cooked first
            if agent.cooked_meat > 0:
                if agent.species == "grazer":
                    self._lean_to_meat(agent, MARROW_LEAN * max(0.0, COOKED_LEAN))  # see COOKED_LEAN
                agent.cooked_meat -= 1
            else:
                agent.carried_meat -= 1
        elif agent.cooked_fruit > 0:
            if agent.species == "predator":
                self._lean_to_meat(agent, MARROW_LEAN * max(0.0, COOKED_LEAN))  # see COOKED_LEAN
            agent.cooked_fruit -= 1
        else:
            agent.carried_fruit -= 1
            self._keep_seed(agent)
        agent.nourish(meat if eats_meat else fruit, meat=eats_meat)
        agent.last_action = "ate what it carried"

    def _eat_portion(self, corpse: Bitzkey) -> None:
        """A portion of a body eaten: once the last is, the body is gone at the turn's end."""
        corpse.portions -= 1
        if corpse.portions > 0:
            return
        corpse.meat = 0.0
        corpse.died_turn = self.turn - CORPSE_TURNS
        for found in (self._kills, self._carrion):
            bodies = found.get((corpse.x, corpse.y))
            if bodies and corpse in bodies:
                bodies.remove(corpse)

    def _fresh(self, corpse: Bitzkey) -> bool:
        """Whether a body is still a fresh kill, not yet carrion."""
        return corpse.died_turn is not None and self.turn - corpse.died_turn <= FRESH_KILL_TURNS

    @staticmethod
    def _damage(attacker: Bitzkey, defender: Bitzkey, defending: bool = False) -> float:
        """One blow: the attacker's might, sharpened by weapons, blunted by the defender's toughness;
        size counts strongly in both. A plant's thorns are mostly its weapons, a little its size,
        and owe nothing to strength. Struck in defence, a grazer's or omnivore's weapons count for less."""
        if attacker.species == "plant":
            thorns = THORN_SIZE_SHARE * attacker.physique("size") + (1 - THORN_SIZE_SHARE) * attacker.physique("weapons")
            return THORN_FORCE * thorns * (1 - 0.6 * defender.toughness) * (INFANT_THORNS if defender.infant else 1.0)
        weak = GRAZER_FORCE if attacker.species == "grazer" and not defending else 1.0  # no natural weapons to attack with
        force = STRIKE_FORCE * (2 + 9 * attacker.might) * weak
        armed = Simulation._armed(attacker) * (Simulation._defence_share(attacker) if defending else 1.0)
        return force * (1 + 0.75 * armed) * (1 - 0.6 * Simulation._gear_toughness(defender)) * Simulation._gear_force(attacker)

    @staticmethod
    def _defence_share(animal: Bitzkey) -> float:
        """The share of its weapons an animal brings to defence."""
        return {"grazer": GRAZER_DEFENCE_WEAPONS, "omnivore": OMNIVORE_DEFENCE_WEAPONS}.get(animal.species, 1.0)

    @staticmethod
    def _gear_pays(striker: Bitzkey, struck: Bitzkey, blow: float) -> None:
        """What the striker's weapon added to a blow is a joy to it, and what the struck one's armour took off a joy to
        that, each by its share of the defender's health."""
        if striker.species == "plant" or struck.max_health <= 0:
            return
        force = Simulation._gear_force(striker)
        if force > 1:
            striker.reward += TOOL_JOY * min(1.0, blow * (1 - 1 / force) / struck.max_health)
        if struck.armour_worn and struck.species != "plant":
            worn = Simulation._gear_toughness(struck)
            taken = blow * 0.6 * (worn - struck.toughness) / (1 - 0.6 * worn)  # the blow without it, less the blow
            struck.reward += ARMOUR_JOY * min(1.0, taken / struck.max_health)

    @staticmethod
    def _gear_toughness(agent: Bitzkey) -> float:
        """Its toughness with what it wears: a hide, on top of all else."""
        clothed = agent.toughness + (1 - SIZE_IN_MIGHT) * agent.hide_armour
        if not agent.armour_worn:
            return min(1.0, clothed)
        natural = agent.physique("armour")
        return min(1.0, clothed + (1 - SIZE_IN_MIGHT) * (ARMOUR_FORCE * max(natural, ARMOUR_LEAST / TRAIT_MAX) - natural))

    @staticmethod
    def _gear_force(agent: Bitzkey) -> float:
        """How many times as hard what it wields strikes."""
        return WEAPON_FORCE if agent.weapon else STONE_FORCE if agent.carried_stone > 0 else 1.0

    @staticmethod
    def _wear_weapon(agent: Bitzkey) -> None:
        if agent.weapon in (BONE_AXE, CLUB):
            agent.weapon_uses += 1
            if agent.weapon_uses >= GEAR_USES:
                agent.weapon, agent.weapon_uses = NO_WEAPON, 0
                Simulation._wield_best(agent)  # another it carries to hand

    @staticmethod
    def _wield_best(agent: Bitzkey) -> None:
        """A stone axe first, then a bone axe, then a club, the least worn of each; a bone axe or club only with no armour on."""
        if agent.weapon:
            agent.spare_tools.append([agent.weapon, agent.weapon_uses])
        agent.weapon, agent.weapon_uses = NO_WEAPON, 0
        rank = lambda tool: (3 if tool[0] == STONE_AXE else 2 if tool[0] == BONE_AXE else 1) * 10000 - tool[1]
        best = None
        for tool in agent.spare_tools:
            if (tool[0] == STONE_AXE or not agent.armour_worn) and (best is None or rank(tool) > rank(best)):
                best = tool
        if best is not None:
            agent.weapon, agent.weapon_uses = best
            agent.spare_tools.remove(best)

    @staticmethod
    def _wear_best(agent: Bitzkey) -> None:
        """The finest hide, by the kind it came from, then its armour."""
        if agent.hide:
            agent.spare_hides.append([agent.hide, agent.hide_armour])
        agent.hide, agent.hide_armour = 0, 0.0
        if agent.spare_hides:
            best = max(agent.spare_hides, key=lambda hide: (hide[0], hide[1]))
            agent.hide, agent.hide_armour = best
            agent.spare_hides.remove(best)

    def _arrange(self, agent: Bitzkey) -> None:
        """Both, and what it cannot carry falls, the least worth first: a tool to the pile on its square, a hide lost."""
        self._wield_best(agent)
        self._wear_best(agent)
        while agent.load > agent.capacity and (agent.spare_tools or agent.spare_hides):
            tool = min(agent.spare_tools, key=lambda one: _tool_worth(one[0]), default=None)
            hide = min(agent.spare_hides, key=lambda one: one[0], default=None)
            if hide is None or (tool is not None and _tool_worth(tool[0]) <= hide[0] / 3):
                self._drop_gear((agent.x, agent.y), GEAR_KINDS[tool[0] - 1], tool[1])
                agent.spare_tools.remove(tool)
            else:
                agent.spare_hides.remove(hide)

    def _spend_tool(self, agent: Bitzkey, kind: int) -> None:
        """One of that kind, in hand or carried, used up."""
        if agent.weapon == kind:
            agent.weapon, agent.weapon_uses = NO_WEAPON, 0
        else:
            for tool in agent.spare_tools:
                if tool[0] == kind:
                    agent.spare_tools.remove(tool)
                    break
        self._arrange(agent)

    @staticmethod
    def _wear_armour(agent: Bitzkey) -> None:
        if agent.armour_worn:
            agent.armour_uses += 1
            if agent.armour_uses >= GEAR_USES:
                agent.armour_worn, agent.armour_uses = NO_ARMOUR, 0

    def _cut(self, agent: Bitzkey, plant: Bitzkey) -> None:
        """An axe fells a plant, which leaves its wood, and its seeds to its feller."""
        self._move_toward(agent, plant.x, plant.y)
        if abs(plant.x - agent.x) + abs(plant.y - agent.y) > 1 or not plant.alive:
            agent.last_action = "sought plants"
            return
        if (plant.x, plant.y) in self.arable:  # sorry to fell a farmed one
            agent.reward -= UPROOT_SORROW * (0.5 + agent.feeling("empathy"))
        for _ in range(self.fruit_capacity(plant)):  # its seeds, a seed for each fruit it would bear, as many as it can carry
            self._keep_seed(agent)
        plant.health = 0
        self._wear_weapon(agent)
        agent.last_action = "cut down a plant"
        self._die(plant, "cut down", agent, "cutting")

    def _keep_seed(self, agent: Bitzkey) -> None:
        if agent.carried_seed < agent.capacity:
            agent.carried_seed += 1

    def _eat_seed(self, agent: Bitzkey) -> None:
        agent.carried_seed -= 1
        agent.nourish(FRUIT_PORTION * SEED_FOOD * agent.browsing, meat=False)
        agent.last_action = "ate a seed"

    def _plant_seed(self, agent: Bitzkey) -> None:
        """A plant at home where it is sown, sprouting as any seed does: from a seed it carries, else a whole fruit, whose
        flesh feeds the ground as crushed bone does."""
        fruit = agent.carried_seed <= 0
        if fruit and agent.carried_fruit <= 0:  # eaten or dropped since it chose
            agent.last_action = "had nothing to plant"
            return
        if fruit:
            agent.carried_fruit -= 1
            self.fertilized.add((agent.x, agent.y))
        else:
            agent.carried_seed -= 1
        self._tend(agent.x, agent.y)
        dna = make_dna(SPECIES.index("plant"), self.random)
        dna = dna & ~(0x3 << TEMPERATURE_SHIFT) | zone_temperature(agent.y, self.height) << TEMPERATURE_SHIFT
        self.seeds.append((agent.x, agent.y, with_terrain(dna, "terrestrial"), 0, self.turn))
        self.sowers[(agent.x, agent.y, self.turn)] = agent.identifier
        agent.reward += PLANTING_JOY * (0.5 + agent.feeling("curiosity"))
        agent.last_action = "planted a fruit" if fruit else "planted a seed"
        self._deed_seen(agent, CRAFT_DEED, None, "skill", culture="sowing")

    def _dig(self, agent: Bitzkey) -> None:
        """An axe or club finds a stone in the ground, carried or left here."""
        self._wear_weapon(agent)
        agent.last_action = "dug"
        if zone_temperature(agent.y, self.height) == MEDIUM or self.watered(agent.x, agent.y):  # only temperate land, or hot land near water, can be worked
            self.arable.add((agent.x, agent.y))
            self._tend(agent.x, agent.y)
        if self.random.random() >= DIG_CHANCE:
            return
        if agent.load < agent.capacity:
            agent.carried_stone += 1
        else:
            self._add_to_pile(self.stone_piles, (agent.x, agent.y), 1)
        agent.last_action = "dug up a stone"

    def _fire_friendly(self, agent: Bitzkey, fire: tuple[int, int]) -> bool:
        """Lit by it, a herd-mate or a friend: a friend's fire welcomes as a herd's does, so that those who live alone
        may share one."""
        lighter = self.fires[fire][1]
        if lighter == agent.identifier:
            return True
        other = self.find_agent(lighter)
        return other is not None and (self._herd_mate(agent, other) or self._regard_for(agent, other) >= REGARD_STRONG)

    def _warmed_by_fire(self, agent: Bitzkey, here: int) -> bool:
        if not self.fires or here <= agent.climate[0]:  # only against the cold
            return False
        return any(until > self.turn and abs(x - agent.x) + abs(y - agent.y) <= FIRE_REACH for (x, y), (until, _) in self.fires.items())

    def _safe_inside(self, animal: Bitzkey) -> bool:
        """At rest in a shelter or a wagon, out of reach."""
        return ACTIONS[animal.last_choice] == "rest" and self._under_cover(animal)

    def _under_cover(self, animal: Bitzkey) -> bool:
        """In a shelter, dragging a wagon, or by one no one drags."""
        return (animal.x, animal.y) in self.shelters or animal.wagon >= 0 or bool(self.parked.get((animal.x, animal.y)))

    @staticmethod
    def _wagon_load(agent: Bitzkey) -> tuple[str, ...]:
        """As a wagon's goods: stone, wood, bone, meat, fruit, cooked meat and fruit."""
        return ("carried_stone", "carried_wood", "carried_bone", "carried_meat", "carried_fruit", "cooked_meat", "cooked_fruit")

    def _hitch(self, agent: Bitzkey, wagon: int | None) -> None:
        """It drags it, and what it holds comes to its load as far as it has room."""
        if wagon is None or agent.wagon >= 0:
            return
        it = self.wagons[wagon]
        if it[2] >= 0:  # another beside it hitched it first: a wagon has one to drag it
            return
        parked = self.parked.get((it[0], it[1]), [])
        if wagon in parked:
            parked.remove(wagon)
            if not parked:
                del self.parked[(it[0], it[1])]
        it[0], it[1], it[2] = agent.x, agent.y, agent.identifier
        agent.wagon = wagon
        for good, name in enumerate(self._wagon_load(agent)):
            while it[3][good] > 0 and agent.load < agent.capacity:
                it[3][good] -= 1
                setattr(agent, name, getattr(agent, name) + 1)
        agent.last_action = "hitched a wagon"

    def _unhitch(self, agent: Bitzkey) -> None:
        """It leaves it where it stands, with what it can no longer carry."""
        if agent.wagon < 0:
            return
        it = self.wagons[agent.wagon]
        it[0], it[1], it[2] = agent.x, agent.y, -1
        self.parked.setdefault((agent.x, agent.y), []).append(agent.wagon)
        agent.wagon = -1
        for good, name in enumerate(self._wagon_load(agent)):
            while agent.load > agent.capacity and getattr(agent, name) > 0:
                setattr(agent, name, getattr(agent, name) - 1)
                it[3][good] += 1
        self._arrange(agent)  # and spare tools or hides it cannot carry fall
        agent.last_action = "unhitched its wagon"

    def _construct(self, agent: Bitzkey) -> None:
        """A unit of what it carries, stone first, into the shelter on its square."""
        if agent.carried_stone <= 0 and agent.carried_wood <= 0:  # a friend crafting beside it used them since it chose
            agent.last_action = "had nothing to build with"
            return
        self._deed_seen(agent, 0.0, None, "culture", culture="craft")
        cell = (agent.x, agent.y)
        if agent.carried_stone > 0:
            agent.carried_stone -= 1
            self.site_stone[cell] = self.site_stone.get(cell, 0) + 1
        else:
            agent.carried_wood -= 1
        self.sites[cell] = self.sites.get(cell, 0) + 1
        self.site_turns[cell] = self.turn
        self._wear_weapon(agent)
        agent.last_action = "built"
        # Each stage thrills more than the last, the curious most; finishing the shelter, twice the thrill of a whole one.
        # One who has rested in a shelter knows what it builds, and longs for it whatever its curiosity.
        inspiration = BUILD_THRILL * (agent.feeling("curiosity") + SHELTER_LONGING * agent.shelter_known)
        if self.sites[cell] >= SHELTER_UNITS:
            del self.sites[cell]
            self.site_stone.pop(cell, None)
            self.shelters.add(cell)
            agent.reward += 2 * inspiration
            agent.last_action = "finished a shelter"
        else:
            agent.reward += inspiration * self.sites[cell] / SHELTER_UNITS

    def _can_crush(self, agent: Bitzkey) -> bool:
        """A bone to hand and something to crush it with."""
        return (agent.has_tool(CLUB) or agent.has_tool(STONE_AXE) or agent.carried_stone > 0) and (agent.carried_bone > 0 or self.bone_piles.get((agent.x, agent.y), 0) > 0)

    def _crush_bone(self, agent: Bitzkey) -> bool:
        """Spends the bone it carries, or else one from the pile on its square; False if another took the last first."""
        cell = (agent.x, agent.y)
        if agent.carried_bone:
            agent.carried_bone -= 1
        elif self.bone_piles.get(cell, 0) > 0:
            self.bone_piles[cell] -= 1
            if not self.bone_piles[cell]:
                del self.bone_piles[cell]
        else:
            agent.last_action = "found no bone"
            return False
        return True

    def _eat_marrow(self, agent: Bitzkey) -> None:
        if not self._crush_bone(agent):
            return
        agent.nourish(MEAT_PORTION * agent.digestion, True)
        agent.last_action = "ate marrow"
        self._lean_to_meat(agent, MARROW_LEAN)

    @staticmethod
    def fruit_share(agent: Bitzkey, cooked: bool) -> float:
        """The share of fruit's food it gets (PREDATOR_COOKED_FRUIT). As the C++ version's."""
        if agent.browsing > 0:
            return agent.browsing
        if not cooked or agent.species != "predator":
            return 0.0
        return BROWSING["omnivore"] * max(0.0, PREDATOR_COOKED_FRUIT)

    @staticmethod
    def _lean_to_meat(agent: Bitzkey, lean: float) -> None:
        """A grazer's or predator's lean toward omnivore; at the full of it, one (MARROW_LEAN, COOKED_LEAN). As the C++ version's."""
        if agent.species not in ("grazer", "predator") or lean <= 0:
            return
        agent.meat_lean = min(1.0, agent.meat_lean + lean)
        if agent.meat_lean < 1.0 - 1e-9:
            return
        shift = 32  # the species trait is the ring's first; the species is it mod 4
        agent.dna = (agent.dna & ~(0x3 << shift)) | (2 << shift)  # omnivore
        for name in [name for name in vars(agent) if isinstance(getattr(type(agent), name, None), cached_property)]:
            del agent.__dict__[name]  # all it is, worked out again from its genes
        agent.meat_lean = 0.0

    def _fertilize(self, agent: Bitzkey) -> None:
        if not self._crush_bone(agent):
            return
        self.fertilized.add((agent.x, agent.y))
        self._tend(agent.x, agent.y)
        agent.reward += FERTILIZING_JOY * (0.5 + agent.feeling("curiosity"))
        agent.last_action = "fertilized the land"
        self._deed_seen(agent, CRAFT_DEED, None, "skill")

    def _build_road(self, agent: Bitzkey) -> None:
        """A turn's work on the road on its square."""
        if agent.carried_stone < ROAD_STONES:  # a friend crafting beside it used them since it chose
            agent.last_action = "had nothing to build with"
            return
        cell = (agent.x, agent.y)
        self._wear_weapon(agent)
        self._deed_seen(agent, 0.0, None, "culture", culture="craft")
        agent.last_action = "laid road"
        # As building a shelter: each turn thrills more than the last, the curious and those who know roads most.
        inspiration = ROAD_THRILL * (agent.feeling("curiosity") + ROAD_LONGING * agent.road_known)
        self.road_work[cell] = self.road_work.get(cell, 0) + 1
        if self.road_work[cell] < ROAD_TURNS:
            agent.reward += inspiration * self.road_work[cell] / ROAD_TURNS
            return
        # Finished, clear of grass, worked land and plants. Did it join shelters no road joined before? So it did if
        # the shelters beside the whole road now outnumber those beside any one road it joined, or beside it alone.
        seen: set[tuple[int, int]] = set()
        before = 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near = ((agent.x + dx) % self.width, agent.y + dy)
                if near in self.roads and near not in seen:
                    before = max(before, len(self._road_shelters(near, seen)))
        del self.road_work[cell]
        self.roads.add(cell)
        agent.carried_stone -= ROAD_STONES
        self.grass.pop(cell, None)
        self.arable.discard(cell)
        self.fertilized.discard(cell)
        for plant in list(self._cells.get(cell, ())):
            if plant.species == "plant" and plant.alive:
                plant.health = 0
                self._die(plant, "cleared for a road", agent, "laying road")
        joined = len(self._road_shelters(cell, set()))
        alone = sum(((agent.x + dx) % self.width, agent.y + dy) in self.shelters for dy in (-1, 0, 1) for dx in (-1, 0, 1))
        agent.reward += 2 * inspiration
        agent.last_action = "finished a road"
        if joined >= 2 and joined > max(before, alone):
            agent.reward += ROAD_LINK_JOY * (0.5 + agent.feeling("curiosity"))
            agent.last_action = "joined shelters by road"

    def _road_shelters(self, start: tuple[int, int], seen: set[tuple[int, int]]) -> set[tuple[int, int]]:
        """The shelters beside the road joined to the one at start (diagonals too), each road square reached added to seen."""
        shelters: set[tuple[int, int]] = set()
        seen.add(start)
        open_ = [start]
        while open_:
            x, y = open_.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    near = ((x + dx) % self.width, y + dy)
                    if near in self.shelters:
                        shelters.add(near)
                    if near in self.roads and near not in seen:
                        seen.add(near)
                        open_.append(near)
        return shelters

    def _light_fire(self, agent: Bitzkey) -> None:
        """Struck from two stones it carries, which it keeps, or two sticks rubbed together: its club, kept, and a wood, spent."""
        if agent.carried_stone < FIRE_STONES:
            if not agent.has_tool(CLUB) or agent.carried_wood <= 0:  # what it had to light it with gone since it chose
                agent.last_action = "had nothing to light a fire with"
                return
            agent.carried_wood -= 1
        self.fires[(agent.x, agent.y)] = (self.turn + FIRE_TURNS, agent.identifier)
        agent.last_action = "lit a fire"
        agent.reward += FIRE_JOY
        self._deed_seen(agent, FIRE_DEED, None, "skill")

    def _feed_fire(self, agent: Bitzkey, fire: tuple[int, int]) -> None:
        if agent.carried_wood <= 0:  # a friend crafting beside it used it since it chose
            agent.last_action = "had nothing to feed the fire with"
            return
        agent.carried_wood -= 1
        until, lighter = self.fires[fire]
        self.fires[fire] = (until + FIRE_TURNS, lighter)
        agent.last_action = "fed a fire"
        agent.reward += FIRE_FEED_JOY
        self._deed_seen(agent, FIRE_DEED, None, "skill")  # keeping a fire is thought well of, as lighting one is

    def _share_hearths(self, plans: list) -> None:
        """Those beside a fire of their own or their herd's, together: each thinks the better of the others, a little each
        turn. As the C++ version's."""
        if SHARED_BOND <= 0:
            return
        hearths: dict[tuple[int, int], list[Bitzkey]] = {}
        for agent, _, _, situation in plans:
            fire = situation.get("fire")
            if fire is None or not agent.alive or agent.brain is None or abs(agent.x - fire[0]) + abs(agent.y - fire[1]) > HEARTH_REACH:
                continue
            if not self._fire_friendly(agent, fire):
                continue
            company = hearths.setdefault(fire, [])
            if len(company) < HEARTH_COMPANY:
                company.append(agent)
        for fire in sorted(hearths):  # by column, then row, as the C++ version's map
            for one in hearths[fire]:
                for other in hearths[fire]:
                    if one is not other:
                        self._note_deed(one, other, HEARTH_DEED, SHARED_BOND)

    def _bond_in_defence(self, defender: Bitzkey, assailant: Bitzkey) -> None:
        """The herd-mates it struck back for think the better of it, and it of them, having stood together; those who saw
        it, too."""
        for other in self._nearby(defender, 2):
            if other is defender or not other.alive or other.brain is None or other.assailant != assailant.identifier or not self._herd_mate(defender, other):
                continue
            self._note_deed(other, defender, DEFENCE_DEED)
            if SHARED_BOND > 0:
                self._note_deed(defender, other, DEFENCE_DEED, SHARED_BOND)
        self._deed_seen(defender, DEFENCE_DEED, assailant)

    def _food_to_cook(self, agent: Bitzkey, kill, flora, meat_pile, fruit_pile) -> str | None:
        """Raw food for its own gut to cook: what it carries, else, with room for it, a fresh kill, a meat pile, a
        bearing plant or a fruit pile beside it."""
        if agent.carried_meat > 0 or agent.carried_fruit > 0:
            return "carried"
        if agent.load >= agent.capacity:
            return None
        beside = lambda x, y: abs(x - agent.x) + abs(y - agent.y) <= 1
        if MEAT_PORTION * agent.digestion > 0:
            if kill is not None and beside(kill.x, kill.y) and self._fresh(kill) and kill.meat > 0 and kill.portions > 0:
                return "kill"
            if meat_pile and beside(*meat_pile) and self.meat_piles.get(meat_pile, 0) > 0:
                return "meat_pile"
        if FRUIT_PORTION * agent.browsing > 0:
            if flora is not None and flora.alive and beside(flora.x, flora.y) and self.fruit_left(flora) > 0:
                return "plant"
            if fruit_pile and beside(*fruit_pile) and self.fruit_piles.get(fruit_pile, 0) > 0:
                return "fruit_pile"
        return None

    def _cook_at_hand(self, agent: Bitzkey, situation: dict) -> None:
        """That, taken up raw and cooked on the fire beside it."""
        source = self._food_to_cook(agent, situation["kill"], situation["flora"], situation["meat_pile"], situation["fruit_pile"])
        if source is None:  # gone since it chose
            agent.last_action = "had nothing to cook"
            return
        if source == "kill":
            corpse = situation["kill"]
            corpse.meat -= corpse.meat / corpse.portions
            self._eat_portion(corpse)
            agent.carried_meat += 1
        elif source == "meat_pile":
            self._add_to_pile(self.meat_piles, situation["meat_pile"], -1)
            agent.carried_meat += 1
        elif source == "plant":  # picked, the plant unhurt
            plant = situation["flora"]
            plant.fruit = self.fruit_left(plant) - 1
            plant.picked_by = agent.identifier
            self._tend(plant.x, plant.y)
            agent.reward += HARVEST_JOY
            agent.carried_fruit += 1
        elif source == "fruit_pile":
            self._add_to_pile(self.fruit_piles, situation["fruit_pile"], -1)
            agent.carried_fruit += 1
        self._cook(agent, situation["fire"])

    def _cook(self, agent: Bitzkey, fire: tuple[int, int] | None = None) -> None:
        """What it carries, raw, carried on cooked."""
        if agent.carried_meat <= 0 and agent.carried_fruit <= 0:
            agent.last_action = "had nothing to cook"
            return
        if agent.carried_meat > 0:
            agent.carried_meat -= 1
            agent.cooked_meat += 1
        else:
            agent.carried_fruit -= 1
            agent.cooked_fruit += 1
        if fire is not None:
            self.cooked_on[fire] = self.turn
        agent.reward += COOK_JOY * (0.5 + agent.cooked_known)
        agent.last_action = "cooked"

    def _take_cooked(self, agent: Bitzkey, pile: tuple[int, int], meat: bool) -> None:
        """A cooked portion, carried off."""
        piles = self.cooked_meat_piles if meat else self.cooked_fruit_piles
        self._move_toward(agent, *pile)
        if abs(pile[0] - agent.x) + abs(pile[1] - agent.y) > 1 or piles.get(pile, 0) <= 0:
            agent.last_action = "sought a pile"
            return
        self._add_to_pile(piles, pile, -1)
        if meat:
            agent.cooked_meat += 1
        else:
            agent.cooked_fruit += 1
        agent.last_action = "took cooked food"

    def _drop_gear(self, cell: tuple[int, int], kind: str, uses: int) -> None:
        self.gear_piles[kind][cell] = self.gear_piles[kind].get(cell, 0) + 1
        self.gear_wear[(*cell, kind)] = self.gear_wear.get((*cell, kind), 0) + uses

    def _discover(self, agent: Bitzkey) -> None:
        """Perhaps, a craft whose materials it has at hand."""
        if agent.crafts == (1 << len(CRAFTS)) - 1:
            return  # nothing left to find
        near = self._nearby(agent, 1)
        holds = [self._has_set(agent, craft, near) for craft in range(len(CRAFTS))]
        holds[5] = holds[5] and agent.has_tool(STONE_AXE)
        holds[6] = holds[6] and (agent.has_tool(BONE_AXE) or agent.has_tool(STONE_AXE))
        for craft, held in enumerate(holds):
            if held and not agent.crafts >> craft & 1 and self.random.random() < DISCOVERY_CHANCE * agent.intelligence * (2 if agent.species == "omnivore" else 1):
                agent.crafts |= 1 << craft
                agent.reward += DISCOVERY_JOY * (0.5 + agent.feeling("curiosity"))
                self._experience(agent, "discovery")

    @staticmethod
    def _ready_sets(agent: Bitzkey) -> int:
        """Each recipe it knows whose materials it holds; a shelter's worth of stone or wood with a tool, and a road
        section's stones with a stone axe, once it knows shelters or roads: a bit for each, as the C++ version."""
        holds = (agent.carried_bone > 0, agent.carried_bone > 0, agent.carried_wood > 0, agent.carried_wood > 0,
                 agent.carried_stone > 0 and agent.carried_bone + agent.carried_wood > 0,
                 agent.has_tool(STONE_AXE) and agent.carried_wood >= BOW_WOOD and agent.any_hide,
                 agent.carried_stone >= WAGON_STONE and agent.carried_wood >= WAGON_WOOD and (agent.has_tool(BONE_AXE) or agent.has_tool(STONE_AXE)))
        sets = sum(1 << craft for craft, held in enumerate(holds) if held and agent.crafts >> craft & 1)
        if agent.shelter_known > 0 and agent.any_tool and agent.carried_stone + agent.carried_wood >= SHELTER_UNITS:
            sets |= 1 << len(CRAFTS)
        if agent.road_known > 0 and agent.has_tool(STONE_AXE) and agent.carried_stone >= ROAD_STONES:
            sets |= 1 << (len(CRAFTS) + 1)
        return sets

    @staticmethod
    def _ready_worth(agent: Bitzkey, sets: int) -> float:
        """The joy of those sets, by their parts: a bow is a kept stone axe, two wood and a hide."""
        parts = sum(part for craft, part in enumerate((1, 1, 1, 1, 2, 4, 6)) if sets >> craft & 1)  # a wagon: an axe and five
        if sets >> len(CRAFTS) & 1:
            parts += SHELTER_UNITS
        if sets >> (len(CRAFTS) + 1) & 1:
            parts += 1 + ROAD_STONES
        return READY_JOY * parts * (0.5 + 0.75 * agent.feeling("patience") + 0.25 * agent.intelligence)

    @staticmethod
    def _answered(listener: Bitzkey, caller: Bitzkey, mine: float, theirs: float) -> None:
        """What it did touched the caller it heard: the call is answered, well or ill; and if well for both, each is
        glad of it, whatever the call meant, as only they know."""
        if theirs == 0:
            return
        listener.answer_to = -1
        if mine <= 0 or theirs <= 0 or COMMUNICATION_JOY <= 0:
            return
        listener.reward += COMMUNICATION_JOY * mine
        caller.reward += COMMUNICATION_JOY * theirs
        caller.call_pleasure += COMMUNICATION_JOY * theirs  # its call's own

    @staticmethod
    def _donned(agent: Bitzkey, had_weapon: bool, had_armour: bool) -> None:
        """Glad of a weapon or armour it lacked."""
        if not had_weapon and agent.wielding:
            agent.reward += DON_JOY * TOOL_JOY
        if not had_armour and agent.wearing:
            agent.reward += DON_JOY * ARMOUR_JOY

    def _at_hand(self, agent: Bitzkey, craft: int, near: list[Bitzkey]) -> list[int]:
        """Its pack, the work on its square if of this craft, piles about and friends' packs: [stone, bone, wood, hide]."""
        parts = [agent.carried_stone, agent.carried_bone, agent.carried_wood, int(agent.any_hide)]
        work = self.works.get((agent.x, agent.y))
        if work and work[0] == craft:
            parts = [have + held for have, held in zip(parts, work[1:5])]
        for dx, dy in AT_HAND:
            cell = ((agent.x + dx) % self.width, agent.y + dy)
            parts[0] += self.stone_piles.get(cell, 0)
            parts[1] += self.bone_piles.get(cell, 0)
            parts[2] += self.wood_piles.get(cell, 0)
        for other in self._helpers(agent, near):
            parts[0] += other.carried_stone
            parts[1] += other.carried_bone
            parts[2] += other.carried_wood
        return parts

    def _helpers(self, agent: Bitzkey, near: list[Bitzkey]) -> list[Bitzkey]:
        return [other for other in near if other is not agent and other.alive and other.species != "plant" and self._is_friend(agent, other)]

    def _has_set(self, agent: Bitzkey, craft: int, near: list[Bitzkey]) -> bool:
        parts = self._at_hand(agent, craft, near)
        if craft == 4 and parts[1] + parts[2] < 1:
            return False
        return all(have >= need for have, need in zip(parts, CRAFT_NEEDS[craft]))

    def _can_finish(self, agent: Bitzkey, action: str) -> bool:
        """A bow or wagon, with the tool and the set at hand."""
        if action == "make_bow":
            if not agent.has_tool(STONE_AXE) or agent.bow:
                return False
        elif not (agent.has_tool(BONE_AXE) or agent.has_tool(STONE_AXE)) or agent.wagon >= 0 or self.sea(agent.x, agent.y):
            return False
        return self._has_set(agent, CRAFTS.index(action), self._nearby(agent, 1))

    def _can_add(self, agent: Bitzkey, craft: int) -> bool:
        """Carries a part the work on its square still lacks."""
        if self.sea(agent.x, agent.y):
            return False
        work = self.works.get((agent.x, agent.y))
        if work and work[0] != craft:
            return False  # another thing begun here
        held = work[1:5] if work else [0, 0, 0, 0]
        need = CRAFT_NEEDS[craft]
        return ((agent.carried_stone > 0 and need[0] > held[0]) or (agent.carried_wood > 0 and need[2] > held[2])
                or (bool(agent.spare_hides) and need[3] > held[3]))

    def _add_to_work(self, agent: Bitzkey, action: str) -> None:
        craft = CRAFTS.index(action)
        work = self.works.get((agent.x, agent.y))
        if not work or work[0] != craft:
            work = self.works[(agent.x, agent.y)] = [craft, 0, 0, 0, 0, 0]
        work[5] = self.turn
        need = CRAFT_NEEDS[craft]
        stone = min(max(need[0] - work[1], 0), agent.carried_stone)
        wood = min(max(need[2] - work[3], 0), agent.carried_wood)
        agent.carried_stone -= stone
        work[1] += stone
        agent.carried_wood -= wood
        work[3] += wood
        added = stone + wood
        if work[4] < need[3] and agent.spare_hides:  # the poorest it carries, never the one it wears
            agent.spare_hides.remove(min(agent.spare_hides, key=lambda hide: (hide[0], hide[1])))
            work[4] += 1
            added += 1
        agent.reward += BUILD_THRILL * agent.feeling("curiosity") * added / sum(need)
        agent.last_action = "worked on a craft"

    def _use_parts(self, agent: Bitzkey, craft: int, exactly: tuple[int, int, int, int] | None = None) -> None:
        """Spent from its pack, the work, piles about, then friends' packs; friends who gave share in it."""
        near = self._nearby(agent, 1)
        need = list(exactly if exactly else CRAFT_NEEDS[craft])
        if craft == 4 and not exactly:
            need[1 if self._at_hand(agent, craft, near)[1] > 0 else 2] = 1
        total = sum(need)
        work = self.works.get((agent.x, agent.y))
        if work and work[0] != craft:
            work = None
        helpers = {id(other): [other, 0] for other in self._helpers(agent, near)}
        for index, (material, piles) in enumerate((("stone", self.stone_piles), ("bone", self.bone_piles), ("wood", self.wood_piles))):
            wanted = need[index]
            taken = min(wanted, getattr(agent, "carried_" + material))
            setattr(agent, "carried_" + material, getattr(agent, "carried_" + material) - taken)
            wanted -= taken
            if work:
                taken = min(wanted, work[index + 1])
                work[index + 1] -= taken
                wanted -= taken
            for dx, dy in AT_HAND:
                cell = ((agent.x + dx) % self.width, agent.y + dy)
                taken = min(wanted, piles.get(cell, 0))
                if taken > 0:
                    self._add_to_pile(piles, cell, -taken)
                wanted -= taken
            for entry in helpers.values():
                taken = min(wanted, getattr(entry[0], "carried_" + material))
                setattr(entry[0], "carried_" + material, getattr(entry[0], "carried_" + material) - taken)
                entry[1] += taken
                wanted -= taken
        if need[3]:  # the poorest hide it carries, else the one it wears, else the work's
            if agent.spare_hides:
                agent.spare_hides.remove(min(agent.spare_hides, key=lambda hide: (hide[0], hide[1])))
            elif agent.hide:
                agent.hide, agent.hide_armour = 0, 0.0
            elif work:
                work[4] -= 1
        if work and sum(work[1:5]) <= 0:
            del self.works[(agent.x, agent.y)]  # finished
        for helper, gave in helpers.values():
            if gave <= 0:
                continue
            helper.reward += SHARE_JOY * self._generosity(helper) * gave / total
            if craft >= 0 and helper.crafts >> craft & 1:  # a hand in the making, a try at it
                helper.craft_tries[craft] = min(CRAFT_TRIES, helper.craft_tries[craft] + 1)

    def _speak_beside(self, agent: Bitzkey, other: Bitzkey) -> bool:
        """Up to the other, no nearer than beside it, and its call this turn said to that one alone, just loud enough:
        heard by that one only, and only if it got beside it. As the C++ version's."""
        away = abs(other.x - agent.x) + abs(other.y - agent.y)
        if away > 1:
            self._move_toward(agent, other.x, other.y, min(agent.steps, away - 1))
        agent.address_turn = self.turn
        near = abs(other.x - agent.x) + abs(other.y - agent.y) <= 1
        agent.address_to = other.identifier if other.alive and near else -1
        return agent.address_to >= 0

    def _craft_arrows(self, agent: Bitzkey, archer: Bitzkey) -> None:
        """A wood at hand made into arrows for the archer's bow."""
        if not archer.bow or self._at_hand(agent, -1, self._nearby(agent, 1))[2] <= 0:  # the bow or the wood gone since it chose
            agent.last_action = "had nothing to craft"
            return
        bow = CRAFTS.index("make_bow")
        self._use_parts(agent, -1, (0, 0, 1, 0))
        archer.bow_uses = BOW_USES
        agent.craft_tries[bow] = min(CRAFT_TRIES, agent.craft_tries[bow] + 1)  # a step toward mastering the bow
        agent.reward += CRAFT_JOY * (0.5 + agent.feeling("curiosity"))
        if archer is not agent:
            self._note_deed(archer, agent, 1.0, 1.0, "plain", True)  # a gift, a kindness
        agent.last_action = "crafted arrows"
        self._deed_seen(agent, CRAFT_DEED, None, "skill", bow, "craft")

    def _rot_works(self) -> None:
        """Work left SITE_TURNS untouched falls apart, its stone, bone and wood in piles where it was."""
        for cell in [cell for cell, work in self.works.items() if self.turn - work[5] >= SITE_TURNS]:
            _, stone, bone, wood, _, _ = self.works.pop(cell)
            self._add_to_pile(self.stone_piles, cell, stone)
            self._add_to_pile(self.bone_piles, cell, bone)
            self._add_to_pile(self.wood_piles, cell, wood)

    def _make_gear(self, agent: Bitzkey, action: str) -> None:
        if action in ("make_bow", "make_wagon") and not self._can_finish(agent, action):
            self._add_to_work(agent, action)
            return
        craft = CRAFTS.index(action)
        agent.craft_tries[craft] += 1
        tries = agent.craft_tries[craft]
        if tries < CRAFT_TRIES and self.random.random() >= tries / CRAFT_TRIES * (0.25 + 0.75 * agent.intelligence):
            agent.reward += CRAFT_THRILL * agent.feeling("curiosity")
            agent.last_action = "tried to craft"
            return
        agent.craft_tries[craft] = CRAFT_TRIES  # it has it now
        had_weapon, had_armour = agent.wielding, agent.wearing
        self._use_parts(agent, craft)
        if action == "make_bone_axe":
            agent.spare_tools.append([BONE_AXE, 0])  # to hand if the best (see _arrange)
        elif action == "make_club":
            agent.spare_tools.append([CLUB, 0])
        elif action == "make_bone_armour":
            agent.armour_worn, agent.armour_uses = BONE_ARMOUR, 0
        elif action == "make_wood_armour":
            agent.armour_worn, agent.armour_uses = WOOD_ARMOUR, 0
        elif action == "make_bow":  # two wood and a hide, with the stone axe it keeps
            agent.bow, agent.bow_uses = True, BOW_USES
        elif action == "make_wagon":  # two stones and three wood, with an axe it keeps; left where it stands, for any to hitch
            self.wagons.append([agent.x, agent.y, -1, [0] * 7])
            self.parked.setdefault((agent.x, agent.y), []).append(len(self.wagons) - 1)
        else:  # a stone axe, of a stone and a bone, or wood if there is no bone at hand
            agent.spare_tools.append([STONE_AXE, 0])
        self._arrange(agent)
        agent.reward += CRAFT_JOY * (0.5 if action in ("make_bone_armour", "make_wood_armour") else 1.0) * (0.5 + agent.feeling("curiosity"))
        self._donned(agent, had_weapon, had_armour)
        self._deed_seen(agent, CRAFT_DEED, None, "skill", craft, "craft")
        agent.last_action = "made gear"

    def _take_gear(self, agent: Bitzkey, pile: tuple[int, int], kind: str) -> None:
        self._move_toward(agent, *pile)
        piles = self.gear_piles[kind]
        if abs(pile[0] - agent.x) + abs(pile[1] - agent.y) > 1 or piles.get(pile, 0) <= 0:
            agent.last_action = "sought a pile"
            return
        wear = self.gear_wear.get((*pile, kind), 0)
        uses = wear // piles[pile]  # its share of the pile's wear
        self.gear_wear[(*pile, kind)] = wear - uses
        piles[pile] -= 1
        if not piles[pile]:
            del piles[pile]
        had_weapon, had_armour = agent.wielding, agent.wearing
        if kind == "bow":
            agent.bow, agent.bow_uses = True, max(0, BOW_USES - uses)  # empty, perhaps, awaiting arrows
        elif kind in GEAR_KINDS[:3]:
            agent.spare_tools.append([GEAR_KINDS.index(kind) + 1, uses])  # to hand if the best (see _arrange)
        else:
            agent.armour_worn, agent.armour_uses = GEAR_KINDS.index(kind) - 2, uses
        self._arrange(agent)
        self._donned(agent, had_weapon, had_armour)
        agent.last_action = "took gear"

    @staticmethod
    def _lesson_for(tutor: Bitzkey, pupil: Bitzkey, turn: int) -> int:
        """What the tutor has worth teaching the pupil: a recipe it lacks, archery (len(CRAFTS)), a recipe not mastered; -1 none."""
        if pupil.species != tutor.species or pupil.brain is None:
            return -1
        if pupil.tutored_turn >= 0 and turn - pupil.tutored_turn < DAY_LENGTH:
            return -1  # a lesson a day at most
        mastered = [tutor.crafts >> craft & 1 and tutor.craft_tries[craft] >= CRAFT_TRIES for craft in range(len(CRAFTS))]
        for craft in range(len(CRAFTS)):
            if mastered[craft] and not pupil.crafts >> craft & 1:
                return craft
        if tutor.archery > pupil.archery + ARCHERY_WORTH_TEACHING:
            return len(CRAFTS)
        for craft in range(len(CRAFTS)):
            if mastered[craft] and pupil.craft_tries[craft] < CRAFT_TRIES:
                return craft
        return -1

    @staticmethod
    def shown_values(teller: Bitzkey) -> list[float]:
        return [teller.value(kind) for kind in range(VALUE_KINDS)]

    @staticmethod
    def teach_values(learner: Bitzkey, shown: list[float], trust: float) -> None:
        """The learner's taught values moved toward making its own the teller's (see VALUE_TEACH)."""
        if VALUE_TEACH <= 0 or trust <= 0:
            return
        rate = min(1.0, VALUE_TEACH * trust * learner.value(TEACHABLE_VALUE))
        if rate <= 0:
            return
        for kind in range(VALUE_KINDS):
            if learner.values[kind] <= 0:
                continue
            target = max(-1.0, min(VALUE_MAX, shown[kind] / learner.values[kind] - 1.0))
            learner.taught[kind] += rate * (target - learner.taught[kind])
        learner.value_lessons += 1

    def inherit_values(self, child: Bitzkey, mother: Bitzkey, father: Bitzkey | None) -> None:
        """Its parents' mean, each moved by up to VALUE_MUTATION either way; VALUE_INHERIT of its mother's taught."""
        for kind in range(VALUE_KINDS):
            base = (mother.values[kind] + father.values[kind]) / 2.0 if father is not None else mother.values[kind]
            step = VALUE_MUTATION * (2.0 * whim(child.identifier ^ (0x7A10 + kind), self.turn) - 1.0)
            child.values[kind] = max(0.0, min(VALUE_MAX, base + step))
            child.taught[kind] = min(1.0, max(0.0, VALUE_INHERIT)) * mother.taught[kind]

    def _tutor(self, tutor: Bitzkey, pupil: Bitzkey, lesson: int) -> None:
        """One lesson, as the C++ version's, for the hunger of a call."""
        if pupil is None or not pupil.alive or abs(pupil.x - tutor.x) + abs(pupil.y - tutor.y) > 1 or lesson < 0:
            tutor.last_action = "lost its pupil"
            return
        tutor.hunger = min(100.0, tutor.hunger + TUTOR_COST)
        pupil.tutored_turn = self.turn
        self.teach_values(pupil, self.shown_values(tutor), 1.0 if self._family(pupil, tutor) else min(1.0, max(0.0, self._regard_for(pupil, tutor))))
        if CONCEPTS_SIZE > 0 and (self._family(pupil, tutor) or self._regard_for(pupil, tutor) > 0):  # see CONCEPTS_SIZE
            word = self.concept_word(tutor, self.top_value_concept(tutor))
            if word is not None:
                self.take_concept(pupil, word, LEXICON_FAMILY if self._family(pupil, tutor) else self._regard_for(pupil, tutor), heard_voice(pupil, tutor))
        if lesson == len(CRAFTS):
            pupil.archery += TUTOR_PRACTICE * ARCHERY_LEARNING * (1 - pupil.archery)  # worth part of a shot
        else:
            pupil.crafts |= 1 << lesson  # known now, if it was not
            if self.random.random() < TUTOR_PRACTICE:  # perhaps a try nearer mastery
                pupil.craft_tries[lesson] = min(CRAFT_TRIES, pupil.craft_tries[lesson] + 1)
        tutor.last_action = "tutored"
        tutor.reward += TUTOR_JOY * (0.5 + tutor.feeling("empathy")) + self._help_felt(tutor, self._regard_for(tutor, pupil))
        self._note_deed(pupil, tutor, TEACHING_DEED, 0.5, "skill")  # half a teaching's goodwill
        self._deed_seen(tutor, 0.5 * TEACHING_DEED, pupil, "skill")

    @staticmethod
    def _hit_chance(archer: Bitzkey, away: int) -> float:
        steady = (archer.feeling("patience") + archer.feeling("intellect") + 1 - archer.feeling("fear")) / 3
        aimed = ARCHERY_LEAST + (1 - ARCHERY_LEAST) * (0.4 * steady + 0.6 * archer.archery)
        return aimed * (1 - 0.5 * min(1.0, away / max(1, archer.sight)))  # half as likely at the edge of sight

    def _shoot(self, archer: Bitzkey, target: Bitzkey, practice: bool) -> None:
        """A shot with its bow, as the C++ version's: at a plant for practice, or at prey or a foe in sight."""
        away = abs(target.x - archer.x) + abs(target.y - archer.y)
        if archer.bow_uses <= 0 or not target.alive or away > archer.sight:
            archer.last_action = "lost sight of its mark"
            return
        archer.bow_uses -= 1  # an arrow, and the bow the worse for it
        self._gear_seen(archer, BOW_DESIRE)  # a bow drawn, seen
        hit = (practice or not self._safe_inside(target)) and self.random.random() < self._hit_chance(archer, away)
        archer.archery += ARCHERY_LEARNING * (1 - archer.archery)  # every shot teaches
        if not hit:
            archer.last_action = "missed in practice" if practice else "shot and missed"
            return
        archer.reward += ARCHERY_JOY * (0.5 + archer.archery)
        self._deed_seen(archer, ARCHERY_REGARD, None, "skill")  # all who see it think it the more skilled, and the better of it
        for other in self._nearby(archer, archer.sight):  # and those of its kind who see it learn a little of how
            if (other is archer or not other.alive or not self._same_kind(other, archer) or self._is_foe(other, archer)
                    or abs(other.x - archer.x) + abs(other.y - archer.y) > other.sight):
                continue
            other.archery += WATCH_LEARNING * ARCHERY_LEARNING * (1 - other.archery)
        if practice:
            archer.last_action = "hit the mark in practice"
            return
        damage = self._damage(archer, target) / self._gear_force(archer) * STONE_FORCE * self._land_guard(target, archer)  # as hard as a carried stone
        self._wear_armour(target)
        if target.wearing:
            self._gear_seen(target, ARMOUR_DESIRE)
        target.health -= damage
        archer.reward += self._harm_felt(archer, self._regard_for(archer, target))
        archer.last_action = "shot and hit"
        self._experience(archer, "hit")
        killed = not target.alive
        archer.reward -= EMPATHY_PAIN * (2 if killed else 1) * archer.feeling("empathy") * (1.0 if self._same_kind(archer, target) else OTHER_KIND)
        if killed:
            self._experience(archer, "kill")
            self._die(target, "killed", archer, "shooting")
        else:
            target.last_action = "wounded"
            self._struck(target, archer)
            self._experience(target, "wounded")

    @staticmethod
    def _armed(animal: Bitzkey) -> float:
        """Its natural weapons as a share of their full range: a predator's count PREDATOR_WEAPONS times over,
        an omnivore's three quarters and a grazer's half as many times."""
        share = {"predator": 1.0, "omnivore": 0.75, "grazer": 0.5}.get(animal.species)
        return animal.physique("weapons") * (PREDATOR_WEAPONS * share if share else 1.0)

    def _attack(self, agent: Bitzkey, victim: Bitzkey, activity: str = "attacking") -> None:
        """A blow, struck hunting or attacking (`activity`), but none lands on an animal at rest in a shelter. The intolerant enjoy fighting other species most; the empathetic feel their
        victim's pain, and so does any empathetic animal watching, most for its own kind. A small animal may slip away."""
        if self._safe_inside(victim):
            agent.last_action = "missed"
            return
        if victim.species != "plant" and SMALL_HIDING > 0 and int(victim.body["size"]) < TRAIT_MAX:
            smallness = 1 - victim.physique("size")
            if self.random.random() < SMALL_HIDING * smallness * smallness:
                agent.last_action = "missed"
                self._exhausted(agent)
                return
        if (victim.species != "plant" and victim.gazer == agent.identifier and victim.gazed_at and victim.gazer_turn >= self.turn - 1
                and GAZE_WARNING > 0 and self.random.random() < GAZE_WARNING):  # forewarned by its gaze (see GAZE_SENSE)
            agent.last_action = "missed"
            self._exhausted(agent)
            return
        empathy = agent.feeling("empathy")
        joy = FIGHT_JOY * agent.feeling("aggression") * (1 - 0.6 * empathy) * (1 - 0.75 * agent.feeling("tolerance"))
        damage = self._damage(agent, victim)
        self._gear_pays(agent, victim, damage)
        self._gear_witnessed(agent, victim)
        self._wear_weapon(agent)
        self._wear_armour(victim)
        mates = min(PACK_MATES, sum(1 for other in self._nearby(victim, 1) if other is not agent and self._herd_mate(agent, other)))
        if mates:
            damage *= 1 + PACK_BONUS * mates * agent.herd_instinct * self._land_herd(agent)  # hunting as a pack, the more so in its own land
            agent.reward += JOINED_HUNT_JOY * (0.5 + agent.herd_instinct)  # and glad of it
        damage *= self._land_guard(victim, agent)  # and harder to bring down in its own land
        victim.health -= damage
        eats = agent.species != "grazer"  # a grazer strikes, but makes no meal of it
        if eats:
            agent.nourish(5, meat=True)
        agent.hunger += STRIKE_EFFORT * damage / agent.stomach  # the harder the blow, the more it costs
        agent.reward += joy + self._harm_felt(agent, self._regard_for(agent, victim))
        agent.last_action = "attacked"
        self._experience(agent, "hit")
        killed = not victim.alive
        if victim.species != "plant":  # a vendetta's harm: its grudge follows the joy of it (see VENDETTA)
            for enemy in agent.enemies:
                if enemy[0] != victim.identifier:
                    continue
                enemy[1] += min(1.0, max(0.0, VENDETTA_RATE)) * (self._harm_felt(agent, self._regard_for(agent, victim)) - enemy[1])
                if killed and not enemy[6]:
                    enemy[6] = True
                    agent.vendettas_settled += 1
            if not killed:
                self._record_enemy(victim, agent.identifier, ENEMY_STRUCK)
            else:  # its kin and its own group who saw it killed hold the killer an enemy
                for other in self._nearby(victim, MAX_SIGHT):
                    if (not other.alive or other.brain is None or other.identifier == agent.identifier
                            or abs(other.x - victim.x) + abs(other.y - victim.y) > other.sight):
                        continue
                    if self._family(other, victim):
                        self._record_enemy(other, agent.identifier, ENEMY_KIN_KILLED)
                    elif other.species == victim.species and other.realm >= 0 and other.realm == victim.realm:
                        self._record_enemy(other, agent.identifier, ENEMY_GROUP_KILLED)
        if not killed:
            victim.last_action = "wounded"
            self._struck(victim, agent)
            self._experience(victim, "wounded")
            if not any(other.species == victim.species for other in self._nearby(victim, 2)):
                self._experience(victim, "wounded_alone")
        else:
            meal = KILL_MEAL + KILL_MEAL_FOR_SIZE * victim.physique("size") if eats else 0.0
            if eats:
                agent.nourish(meal, meat=True)
            agent.reward += 2 * joy
            self._witness(agent, meal / agent.stomach / 100)  # its pack sees it succeed: the fullness it gained
            if (self._rival_weight(agent, victim) > 0 or self._is_foe(agent, victim)) and _wanting(agent):  # one fewer rival, in want
                agent.reward += RIVAL_KILL_JOY * agent.rivalry * (1 - 0.5 * agent.feeling("tolerance")) * agent.value(GLORY_VALUE)
            self._experience(agent, "kill")
        pain = EMPATHY_PAIN * (2 if killed else 1)
        agent.reward -= pain * empathy * (1.0 if self._same_kind(agent, victim) else OTHER_KIND)
        for witness in self._nearby(victim, 2):
            if witness is not agent and witness.brain is not None:
                kinship = 1.0 if witness.species == victim.species else OTHER_KIND
                witness.reward -= pain * witness.feeling("empathy") * kinship
        if killed:
            self._die(victim, "killed", agent, activity)

        sting = ((0.0 if victim.species == "omnivore"  # an omnivore's weapons are for fighting, not spines
                  else 4.5 * self._armed(victim) * self._defence_share(victim) * (1 - 0.6 * agent.toughness))
                 * (PREDATOR_STING if agent.species == "predator" else 1.0))  # a predator takes spines half as hard
        stung = max(0.0, sting)
        if sting > 0:
            agent.health -= sting
            self._experience(agent, "stung")
            if not agent.alive:
                self._die(agent, "killed", victim, "spines")  # its victim's spines
        self._exhausted(agent)
        if agent.species == "predator" and agent.alive and damage > stung:  # a blow that went its way
            agent.reward += ATTACK_JOY

    def _exhausted(self, agent: Bitzkey) -> None:
        """A blow's effort, or a long way gone, can leave an animal starved: it dies there, rather than
        lingering as a body whose death was never recorded."""
        if not agent.alive and agent.died_turn is None:
            self._die(agent, "exhausted")

    def _defend(self, agent: Bitzkey, assailant: Bitzkey, for_herd: bool = False) -> None:
        """Strike back at the animal that just struck it, or a herd-mate alongside it, or, for a
        plant, browsed it, with the usual force of might and weapons against the assailant's
        toughness. The blow costs effort like any other, and feeds the defender nothing, but it
        can kill, and a struck assailant must check its own morale. Defending its herd pleases a
        herd animal."""
        damage = self._damage(agent, assailant, defending=True) * self._land_guard(assailant, agent)  # less, at one in its own land
        self._gear_pays(agent, assailant, damage)
        self._gear_witnessed(agent, assailant)
        self._wear_weapon(agent)
        self._wear_armour(assailant)
        assailant.health -= damage
        agent.hunger += STRIKE_EFFORT * damage / agent.stomach
        self._experience(assailant, "stung")
        if agent.species != "plant":
            agent.reward += (FIGHT_JOY * agent.feeling("aggression") * (1 - 0.6 * agent.feeling("empathy"))
                             * (1 - 0.75 * agent.feeling("tolerance")))  # as attacking is
            if for_herd:
                agent.reward += HERD_DEFEND_JOY * agent.herd_instinct
                self._bond_in_defence(agent, assailant)
            agent.last_action = "defended"
            self._experience(agent, "defended")
        if not assailant.alive:
            self._die(assailant, "killed", agent, "defending")
        elif assailant.species != "plant":
            self._struck(assailant, agent)
        self._exhausted(agent)

    def _struck(self, victim: Bitzkey, striker: Bitzkey) -> None:
        """A struck animal may strike back on its next turn, unless it fails a morale check
        against its current fear, more likely the more hurt it is and less among its herd, and so
        must flee instead. Its herd-mates close by are alarmed, and those alongside the striker may
        defend it."""
        victim.assailant = striker.identifier
        victim.struck_turn = self.turn
        self._note_deed(victim, striker, BLOW_DEED, 1.0, "harm")
        self._deed_seen(striker, BLOW_DEED, victim, "harm")
        victim.danger_memory = (victim.x, victim.y, self.turn)
        herd_near = 0
        for other in self._nearby(victim, 2):
            if other is striker or other.brain is None:
                continue
            herd_near += self._herd_mate(victim, other)
            if self._herd_mate(other, victim) or self._follows(other, victim):  # its herd, and its followers
                other.alarm = striker.identifier
                # beside the striker, or the blow came from afar, as an arrow does: the herd may answer it
                if abs(other.x - striker.x) + abs(other.y - striker.y) <= 1 or abs(victim.x - striker.x) + abs(victim.y - striker.y) > 1:
                    other.herd_assailant = striker.identifier
        unhurt, dying = PANIC
        hurt = 1 - max(0.0, victim.health) / victim.max_health
        steadied = max(0.0, 1 - HERD_SAFETY * victim.herd_instinct * self._land_herd(victim) * min(3, herd_near) / 3)
        # Its land and its wars steady it, or not: in its own land, even a born coward may stand.
        nerved = self._nerve(victim, striker)
        coward = (victim.species == "omnivore" and COWARDLY_OMNIVORES
                  and (nerved >= 1 or self.random.random() < nerved))  # an omnivore struck always breaks
        chance = max(victim.fearfulness * (unhurt + (dying - unhurt) * hurt) * steadied,
                     CARRION_COWARDICE * victim.scavenger) * nerved  # and a carrion-eater, the more so the more it is one
        if coward or self.random.random() < chance:
            victim.panicked = True
            self._experience(victim, "panicked")

    def _primal_fear(self, agent: Bitzkey, hunter: Bitzkey | None) -> bool:
        """Whether an animal is in primal fear this turn. With no hunter in sight it is calm again. Facing
        one stronger than itself, it may be overcome, more likely the more lopsided the fight; a predator a
        third as often. Once overcome, it stays so while a hunter is in sight."""
        if hunter is None or agent.species == "plant":
            agent.primal_fear = False
            return False
        if not agent.primal_fear:
            disparity = self.disparity(agent, hunter)
            if disparity > 0:
                chance = (PRIMAL_FEAR * disparity * (PRIMAL_FEAR_PREDATORS if agent.species == "predator" else 1.0)
                          * agent.unafraid * self._nerve(agent, hunter))
                if self.random.random() < chance:
                    agent.primal_fear = True
                    self._experience(agent, "panicked")
        return agent.primal_fear

    @classmethod
    def disparity(cls, agent: Bitzkey, opponent: Bitzkey) -> float:
        """How much stronger an opponent is, 0 (no stronger) to 1 (overwhelmingly): weighing the share of
        each other's health one blow takes, with every trait that counts in a fight."""
        mine = cls._looming_damage(agent, opponent) / max(1.0, cls._looming_health(opponent))
        theirs = cls._looming_damage(opponent, agent) / max(1.0, cls._looming_health(agent))
        return 0.0 if theirs <= mine else 1 - mine / theirs

    @staticmethod
    def _looming(animal: Bitzkey) -> tuple[float, float]:
        """Its size and strength, as shares of their full range, as they count in sizing up a fight: a
        predator's PREDATOR_LOOMS steps more of each (past the full range, for the largest and strongest)."""
        more = PREDATOR_LOOMS / TRAIT_MAX if animal.species == "predator" else 0.0
        return animal.physique("size") + more, animal.physique("strength") + more

    @classmethod
    def _looming_damage(cls, attacker: Bitzkey, defender: Bitzkey) -> float:
        """One blow, as _damage, with each side's size and strength as they count in sizing up a fight."""
        size, strength = cls._looming(attacker)
        defender_size, _ = cls._looming(defender)
        might = (1 - SIZE_IN_MIGHT) * strength + SIZE_IN_MIGHT * size
        toughness = (1 - SIZE_IN_MIGHT) * defender.physique("armour") + SIZE_IN_MIGHT * defender_size
        return STRIKE_FORCE * (2 + 9 * might) * (1 + 0.75 * cls._armed(attacker)) * (1 - 0.6 * toughness)

    @classmethod
    def _looming_health(cls, animal: Bitzkey) -> float:
        """Its health, as it counts in sizing up a fight: as large a share of the larger health a larger
        body has."""
        size, _ = cls._looming(animal)
        return animal.health * (60.0 + 90 * size) / animal.max_health

    def _breed(self, first: Bitzkey, second: Bitzkey) -> None:
        """Fertile parents breed cheaply and often. The parent that chose to breed conceives a
        litter, LITTER_RANGE young (bigger for a high litter trait and small bodies, smaller where
        animals crowd around or, for a grazer, plants are few in its home band, and no more than the energy they give can start on NEWBORN_FOOD each), and carries it for its gestation before giving birth. The young
        share the energy both parents give up now. Animals only choose to breed when both can
        afford it, but a parent can only give what it has left. Each child inherits a mix of its
        parents' brains, and starts its temperament at the average of its parents' current
        temperaments, which its dot then shows."""
        self._note_deed(first, second, MATING_DEED)
        self._note_deed(second, first, MATING_DEED)
        first.matings += 1
        second.matings += 1
        for caller, comer in ((first, second), (second, first)) if WISHED_MATING_JOY > 0 else ():  # wished into it
            if comer.breed_wish_from == caller.identifier and comer.breed_wish_turn >= 0 and self.turn - comer.breed_wish_turn <= WOO_WINDOW:
                caller.wished_mating_turn = comer.wished_came_turn = self.turn
        for caller, comer in ((first, second), (second, first)) if WOO_JOY > 0 else ():  # wooed (see WOO_JOY)
            if (caller.woo_call_turn < 0 or self.turn - caller.woo_call_turn > WOO_WINDOW or comer.woo_to != caller.identifier
                    or comer.woo_move_turn < caller.woo_call_turn or self.turn - comer.woo_move_turn > WOO_WINDOW):
                continue
            caller.wooed_turn = self.turn
            caller.wooed_call = ((caller.habits[-1][0].copy(), list(caller.habits[-1][1]))
                                 if caller.voiced_turn == caller.woo_call_turn and caller.habits else None)
            if caller.wooed_call is not None and 0 <= caller.wooed_call[1][0] < 5:
                caller.woo_calls[caller.wooed_call[1][0]] += 1
            caller.wooed_count += 1
            caller.wooed_far_total += comer.woo_far
            comer.came_turn = self.turn
            comer.came_count += 1
            comer.woo_to = -1
            break
        litter = litter_size([(parent.trait("litter"), parent.trait("size")) for parent in (first, second)])
        if BRAIN_LITTER > 0:  # bigger-brained parents have smaller litters, by their mean inborn intellect
            bright = (first.inborn["intellect"] + second.inborn["intellect"]) / (2.0 * TRAIT_MAX)
            litter = max(1, int(litter * (1 - BRAIN_LITTER * bright) + 0.5))
        if CROWDING_LIMIT:
            litter = max(1, int(litter * (1 - self._crowding(first, second, own_kind=True) / CROWDING_LIMIT) + 0.5))  # its own kind
        needed = self._food_needed(first)
        if needed:  # litters follow food only while food limits breeding
            litter = max(1, int(litter * min(1.0, self._food_supply(first) / (2 * needed)) + 0.5))
        # A grazer's litters follow the plants in its home band, a predator's the prey, an omnivore's both, half each.
        litter = max(1, int(litter * self._home_fed(first) + 0.5))
        if NEWBORN_FOOD:  # only as many young as the parents could feed, rather than many born starving
            # What the parents could give, BREEDING_COST_MOST of each stomach (or what each has left), whatever they
            # pay: neither a fertile parent's cheap breeding nor a hunter's halved cost shrinks its litters.
            could_give = sum(min(BREEDING_COST_MOST, max(0.0, 100 - parent.hunger)) * parent.stomach for parent in (first, second))
            stomach = (first.stomach + second.stomach) / 2
            litter = max(1, min(litter, int(could_give / (NEWBORN_FOOD * stomach))))
        litter = max(1, min(litter, self._room()))
        # Each parent pays its breeding cost, and at least its half of what its young need, NEWBORN_FOOD of a stomach
        # each, so a large litter costs what it is worth rather than being born starving.
        costs = [max(parent.breeding_cost, litter * NEWBORN_FOOD / 2) for parent in (first, second)]
        # Energy in absolute terms: a share of each parent's stomach, refilled in the young's.
        given = sum(min(cost, max(0.0, 100 - parent.hunger)) * parent.stomach
                    for cost, parent in zip(costs, (first, second)))
        generation = max(first.generation, second.generation) + 1
        for _ in range(litter):
            # The child's mind starts at the average of its parents' current minds, mutated, and
            # its dot is written from that mind, so experience is inherited and shows. Its brain,
            # a mix of its parents', is as deep and wide as its own inborn intellect makes it.
            mind = inherit_mind(first.mind, second.mind, self.random, self.mind_mutation)
            dna = evolved(first.dna, cross(first.dna, second.dna, self.random, mind, body_chance=self.body_mutation,
                                           terrain_mutation=self.has_sea))
            if "predator" in (first.species, second.species):
                dna = predator_dna(dna)  # a predator's young are predators, whatever crossing over or a mutation made
            brain = Brain.inherit(first.brain, second.brain, self.random, *brain_shape(dna))
            if decode_body(dna)["species"] == "predator" and first.species != "predator":
                # Born a predator of other parents: what they learnt of eating and uprooting it brings to
                # hunting and feasting.
                for learnt, now in ((EAT, HUNT), (UPROOT, FEAST)):
                    brain.output_weights[now] = brain.output_weights[learnt].copy()
                    brain.output_biases[now] = brain.output_biases[learnt]
            first.womb.append((dna, mind, brain, given / litter, generation, second.identifier))
        carried = gestation(first.trait("size"))  # a grazer's the shorter, by GRAZER_GESTATION
        brain_carry = 1 + BRAIN_GESTATION * first.inborn["intellect"] / TRAIT_MAX  # a bigger brain is carried longer
        first.due_turn = self.turn + max(1, int(brain_carry * (carried * GRAZER_GESTATION if first.species == "grazer" else carried) + 0.5))
        for parent, partner, cost in zip((first, second), (second, first), costs, strict=True):
            parent.hunger += cost
            rest = PREDATOR_BREED_COOLDOWN if parent.species == "predator" else BREED_COOLDOWN
            parent.cooldown = round((60 - 45 * parent.physique("fertility")) * rest
                                    * (AMPHIBIOUS_COOLDOWN if parent.terrain == "amphibious" else 1.0))
            parent.children += litter
            parent.stamina = max(0.0, parent.stamina - parent.fatigue(BREED_FATIGUE))
            parent.reward += mating_joy(parent, BREED_JOY * (1 + LEADER_ALLURE * partner.rank_factor if partner.leader else 1.0))
            if not parent.alive:
                self._die(parent, "bred to death")
            else:
                self._experience(parent, "bred_into_hunger" if parent.hunger >= 75 else "bred")

    # Space

    def _index_bands(self) -> None:
        """The climate bands: the band each row lies in, and for each home temperature and row, the
        home band nearest: of the bands whose usual temperature is nearest home, the one nearest the
        row, the upper on a tie."""
        bands = self._zones()
        self._band_of_row = [band for band, rows in enumerate(bands) for _ in rows]
        temperatures = [zone_temperature(rows[0], self.height) for rows in bands]
        self._home_band = []
        for home in range(len(TEMPERATURES)):
            nearest = min(abs(temperature - home) for temperature in temperatures)
            homes = [band for band, temperature in enumerate(temperatures) if abs(temperature - home) == nearest]
            self._home_band.append([min(homes, key=lambda band: (max(0, bands[band][0] - y, y - bands[band][-1]), band))
                                    for y in range(self.height)])

    def _index_cells(self) -> None:
        held: dict[int, list[float]] = {}  # how well each is regarded by the living who know it
        for one in self.agents:
            if one.alive:
                for known in one.known:
                    entry = held.setdefault(known.identifier, [0.0, 0])
                    entry[0] += known.regard
                    entry[1] += 1
        for one in self.agents:
            entry = held.get(one.identifier)
            one.regarded = entry[0] / entry[1] if entry else 0.0
        drives: dict[str, list[list[float]]] = {}  # each species' cuts for envy, taking and giving, at those levels of its living, ranked
        for one in self.agents:
            if one.alive and one.species != "plant":
                these = drives.setdefault(one.species, [[], [], []])
                these[0].append(self._envy_drive(one))
                these[1].append(self._take_drive(one))
                these[2].append(self._give_drive(one))
        cut = lambda values, level: sorted(values)[int(max(0.0, min(1.0, level)) * (len(values) - 1))]
        self._cuts = {kind: (cut(these[0], ENVY_LEVEL), cut(these[1], TAKE_LEVEL), cut(these[2], GIVE_LEVEL)) for kind, these in drives.items()}
        self._any_piles = bool(self.meat_piles or self.fruit_piles or self.stone_piles or self.bone_piles or self.wood_piles
                               or any(self.gear_piles.values()) or self.cooked_meat_piles or self.cooked_fruit_piles)
        self._cells = {}
        self._carrion = {}
        self._kills = {}
        if len(self._band_of_row) != self.height:
            self._index_bands()
        plants = [0] * (self._band_of_row[-1] + 1 if self._band_of_row else 0)
        grazers, prey, predators = [0] * len(plants), [0] * len(plants), [0] * len(plants)
        omnivores, omnivore_prey = [0] * len(plants), [0] * len(plants)
        for agent in self.agents:
            agent.wet = self.sea(agent.x, agent.y)
            if agent.alive:
                self._cells.setdefault((agent.x, agent.y), []).append(agent)
                if agent.species == "plant":
                    plants[self._band_of_row[agent.y]] += 1
                else:
                    if agent.species == "grazer":
                        grazers[self._home_band[agent.climate[0]][agent.y]] += 1
                    elif agent.species == "predator":
                        predators[self._home_band[agent.climate[0]][agent.y]] += 1
                    else:
                        omnivores[self._home_band[agent.climate[0]][agent.y]] += 1
                    if agent.species in ("grazer", "omnivore"):  # what predators live on
                        prey[self._band_of_row[agent.y]] += 1
                    if agent.species in ("grazer", "predator"):  # what omnivores hunt
                        omnivore_prey[self._band_of_row[agent.y]] += 1
            elif self._fresh(agent):
                if agent.species != "plant":
                    self._kills.setdefault((agent.x, agent.y), []).append(agent)
            elif agent.meat > 0:
                self._carrion.setdefault((agent.x, agent.y), []).append(agent)
        self._band_plants, self._band_grazers = plants, grazers
        self._band_grass = [0.0] * len(plants)  # each band's standing grass, in tufts
        for (_, y), tufts in self.grass.items():
            if 0 <= y < self.height:
                self._band_grass[self._band_of_row[y]] += tufts
        self._band_prey, self._band_predators = prey, predators
        self._band_omnivores, self._band_omnivore_prey = omnivores, omnivore_prey
        self._living = Counter(agent.species for agent in self.agents if agent.alive)
        for agent in self.agents:  # in want of food enough to breed (see HOSTILITY_IN_WANT)
            agent.in_want = agent.alive and agent.species != "plant" and not self._well_fed(agent)
        shares = {species: scarcity_share(count, species) for species, count in self._living.items()}
        glut = max(0.0, (self._living["predator"] - PREDATOR_GLUT) / PREDATOR_GLUT) if PREDATOR_GLUT > 0 else 0.0
        famine_line = 2 * RARE_PREY / 100 * self._living["predator"]  # and prey dying out: from twice the rare line, other kinds by it, its own by none
        prey = sum(self._living[species] for species in HUNTERS_PREY["predator"])
        if famine_line > 0:
            glut = max(glut, min(2.0, 2 * (famine_line - prey) / famine_line))
        for agent in self.agents:  # a scarce species breeds more cheaply; a glut of predators turns them on one another
            if agent.alive and agent.species != "plant":
                agent.population = self._living[agent.species]
                agent.cost_share = shares[agent.species]
                if agent.species == "predator":
                    agent.glut = glut
        for agent in self.agents:  # a predator's infant is guarded while a grown one of its kind is close by
            if agent.alive and agent.species == "predator":
                agent.guarded = agent.infant and any(
                    other.species == "predator" and not other.infant and self._same_kind(agent, other)
                    for other in self._nearby(agent, NURSING_REACH))

    def _home_plants(self, grazer: Bitzkey) -> float:
        """The plants in a grazer's home band, its grass counted as plants, per grazer at home there, itself among
        them; none before the cells are first indexed."""
        if not self._band_plants:
            return 0.0
        band = self._home_band[grazer.climate[0]][grazer.y]
        return self._band_plant_food(band, "grazer") / max(1, self._band_grazers[band])

    def _band_plant_food(self, band: int, species: str) -> float:
        """A band's plants, and its grass as plants: the share of the standing grass a grazer counts on
        (STANDING_GRASS), as well as this species digests it (GRAZING), in a plant's meals (PLANT_MEALS)."""
        grass = self._band_grass[band] if band < len(self._band_grass) else 0.0
        return self._band_plants[band] + GRAZING[species] * STANDING_GRASS * grass / PLANT_MEALS

    def _home_prey(self, predator: Bitzkey) -> float:
        """The prey in a predator's home band per predator at home there, itself among them; none before the
        cells are first indexed."""
        if not self._band_prey:
            return 0.0
        band = self._home_band[predator.climate[0]][predator.y]
        return self._band_prey[band] / max(1, self._band_predators[band])

    def _homeward(self, agent: Bitzkey, y: int, discomfort: float) -> bool:
        """Whether heading for row `y` leads no further from the animal's home temperature than where it stands
        (`discomfort` steps from it)."""
        return agent.climate_steps(self._climate[y]) <= discomfort

    def _may_breed(self, agent: Bitzkey, partner: Bitzkey) -> bool:
        """Whether an animal may breed with a partner, all but being close enough and finding a nursery: both
        ready, room in the world, not crowded by its own kind, food enough about it where that limits breeding,
        and, for a grazer, plants enough in its home band. A predator's prey at home shrinks its litters instead."""
        return (agent.can_breed and partner.can_breed and self._room() > 0
                and (not CROWDING_LIMIT or agent.generation == 0  # its own kind crowds it, but for a world's first
                     or self._crowding(agent, partner, own_kind=True) < CROWDING_LIMIT)
                and (not self._food_needed(agent) or self._food_supply(agent) >= self._food_needed(agent))
                and self._well_fed(agent) and not self._prey_rare(agent))

    def _well_fed(self, agent: Bitzkey) -> bool:
        """Whether its home band holds the food a mouth needs to breed: plants for a grazer, prey for a predator, both
        together, half each, for an omnivore."""
        return self._home_fed(agent) >= 1 / self._full_litter(agent)

    @staticmethod
    def _full_litter(agent: Bitzkey) -> float:
        """How many times the home food it needs to breed a full litter needs: PREDATOR_FULL_LITTER_FOOD for a
        predator, FULL_LITTER_FOOD for any other."""
        return PREDATOR_FULL_LITTER_FOOD if agent.species == "predator" else FULL_LITTER_FOOD

    def _prey_rare(self, agent: Bitzkey) -> bool:
        """Whether a hunter's prey species, all together, have grown so few (under RARE_PREY percent of its own
        species' numbers) that it spares them by not breeding."""
        prey = HUNTERS_PREY.get(agent.species)
        return prey is not None and sum(self._living[species] for species in prey) < RARE_PREY / 100 * agent.population

    def _home_food(self, agent: Bitzkey) -> float:
        """The food in its home band per mouth at home there: plants for a grazer, prey for a predator; 0 for
        an omnivore, which no home food limits."""
        if agent.species == "grazer":
            return self._home_plants(agent)
        return self._home_prey(agent) if agent.species == "predator" else 0.0

    @staticmethod
    def _home_food_needed(agent: Bitzkey) -> float:
        """The home food a mouth needs to breed: PLANTS_PER_GRAZER, PREY_PER_PREDATOR, or none."""
        return {"grazer": PLANTS_PER_GRAZER, "predator": PREY_PER_PREDATOR}.get(agent.species, 0.0)

    def _home_food_sense(self, agent: Bitzkey) -> float:
        """How well fed its home band is, as a sense: the share of a full litter it would feed."""
        return self._home_fed(agent)

    def _home_fed(self, agent: Bitzkey) -> float:
        """The share of a full litter an animal's home band feeds: 1 at twice the food a mouth needs to breed, or
        more, falling to 0 with none, and 1 where no home food limits it. A grazer's is its plants, a predator's its
        prey, and an omnivore's both, half each: half the share its plants would give a grazer, and half the share
        its prey (grazers and predators) would give a predator, each per omnivore at home there."""
        if agent.species == "omnivore":
            if not self._band_omnivores:
                return 0.0
            band = self._home_band[agent.climate[0]][agent.y]
            mouths = max(1, self._band_omnivores[band])
            return (0.5 * self._fed_share(self._band_plant_food(band, "omnivore") / mouths, PLANTS_PER_GRAZER)
                    + 0.5 * self._fed_share(self._band_omnivore_prey[band] / mouths, PREY_PER_PREDATOR))
        if agent.species == "plant":
            return 0.0
        return self._fed_share(self._home_food(agent), self._home_food_needed(agent), self._full_litter(agent))

    @staticmethod
    def _fed_share(food: float, needed: float, full: float | None = None) -> float:
        """The share of a full litter `food` a mouth feeds where `needed` is the least to breed: full at `full` times
        it (FULL_LITTER_FOOD unless given)."""
        return min(1.0, food / ((FULL_LITTER_FOOD if full is None else full) * needed)) if needed else 1.0

    def heat(self, agent: Bitzkey) -> bool:
        """Whether an animal is in heat now, where it stands (see HEAT_CLOSEST)."""
        if agent.species == "plant" or not 0 <= agent.y < self.height:
            return True
        # Turns until the next winter where it stands: of its hemisphere, or the nearer of the two on the equator.
        day = self.turn % YEAR_LENGTH
        until = None
        for quarter in (1, 3):
            if in_winter(agent.y, self.height, quarter):
                turns = (quarter * YEAR_LENGTH // 4 - day) % YEAR_LENGTH
                until = turns if until is None else min(until, turns)
        if until is None:  # no winter ever comes here
            return True
        end = HEAT_CLOSEST[agent.species] + HEAT_FORESIGHT * agent.feeling("patience")
        begin = min(end + HEAT_LENGTH[agent.species], 0.75)  # never through its own winter, a quarter of the year
        return end * YEAR_LENGTH < until <= begin * YEAR_LENGTH

    def find_agent(self, identifier: int) -> Bitzkey | None:
        """The Bitzkey of this identifier, living or dead, while the world still holds it: the agents stay in the
        order they were made, so it is found by halving."""
        at = bisect.bisect_left(self.agents, identifier, key=lambda agent: agent.identifier)
        return self.agents[at] if at < len(self.agents) and self.agents[at].identifier == identifier else None

    def _nearby(self, agent: Bitzkey, radius: int, sighted: bool = True) -> list[Bitzkey]:
        """Those within a radius of it that it sees, terrain aside (see LINE_OF_SIGHT); not `sighted`, all, as heard."""
        found = []
        cells, x, y = self._cells, agent.x, agent.y
        blocks = sighted and radius > 1 and self._sight_blocks(agent)
        for dx, dy in nearby_offsets(radius):
            here = cells.get((x + dx, y + dy), ())
            if here and blocks and not self._line_clear(x, y, dx, dy):
                continue
            for other in here:
                if other is not agent and other.alive:
                    found.append(other)
        return found

    def relief_at(self, x: int, y: int) -> int:
        return self.relief.get((x % self.width, y), 0) if self.relief else 0

    def _sight_blocks(self, agent: Bitzkey) -> bool:
        return LINE_OF_SIGHT > 0 and bool(self.relief) and self.relief.get((agent.x, agent.y)) != 1

    def _line_clear(self, fx: int, fy: int, dx: int, dy: int) -> bool:
        """Whether Bresenham's line from a square to the one (dx, dy) from it crosses no ridge or thicket, its ends aside."""
        ax, ay = abs(dx), abs(dy)
        if max(ax, ay) <= 1 or not self.relief:
            return True
        sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
        x = y = 0
        error = ax - ay
        relief, width = self.relief, self.width
        while True:
            doubled = 2 * error
            if doubled > -ay:
                error -= ay
                x += sx
            if doubled < ax:
                error += ax
                y += sy
            if x == dx and y == dy:
                return True
            if not 0 <= fy + y < self.height:
                return True
            if ((fx + x) % width, fy + y) in relief:
                return False

    def in_view(self, agent: Bitzkey, x: int, y: int) -> bool:
        """Whether terrain leaves that square in its view (how far it is aside)."""
        if not self._sight_blocks(agent):
            return True
        dx = x - agent.x
        if dx > self.width // 2:
            dx -= self.width
        elif dx < -(self.width // 2):
            dx += self.width
        return self._line_clear(agent.x, agent.y, dx, y - agent.y)

    def set_relief(self, x: int, y: int, kind: int) -> None:
        """One square's terrain, for tests and tools."""
        self.relief_grown = True
        if kind:
            self.relief[(x, y)] = kind
        else:
            self.relief.pop((x, y), None)

    def grow_relief(self) -> None:
        """Ridges, thickets and caves, once in a world's life, by an LCG of the map's size, as the C++ version draws them."""
        if self.relief_grown:
            return
        self.relief_grown = True
        self.relief = {}
        mask = 0xFFFFFFFFFFFFFFFF
        state = (self.width * 2000029 + self.height * 7 + 1) & mask

        def draw(below: int) -> int:
            nonlocal state
            state = (state * 6364136223846793005 + 1442695040888963407) & mask
            return (state >> 33) % max(1, below)

        land = sum(not self.sea(x, y) for y in range(self.height) for x in range(self.width))
        target = lambda percent: int(land * max(0.0, min(100.0, percent)) / 100)
        steps = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
        ridges_wanted, thickets_wanted = target(TERRAIN_RIDGES), target(TERRAIN_THICKETS)
        ridges, thickets, ridge_squares, tries = 0, 0, [], 0
        while ridges < ridges_wanted and tries < 100000:
            tries += 1
            x, y, heading = draw(self.width), draw(self.height), draw(8)
            length = 12 + draw(30)
            step = 0
            while step < length and ridges < ridges_wanted:
                if not 0 <= y < self.height or self.sea(x, y):
                    break
                if (x, y) not in self.relief:
                    self.relief[(x, y)] = 1
                    ridges += 1
                    ridge_squares.append((x, y))
                if draw(4) == 0:
                    heading = (heading + (1 if draw(2) else 7)) % 8
                x, y = (x + steps[heading][0]) % self.width, y + steps[heading][1]
                step += 1
        tries = 0
        while thickets < thickets_wanted and tries < 100000:
            tries += 1
            cx, cy, radius = draw(self.width), draw(self.height), 2 + draw(3)
            if self.sea(cx, cy):
                continue
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    x, y = (cx + dx) % self.width, cy + dy
                    if dx * dx + dy * dy > radius * radius - draw(radius + 1) or not 0 <= y < self.height or self.sea(x, y):
                        continue
                    if (x, y) in self.relief:
                        continue
                    self.relief[(x, y)] = 2
                    thickets += 1
        for square in ridge_squares:  # caves, shelters in all ways
            if draw(10000) < int(max(0.0, min(100.0, RIDGE_CAVES)) * 100):
                self.shelters.add(square)

    def cache_at(self, x: int, y: int, kind: str) -> int:
        cache = self.caches.get((x, y))
        return 0 if cache is None else cache["meat"] if kind == "meat" else cache["fruit"] if kind == "fruit" else 0

    def _cache_food(self, agent: Bitzkey) -> None:
        """Its raw food buried where it stands, hidden; it and any whose gaze was on it know the place (see CACHE_SPOIL).
        As the C++ version's cache_food."""
        if agent.carried_meat + agent.carried_fruit <= 0:
            agent.last_action = "had nothing to bury"
            return
        cache = self.caches.setdefault((agent.x, agent.y), {"meat": 0, "fruit": 0, "maker": -1, "turn": 0, "watched": False, "watchers": []})
        cache["meat"] += agent.carried_meat
        cache["fruit"] += agent.carried_fruit
        kind = "meat" if cache["meat"] >= cache["fruit"] else "fruit"
        agent.carried_meat = agent.carried_fruit = 0
        cache["turn"] = self.turn
        if cache["maker"] < 0:
            cache["maker"] = agent.identifier

        def know(knower: Bitzkey) -> None:
            if knower.told_follow[0] >= 0 and knower is not agent:
                return
            knower.told_place = (kind, agent.x, agent.y, self.turn + max(STASH_MEMORY, 1))
        know(agent)
        watched = False
        if GAZE_SENSE > 0 and GAZE_RANGE > 0:
            for other in self._nearby(agent, GAZE_RANGE):
                if other is agent or not other.alive or other.species == "plant" or not self._looks_at(other, agent):
                    continue
                watched = True
                if other.identifier not in cache["watchers"]:
                    cache["watchers"].append(other.identifier)
                know(other)
        cache["watched"] = cache["watched"] or watched
        agent.cache_watched = watched
        agent.last_action = "buried food, watched" if watched else "buried food"

    def dig_caches(self) -> None:
        """One standing on a store, not its maker as it buries, finds it: a pile now; one left too long is gone."""
        lasts = int(PILE_LASTS * CORPSE_TURNS / max(CACHE_SPOIL, 1e-9))
        for (x, y), cache in list(self.caches.items()):
            finder = None
            for other in [a for a in self.living if a.x == x and a.y == y]:
                if not other.alive or other.species == "plant" or (other.identifier == cache["maker"] and cache["turn"] == self.turn):
                    continue
                finder = other
                if other.identifier == cache["maker"]:
                    break
            if finder is not None:
                self._add_to_pile(self.meat_piles, (x, y), cache["meat"])
                self._add_to_pile(self.fruit_piles, (x, y), cache["fruit"])
                self._any_piles = True
                del self.caches[(x, y)]
            elif self.turn - cache["turn"] > lasts:
                del self.caches[(x, y)]

    def _startle_all(self) -> None:
        """A sudden snap near an animal, at the rule's chance, from a way of its own (see STARTLE_RATE)."""
        if STARTLE_RATE <= 0:
            return
        for agent in self.living:
            if agent.species == "plant" or whim(agent.identifier ^ 0x5A17, self.turn) >= STARTLE_RATE:
                continue
            angle = 2 * math.pi * whim(agent.identifier ^ 0xA11CE, self.turn)
            agent.startle_turn, agent.startle_east, agent.startle_south = self.turn, math.cos(angle), math.sin(angle)

    def _told_pile(self, agent: Bitzkey, kind: str) -> tuple[int, int] | None:
        """The told place of that kind (see TOLD_MEMORY), still lying."""
        told, x, y, until = agent.told_place
        if (TOLD_MEMORY <= 0 and STASH_MEMORY <= 0) or told != kind or until < self.turn or getattr(self, kind + "_piles").get((x, y), 0) + self.cache_at(x, y, kind) <= 0:
            return None
        return x, y

    def _tell_place(self, hearer: Bitzkey, pointer: Bitzkey, thing: int) -> None:
        kind = TOLD_PILES.get(OUTSIDE_SENSES[thing])
        if kind is None:
            return
        pile = self._nearest_pile(pointer, self._sight_now(pointer), getattr(self, kind + "_piles"))  # the one it sees
        if pile is None:
            return
        again = hearer.told_follow[0] >= 0 and hearer.told_place[1:3] == (pile[0], pile[1])
        if hearer.told_follow[0] >= 0 and not again:
            self._end_told(hearer, "replaced")
        hearer.told_place = (kind, pile[0], pile[1], self.turn + TOLD_MEMORY)
        self.windfall_tally["told"] += 1
        windfall = any(fall[0] == pile[0] and fall[1] == pile[1] for fall in self.windfalls)
        self.windfall_tally["told_of_windfalls"] += windfall
        if not again:
            steps = abs(hearer.x - pile[0]) + abs(hearer.y - pile[1])
            hearer.told_follow = (steps, steps, windfall)

    def _end_told(self, hearer: Bitzkey, why: str) -> None:
        tally = self.follow_tally
        start, closest, windfall = hearer.told_follow
        tally["ended"] += 1
        tally[why] += 1
        tally["from_steps"] += start
        tally["closest_steps"] += closest
        tally["came_nearer"] += closest < start
        if windfall:
            tally["windfall_ended"] += 1
            tally["windfall_arrived"] += why == "arrived"
            tally["windfall_came_nearer"] += closest < start
        hearer.told_follow = (-1, 0, False)

    def _settle_promises(self) -> None:
        """Words given (see PROMISE_TURNS): kept or broken, then judged by each who held one and sees the speaker."""
        if PROMISE_TURNS <= 0:
            return
        for speaker in self.agents:
            if speaker.promise_wish < 0 or speaker.promise_state != 0 or not speaker.alive:
                continue
            if (self.deeds_of(speaker, speaker) >> speaker.promise_wish) & 1:
                speaker.promise_state = 1
            elif self.turn - speaker.promise_turn >= PROMISE_TURNS:
                speaker.promise_state = 2
            else:
                continue
            kept = speaker.promise_state == 1
            speaker.word_kept += WORD_KEPT_RATE * ((1.0 if kept else 0.0) - speaker.word_kept)
            tally = self.promise_tally.setdefault(speaker.species, {"kept": 0, "broken": 0, "judged": 0})
            tally["kept" if kept else "broken"] += 1
        for hearer in self.agents:
            if hearer.heard_promise_from < 0:
                continue
            speaker = self.find_agent(hearer.heard_promise_from) if hearer.alive else None
            if speaker is None or not speaker.alive or speaker.promise_turn != hearer.heard_promise_turn:
                hearer.heard_promise_from = -1
                continue
            if speaker.promise_state == 0:
                continue
            if abs(hearer.x - speaker.x) + abs(hearer.y - speaker.y) <= hearer.sight:
                judge_speaker(hearer, speaker.identifier, speaker.promise_state == 1)
                self.promise_tally.setdefault(speaker.species, {"kept": 0, "broken": 0, "judged": 0})["judged"] += 1
            hearer.heard_promise_from = -1

    def _settle_told(self) -> None:
        """Each turn, how each told hearer has fared (measured only)."""
        if TOLD_MEMORY <= 0:
            return
        for hearer in self.agents:
            start, closest, windfall = hearer.told_follow
            if start < 0:
                continue
            if not hearer.alive:
                self._end_told(hearer, "died")
                continue
            kind, x, y, until = hearer.told_place
            steps = abs(hearer.x - x) + abs(hearer.y - y)
            hearer.told_follow = (start, min(closest, steps), windfall)
            if steps <= 1:
                self._end_told(hearer, "arrived")
            elif getattr(self, kind + "_piles").get((x, y), 0) + self.cache_at(x, y, kind) <= 0:
                self._end_told(hearer, "gone_first")
            elif until < self.turn:
                self._end_told(hearer, "lapsed")

    def _drop_windfall(self) -> None:
        """See WINDFALL_DAYS: drawn from the turn alone, as the C++ version does, so the world's own draws are untouched."""
        if WINDFALL_DAYS <= 0 or DAY_LENGTH <= 0:
            return
        mask = 0xFFFFFFFFFFFFFFFF
        state = ((self.turn * 0x9E3779B97F4A7C15) & mask) ^ (self.width * 1000003 + self.height)

        def next_draw() -> int:
            nonlocal state
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            return z ^ (z >> 31)

        if (next_draw() >> 11) / 9007199254740992.0 >= 1.0 / (WINDFALL_DAYS * DAY_LENGTH):
            return
        fruit = next_draw() % 2 == 0
        # Only deep in a thicket: a thicket square with the most of its eight neighbours ridge or thicket; of 64 drawn,
        # the one fewest animals see. With no thicket, none falls.
        deep, most = [], 0
        for y in range(self.height):
            for x in range(self.width):
                if self.sea(x, y) or self.relief_at(x, y) != 2:
                    continue
                around_it = sum(1 for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx or dy) and self.relief_at((x + dx) % self.width, y + dy))
                if around_it < most:
                    continue
                if around_it > most:
                    deep = []
                most = around_it
                deep.append((x, y))
        if not deep:
            return
        best, best_seen = None, 0
        for _ in range(64):
            x, y = deep[next_draw() % len(deep)]
            seen = 0
            for dx, dy in nearby_offsets(MAX_SIGHT):
                for other in self._cells.get(((x + dx) % self.width, y + dy), ()):
                    if other.alive and other.species != "plant" and abs(other.x - x) + abs(other.y - y) <= self._sight_now(other) and self.in_view(other, x, y):
                        seen += 1
            if best is None or seen < best_seen:
                best, best_seen = (x, y), seen
            if seen == 0:
                break
        if best is None:
            return
        kind = "fruit" if fruit else "meat"
        self._add_to_pile(getattr(self, kind + "_piles"), best, max(1, WINDFALL_FRUIT if fruit else WINDFALL_MEAT))
        self._any_piles = True
        self.windfalls.append([best[0], best[1], kind, self.turn, [], 0])
        self.windfall_tally["made"] += 1

    def _settle_windfalls(self) -> None:
        kept = []
        for fall in self.windfalls:
            if getattr(self, fall[2] + "_piles").get((fall[0], fall[1]), 0) > 0:
                kept.append(fall)
                continue
            tally = self.windfall_tally
            tally["gone"] += 1
            tally["found"] += bool(fall[4])
            tally["eaters"] += len(fall[4])
            tally["told_eaters"] += fall[5]
        self.windfalls = kept

    def _windfall_eaten(self, agent: Bitzkey, cell: tuple[int, int]) -> None:
        for fall in self.windfalls:
            if (fall[0], fall[1]) != cell:
                continue
            if agent.identifier not in fall[4]:
                fall[4].append(agent.identifier)
                told = agent.told_place
                fall[5] += told[3] >= self.turn and told[1] == cell[0] and told[2] == cell[1]
            return

    def _room(self) -> float:
        """How many more animals the population cap allows; unlimited without a cap."""
        return float("inf") if self.population_cap is None else self.population_cap - self._population

    def _crowding(self, agent: Bitzkey, partner: Bitzkey, own_kind: bool = False) -> int:
        """How many other animals, besides its partner, live within its sight; with `own_kind`,
        only those of its own kind."""
        return sum(other.species != "plant" and other is not partner and (not own_kind or self._same_kind(agent, other))
                   for other in self._nearby(agent, agent.sight))

    def _give_birth(self, mother: Bitzkey) -> None:
        """The young it carries are born in the squares nearest it with room for each, its own first and several
        to a square while there is room, as many as the population cap allows; the rest are lost. Each starts
        with its share of the energy its parents gave."""
        born = 0
        for dna, mind, brain, energy, generation, father in mother.womb:
            if born >= self._room():
                break
            space, terrain = 1 + int(decode_body(dna)["size"]), decode_terrain(dna)  # where it may live, of land or sea
            cell = next((cell for cell in self._squares_near(mother) if self.suits(terrain, cell) and self._room_in(cell) >= space), None)
            if cell is None:  # no room left near it
                continue
            child = self._add_agent(dna, *cell, brain=brain)
            child.mother, child.father = mother.identifier, father
            child.mind = mind
            self.inherit_words(child, mother)  # a share of each parent's words (see LEXICON_INHERIT)
            if WISH_WORDS > 0:  # and its mother's wish-words, half as sure (see WISH_WORDS)
                child.wish_word, child.wish_sure = list(mother.wish_word), [sure / 2 for sure in mother.wish_sure]
            father_now = self.find_agent(father) if father is not None and father >= 0 else None
            if father_now is not None:
                self.inherit_words(child, father_now)
            self.inherit_relief(child, mother, father_now)  # and what eased its parents' needs (see RELIEF_INHERIT)
            self.inherit_values(child, mother, father_now)  # and its parents' values (see VALUE_KINDS)
            self.name_at_birth(child, mother)  # and its mother names it (see NAMES_SIZE)
            if CUES:  # its mother's cry, or now and then another
                child.cry = cue_cry(mother)
                if whim(child.identifier ^ 0xC27, self.turn) < CRY_DRIFT:
                    child.cry = FIRST_CALL + min(CALL_COUNT - 1, int(whim(~child.identifier ^ 0xC27, self.turn) * CALL_COUNT))
            child.hunger = max(0.0, 100 - energy / child.stomach)
            child.generation = generation
            self._population += 1
            born += 1
        mother.womb, mother.due_turn = [], None

    def _squares_near(self, agent: Bitzkey) -> list[tuple[int, int]]:
        """Its own square, then those around it up to BIRTH_REACH away, nearest first, on the map."""
        cells = [(agent.x, agent.y)]
        for dx, dy in birth_offsets(BIRTH_REACH):
            if 0 <= agent.y + dy < self.height:  # not beyond the top or bottom of the map
                cells.append(((agent.x + dx) % self.width, agent.y + dy))
        return cells

    def _free_cells_near(self, agent: Bitzkey) -> list[tuple[int, int]]:
        """The squares around an animal, its own among them, up to BIRTH_REACH away and nearest first, with any
        room for young to be born."""
        return [cell for cell in self._squares_near(agent) if self._can_enter(agent, cell) and self._room_in(cell) > 0]

    def _room_in(self, cell: tuple[int, int], leaving: Bitzkey | None = None) -> int:
        """The spaces of a square that are free, as though `leaving` were not there."""
        return CELL_SPACE * (2 if cell in self.shelters else 1) - self.sites.get(cell, 0) - sum(other.space for other in self._cells.get(cell, ()) if other.alive and other is not leaving)

    def _spot_near(self, cell: tuple[int, int], space: int, terrain: str = "terrestrial") -> tuple[int, int] | None:
        """A square with room for a Bitzkey taking `space`, of a terrain it may be in: this one, or else the nearest
        within BIRTH_REACH; None if there is none."""
        x, y = cell[0] % self.width, self._within(cell[1])
        for dx, dy in ((0, 0), *birth_offsets(BIRTH_REACH)):
            spot = ((x + dx) % self.width, y + dy)
            if 0 <= y + dy < self.height and self.suits(terrain, spot) and self._room_in(spot) >= space:
                return (x + dx) % self.width, y + dy
        return None

    def tie_side(self, agent: Bitzkey) -> tuple[int, int]:
        """Which way an animal breaks ties between targets equally near, or flees one straight in line: east (1) or
        west (-1), south (1) or north (-1), turning with its number and the turn, so no way is favoured."""
        turns = agent.identifier + self.turn
        return -1 if turns & 1 else 1, -1 if turns & 2 else 1

    def _nearest_grass(self, agent: Bitzkey, sight: int) -> tuple[int, int] | None:
        """The nearest grass in sight, but none in a row further from its home temperature than here."""
        grass, climate, x, y = self.grass, self._climate, agent.x, agent.y
        worst = agent.climate_steps(climate[y])
        sx, sy = self.tie_side(agent)
        for dx, dy in SIGHT_WITHIN[sight]:
            cell = (x + sx * dx, y + sy * dy)
            if grass.get(cell, 0) > 0 and self._can_enter(agent, cell) and agent.climate_steps(climate[cell[1]]) <= worst and self.in_view(agent, *cell):
                return cell
        return None

    def _take_material(self, agent: Bitzkey, pile: tuple[int, int], material: str) -> None:
        """One from a pile, carried off."""
        self._move_toward(agent, *pile)
        piles = getattr(self, material + "_piles")
        if abs(pile[0] - agent.x) + abs(pile[1] - agent.y) > 1 or piles.get(pile, 0) <= 0:
            agent.last_action = "sought a pile"
            return
        self._add_to_pile(piles, pile, -1)
        setattr(agent, "carried_" + material, getattr(agent, "carried_" + material) + 1)
        agent.last_action = "took a material"

    def _dress(self, agent: Bitzkey, corpse: Bitzkey) -> None:
        """All that is left of a body made into bone, a pile where it lay."""
        self._move_toward(agent, corpse.x, corpse.y)
        if abs(corpse.x - agent.x) + abs(corpse.y - agent.y) > 1 or corpse.portions <= 0:
            agent.last_action = "sought a body"
            return
        self._add_to_pile(self.bone_piles, (corpse.x, corpse.y), 1 + corpse.trait("size"))
        corpse.meat = 0
        corpse.portions = 0
        agent.last_action = "dressed a body"

    def scatter_stones(self) -> None:
        """One world's only stones, on the land, by an LCG of the map's size, as the C++ version draws them."""
        if self.stones_scattered:
            return
        self.stones_scattered = True
        state = self.width * 1000003 + self.height

        def draw(below: int) -> int:
            nonlocal state
            state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
            return (state >> 33) % below

        for _ in range(self.width * self.height // STONE_SCATTER_PER):
            x, y = draw(self.width), draw(self.height)
            if not self.sea(x, y):
                self._add_to_pile(self.stone_piles, (x, y), 1)

    def _nearest_pile(self, agent: Bitzkey, sight: int, piles: dict[tuple[int, int], int]) -> tuple[int, int] | None:
        sx, sy = self.tie_side(agent)
        for dx, dy in SEEN_WITHIN[sight]:
            cell = (agent.x + sx * dx, agent.y + sy * dy)
            if piles.get(cell, 0) > 0 and self._can_enter(agent, cell) and self.in_view(agent, *cell):
                return cell
        return None

    def _warmth(self, agent: Bitzkey, y: int) -> float:
        """How much warmer than home a row feels, as a sense: 0.5 a step, from -1 (two or more steps
        too cold) to 1 (two or more too hot)."""
        return max(-2, min(2, agent.climate[0] - self._climate[y])) / 2

    def _nearest_carrion(self, agent: Bitzkey, sight: int) -> Bitzkey | None:
        if not self._carrion:
            return None
        carrion, x, y = self._carrion, agent.x, agent.y
        sx, sy = self.tie_side(agent)
        for dx, dy in SEEN_WITHIN[sight]:
            here = carrion.get((x + sx * dx, y + sy * dy), ())
            if here and not self.in_view(agent, x + sx * dx, y + sy * dy):
                continue
            for corpse in here:
                if corpse.meat > 0 and agent.can_be(corpse.wet):
                    return corpse
        return None

    def _nearest_kill(self, agent: Bitzkey, sight: int) -> Bitzkey | None:
        """The nearest fresh kill in sight of something it lives on."""
        if not self._kills:
            return None
        kills, x, y = self._kills, agent.x, agent.y
        sx, sy = self.tie_side(agent)
        for dx, dy in SEEN_WITHIN[sight]:
            here = kills.get((x + sx * dx, y + sy * dy), ())
            if here and not self.in_view(agent, x + sx * dx, y + sy * dy):
                continue
            for corpse in here:
                if self._feeds_on(agent, corpse) and agent.can_be(corpse.wet) and not self._spares(agent, corpse):
                    return corpse
        return None

    def _look_around(self, agent: Bitzkey, sight: int,
                     prey_sight: int | None = None) -> tuple[Bitzkey | None, Bitzkey | None, Bitzkey | None, Bitzkey | None]:
        """The nearest prey, hunter, willing mate and edible plant in sight, for the roles this
        animal can have; prey as far as `prey_sight`, when it sees prey further."""
        prey_sight = sight if prey_sight is None else prey_sight
        quarry = hunter = suitor = flora = None
        hunts = agent.species in ("omnivore", "predator")
        hunted = agent.species != "plant"
        browses = agent.species in ("grazer", "omnivore")
        courts = agent.can_breed and BLIND_BREEDING <= 0
        cells, x, y = self._cells, agent.x, agent.y
        blocks = self._sight_blocks(agent)
        sx, sy = self.tie_side(agent)
        for dx, dy in SEEN_WITHIN[max(sight, prey_sight)]:
            far = abs(dx) + abs(dy) > sight  # beyond its sight but for prey
            if ((quarry or not hunts) and (far or ((hunter or not hunted)
                                                   and (suitor or not courts) and (flora or not browses)))):
                break
            here = cells.get((x + sx * dx, y + sy * dy), ())
            if here and blocks and not self._line_clear(x, y, sx * dx, sy * dy):
                continue
            for other in here:
                if other is agent or not other.alive:
                    continue
                if quarry is None and self._preys_on(agent, other):
                    quarry = other
                elif far:
                    continue
                elif hunter is None and self._preys_on(other, agent):
                    hunter = other
                elif browses and flora is None and other.species == "plant" and self.fruit_left(other) > 0 and agent.can_be(other.wet):
                    flora = other
                elif courts and suitor is None and other.can_breed and self._compatible(agent, other):
                    suitor = other
        return quarry, hunter, suitor, flora

    @staticmethod
    def _pile_closeness(agent: Bitzkey, cell: tuple[int, int] | None, sight: int) -> float:
        """A pile's closeness, one told of beyond its sight (see TOLD_MEMORY) faint but above none."""
        if cell is None:
            return 0.0
        return Simulation._closeness(agent, cell, max(sight, abs(cell[0] - agent.x) + abs(cell[1] - agent.y)))

    @staticmethod
    def _closeness(agent: Bitzkey, cell: tuple[int, int] | None, sight: int) -> float:
        """1 at or next to the cell, falling toward 0 at the edge of sight; 0 when nothing is seen."""
        if cell is None:
            return 0.0
        return min(1.0, 1 - (abs(cell[0] - agent.x) + abs(cell[1] - agent.y) - 1) / sight)

    def _within(self, y: int) -> int:
        """A row kept on the map: the top and bottom edges are barriers, though east and west wrap
        round."""
        return max(0, min(self.height - 1, y))

    def _move(self, agent: Bitzkey, x: int, y: int) -> None:
        # Each cell left behind on the way, the shorter way round east or west; a move goes straight
        # or diagonally, so every cell on the way is a whole one.
        dx, dy = x - agent.x, y - agent.y
        if dx > self.width // 2:
            dx -= self.width
        elif dx < -(self.width // 2):
            dx += self.width
        cells = max(abs(dx), abs(dy))
        agent.trail.extend(((agent.x + dx * step // cells) % self.width, agent.y + dy * step // cells)
                           for step in range(cells))
        if RIDGE_CLIMB > 1 and self.relief:  # each ridge square stepped onto, a climb (see RIDGE_CLIMB)
            for step in range(1, cells + 1):
                if self.relief.get(((agent.x + dx * step // cells) % self.width, agent.y + dy * step // cells)) == 1:
                    agent.hunger += agent.burn * GO_EFFORT * (RIDGE_CLIMB - 1)
        self._cells[(agent.x, agent.y)].remove(agent)
        agent.x, agent.y = x, y
        agent.wet = self.sea(x, y)
        self._cells.setdefault((x, y), []).append(agent)

    def _step(self, agent: Bitzkey, x: int, y: int) -> bool:
        """A step into a square, if it has room for it; whether it took it."""
        if (x, y) != (agent.x, agent.y) and (not self._can_enter(agent, (x, y)) or self._room_in((x, y), agent) < agent.space):
            return False  # full, or sea (or land) it can't go into: it stops short
        self._move(agent, x, y)
        return True

    @staticmethod
    def _effort(agent: Bitzkey, cells: int) -> None:
        """Going further costs: GO_EFFORT of a turn's burn for each cell past the first, however it moves."""
        agent.hunger += agent.burn * GO_EFFORT * max(0, cells - 1)

    def _move_toward(self, agent: Bitzkey, x: int, y: int, steps: int | None = None) -> None:
        cells, taken, budget = 0, 0, agent.steps if steps is None else steps
        while taken < budget:
            taken += 1
            if agent.x != x:
                moved = self._step(agent, agent.x + (1 if x > agent.x else -1), agent.y)
            elif agent.y != y:
                moved = self._step(agent, agent.x, agent.y + (1 if y > agent.y else -1))
            else:
                break
            if not moved:
                break
            cells += 1
            taken += self.slowness(agent.x, agent.y) - 1  # see THICKET_SLOW, RIVER_SLOW
        self._effort(agent, cells)

    def _move_away(self, agent: Bitzkey, threat: Bitzkey) -> None:
        cells, taken = 0, 0
        side = self.tie_side(agent)  # straight in line with it, either way
        while taken < agent.steps:
            taken += 1
            dx = side[0] if agent.x == threat.x else 1 if agent.x > threat.x else -1
            dy = side[1] if agent.y == threat.y else 1 if agent.y > threat.y else -1
            if not self._step(agent, (agent.x + dx) % self.width, self._within(agent.y + dy)):
                break
            cells += 1
            taken += self.slowness(agent.x, agent.y) - 1  # see THICKET_SLOW, RIVER_SLOW
        self._effort(agent, cells)

    @staticmethod
    def _compatible(first: Bitzkey, second: Bitzkey) -> bool:
        """Two animals of one species that are each willing to breed with the other."""
        return (first.species != "plant" and first.species == second.species
                and Simulation._willing(first, second) and Simulation._willing(second, first))

    @staticmethod
    def _willing(agent: Bitzkey, other: Bitzkey) -> bool:
        """Whether an animal would breed with another, or count it among its herd: it shuns a partner
        whose ring or dot colour differs from its own by more than it accepts, which its tolerance widens,
        or whose social background differs by more than its kinship accepts."""
        tolerance = agent.feeling("tolerance")
        ring, dot, social = agent.looks_apart(other)
        accepted = KIND_DIFFERENCE if agent.species == "predator" else MATE_RING_DIFFERENCE  # a predator its kind
        return (ring <= accepted + (1 - accepted) * tolerance
                and dot <= MATE_DOT_DIFFERENCE + (1 - MATE_DOT_DIFFERENCE) * tolerance
                and social <= 1 - KINSHIP_SHUN * agent.feeling("kinship") * (1 - tolerance))

    @staticmethod
    def _same_kind(first: Bitzkey, second: Bitzkey) -> bool:
        """Of one kind: the same species, and, for predators, ring colours within KIND_DIFFERENCE."""
        return first.species == second.species and (
            first.species != "predator" or first.looks_apart(second)[0] <= KIND_DIFFERENCE)

    @staticmethod
    def cannibal_reluctance(predator: Bitzkey) -> float:
        """How hungry, as a share, a predator must be before it will hunt its own kind: the
        empathetic feel for them, the tolerant bear them, and the patient can wait for other prey."""
        return (predator.feeling("empathy") + predator.feeling("tolerance") + predator.feeling("patience")) / 3

    @staticmethod
    def _rival_weight(hunter: Bitzkey, other: Bitzkey) -> float:
        """How much another animal counts as a rival for a hunter's feeding ground: only its own
        species, predators for a predator and omnivores for an omnivore. Other species are prey."""
        return 1.0 if hunter.species in ("predator", "omnivore") and other.species == hunter.species else 0.0

    @staticmethod
    def _feeds_on(eater: Bitzkey, other: Bitzkey) -> bool:
        """Whether an animal counts another as a food source when judging whether to breed:
        predators live on grazers and omnivores, and omnivores on grazers. Other predators, of
        any kind, are rivals for that prey rather than a supply of food, though they may be hunted."""
        if eater.species == "predator":
            return other.species in ("grazer", "omnivore")
        return eater.species == "omnivore" and other.species == "grazer"

    @classmethod
    def _diet_share(cls, eater: Bitzkey, other: Bitzkey) -> float:
        """How much another animal counts as a mouth on an animal's food: fully for its own species
        (every predator, whatever its kind), by half for another species eating some of the same food."""
        if other.species == "plant" or cls._feeds_on(eater, other):
            return 0.0
        if other.species == eater.species:
            return 1.0
        grazers = ("grazer", "omnivore")
        if eater.species in grazers and other.species in grazers:
            return SHARED_DIET  # both eat grass and plants
        if eater.species == "omnivore" and other.species == "predator":
            return SHARED_DIET  # both hunt grazers
        return 0.0

    def _plant_yield(self, plant: Bitzkey) -> float:
        """The share of its food a plant gives: less out of its temperature."""
        return 1 - (1 - PLANT_CLIMATE_YIELD) * min(1.0, plant.climate_steps(self._climate[plant.y]))

    def _comfort_row(self, agent: Bitzkey, sight: int) -> tuple[int, int] | None:
        """The nearest cell straight up or down, within sight, where it would feel at home: north
        before south at the same distance."""
        for distance in range(1, sight + 1):
            for y in (agent.y - distance, agent.y + distance):
                if 0 <= y < self.height and agent.climate_steps(self._climate[y]) < 0.5:
                    return agent.x, y
        return None

    def _remembered(self, agent: Bitzkey, memory: tuple[int, int, int] | None) -> float:
        """How clearly it remembers a place: 1 the turn it happened, fading to nothing over MEMORY_TURNS
        times its memory; 0 when it has nothing to remember."""
        span = MEMORY_TURNS * agent.feeling("memory")
        if memory is None or span <= 0:
            return 0.0
        return max(0.0, 1 - (self.turn - memory[2]) / span)

    @staticmethod
    def _food_needed(agent: Bitzkey) -> float:
        """The meals a mouth an animal needs about it to breed: 0, none."""
        return PREDATOR_FOOD_NEEDED if agent.species == "predator" else FOOD_NEEDED

    def _food_supply(self, agent: Bitzkey) -> float:
        """The meals within FORAGE_RADIUS of an animal per mouth sharing them, itself included:
        grass and plants for those that graze, as well as they digest them, and prey for hunters.
        Grass is judged by what will grow back over GRASS_OUTLOOK turns where it grows now, and a
        share of what stands now, so a crowd can't breed on a stock it is about to eat."""
        food = 0.0
        if agent.grazing:
            grass, x, y = self.grass, agent.x, agent.y
            growth = self._growth
            cells = 0.0
            tufts = 0
            for dx, dy in nearby_offsets(FORAGE_RADIUS):
                if 0 <= x + dx < self.width and 0 <= y + dy < self.height and self._can_enter(agent, (x + dx, y + dy)):
                    cells += 1.0 if (x + dx, y + dy) in self._watered else growth[y + dy]
                    tufts += grass.get((x + dx, y + dy), 0)
            growing = self.width * self._grass_reach[-1] if self._grass_rows else 0.0
            regrowth = cells * self.grass_regrowth / growing * GRASS_OUTLOOK if growing else 0.0
            food += agent.grazing * (STANDING_GRASS * tufts + regrowth)
        mouths = 1.0
        for other in self._nearby(agent, FORAGE_RADIUS):
            if other.species == "plant":
                if agent.can_be(other.wet):
                    food += PLANT_MEALS * agent.browsing * self._plant_yield(other)
            elif self._feeds_on(agent, other):
                food += PREY_MEALS
            else:
                share = self._diet_share(agent, other)
                if agent.species in ("omnivore", "predator") and self._herd_mate(agent, other):
                    share *= PACK_MOUTHS  # a pack shares its kills
                mouths += share
        return food / mouths

    @staticmethod
    def _flee_range(agent: Bitzkey, herd_near: int) -> float:
        """How close a hunter must be before fleeing it is worthwhile: FLEE_RANGE, less among a
        herd keeping watch together."""
        return FLEE_RANGE * (1 - HERD_VIGILANCE * agent.herd_instinct * min(3, herd_near) / 3)

    def _witness(self, actor: Bitzkey, outcome: float) -> None:
        """The herd-mates within sight of an animal's success (an outcome above 0) or failure learn
        from it as if they had made its last choice themselves, feel it, and sense it for a while;
        how much they take it in is their empathy times their intellect."""
        if actor.last_senses is None:
            return
        for observer in self._nearby(actor, MAX_SIGHT):
            if (observer.brain is None or not self._society(observer, actor)
                    or abs(observer.x - actor.x) + abs(observer.y - actor.y) > observer.sight):
                continue
            heed = (observer.feeling("empathy") * observer.intelligence
                    * (1 + TRUST_HEED * (2 * observer.feeling("trust") - 1))  # the trusting take in more
                    * (1 + UNSURE_HEED * observer.unsure))  # and the unsure (see UNSURE_HEED)
            heft = FATAL_LESSON if outcome <= -DEATH_PENALTY else 1.0  # a death seen teaches hard
            self._witnessed.append((observer, actor.last_senses, actor.last_choice, outcome,
                                    LEARNING_RATE * heed * SOCIAL_LEARNING * heft * lesson_weight(actor.last_choice, outcome)))  # at the end
            observer.reward += SOCIAL_MOOD * heed * outcome
            if outcome > 0:
                observer.seen_success = 1.0
            else:
                observer.seen_failure = 1.0

    def _learn_witnessed(self) -> None:
        """Herd-mates learn from what they saw this turn, each brain in the order it saw it."""
        seen: dict[int, list[tuple]] = {}  # by brain, in the order it saw them
        brains: dict[int, Brain] = {}
        for observer, senses, choice, outcome, rate in self._witnessed:
            if observer.brain is not None:  # not since dead
                seen.setdefault(id(observer.brain), []).append((senses, choice, outcome, rate))
                brains[id(observer.brain)] = observer.brain
        self._witnessed = []
        groups: dict[tuple[int, int], list[int]] = {}
        for key, brain in brains.items():
            groups.setdefault((brain.depth, brain.width), []).append(key)
        for keys in groups.values():  # a batch of a shape: every brain's first lesson, then its second, and so on
            batch = BrainBatch([brains[key] for key in keys])
            lessons = [seen[key] for key in keys]
            for turn in range(max(map(len, lessons))):
                senses, actions = np.zeros((len(keys), len(SENSES))), np.zeros(len(keys), dtype=int)
                targets, rates = np.zeros(len(keys)), np.zeros(len(keys))
                for row, learnt in enumerate(lessons):
                    if turn < len(learnt):
                        senses[row], actions[row], targets[row], rates[row] = learnt[turn]
                batch.learn(senses, actions, targets, rates)
            batch.write_back()

    @staticmethod
    def _beside(agent: Bitzkey, other: Bitzkey) -> bool:
        """Whether two Bitzkeys are on the same cell or side by side, as sensing finds a mate, prey or
        a threat beside an animal."""
        return abs(agent.x - other.x) + abs(agent.y - other.y) <= 1

    def _society(self, observer: Bitzkey, actor: Bitzkey) -> bool:
        """Whether an animal counts another, alive or not, as one of its herd (or pack): as for
        _herd_mate."""
        return (observer is not actor and not solitary(observer.species) and observer.species == actor.species
                and (observer.species != "predator" or self._same_kind(observer, actor)) and self._willing(observer, actor))

    def _herd_mate(self, agent: Bitzkey, other: Bitzkey) -> bool:
        """Whether an animal counts another as one of its herd: its species, and its kind for a
        predator, alive, and close enough in looks for it to accept as a mate."""
        return (other is not agent and other.alive and (not solitary(agent.species) or agent.infant)  # a loner's infant herds
                and other.species == agent.species
                and (agent.species != "predator" or self._same_kind(agent, other)) and self._willing(agent, other))

    def _herd(self, agent: Bitzkey) -> tuple[bool, int, tuple[int, int] | None]:
        """Its herd: whether any herd-mate is within its sight, how many are within two
        cells, and the cell at the middle of those in range."""
        mates = [other for other in self._nearby(agent, agent.sight) if self._herd_mate(agent, other)]
        if not mates:
            return False, 0, None
        close = sum(abs(other.x - agent.x) + abs(other.y - agent.y) <= 2 for other in mates)
        middle = (round(sum(other.x for other in mates) / len(mates)), round(sum(other.y for other in mates) / len(mates)))
        return True, close, middle

    def _territory(self, hunter: Bitzkey) -> tuple[float, float]:
        """How overcrowded a hunter's territory, the cells within its sight, is, with all its rivals and with its own species
        alone: nothing up to the rivals it will tolerate, fewer the less empathetic it is, then
        rising over TERRITORY_RAMP more to its species' strength of territorial feeling. A predator's pack-mates
        count only PACK_RIVALRY each: its pack mentality overcomes rivalry."""
        (fewest, most), strength = TERRITORY[hunter.species]
        tolerated = fewest + (most - fewest) * hunter.feeling("empathy")
        rivals = own = 0.0
        for other in self._nearby(hunter, hunter.sight):
            pack = PACK_RIVALRY if hunter.species == "predator" and self._herd_mate(hunter, other) else 1.0
            rivals += max(self._rival_weight(hunter, other), 1.0 if other is not hunter and self._is_foe(hunter, other) else 0.0) * pack  # a foe, by nature a rival
            own += (other.species == hunter.species) * pack
        return tuple(strength * min(1.0, max(0.0, count - tolerated) / TERRITORY_RAMP) for count in (rivals, own))

    def _prey_switching(self, hunter: Bitzkey) -> tuple[bool, bool]:
        """Which prey a hunter goes after, grazers and omnivores. A predator always hunts both. An omnivore
        hunts grazers only while they make up at least SWITCH_SHARE of the food weighed within
        FORAGE_RADIUS, against plants, or while none of that food is near at all."""
        if hunter.species == "predator":
            return True, True  # grazers are always prey to a predator, and omnivores it would beat
        grazers = omnivores = plants = 0
        for other in self._nearby(hunter, FORAGE_RADIUS):
            grazers += other.species == "grazer"
            omnivores += other.species == "omnivore"
            plants += other.species == "plant"
        total = grazers + plants
        return (total == 0 or grazers / total >= SWITCH_SHARE), False

    def _other_food(self, omnivore: Bitzkey) -> int:
        """The food an omnivore has besides predators within FORAGE_RADIUS: grazers, plants and grassy cells."""
        food = sum(other.species in ("grazer", "plant") for other in self._nearby(omnivore, FORAGE_RADIUS))
        grass, x, y = self.grass, omnivore.x, omnivore.y
        return food + sum(grass.get((x + dx, y + dy), 0) > 0 and self._can_enter(omnivore, (x + dx, y + dy))
                          for dx, dy in nearby_offsets(FORAGE_RADIUS))

    @classmethod
    def would_win(cls, agent: Bitzkey, opponent: Bitzkey) -> bool:
        """Whether an animal's blows would bring the opponent down as fast as the opponent's would bring
        it down, each as it stands now."""
        return (cls._damage(agent, opponent) / max(1.0, opponent.health)
                >= cls._damage(opponent, agent) / max(1.0, agent.health))

    @staticmethod
    def within_reach(hunter: Bitzkey, other: Bitzkey) -> bool:
        """Whether a hunter could hunt or attack another, wherever they stand: it may go where the other is, sea or
        land, and the other is no flyer out of its reach, avian and not resting, while it is terrestrial or aquatic."""
        if not hunter.can_be(other.wet):
            return False
        grounded = hunter.terrain in ("terrestrial", "aquatic")
        return not (grounded and other.terrain == "avian" and other.species != "plant" and other.last_action != "rested")

    @classmethod
    def _is_prey(cls, hunter: Bitzkey, other: Bitzkey) -> bool:
        if other.guarded:  # a predator's infant, guarded by a grown one of its kind
            return False
        if not cls.within_reach(hunter, other):
            return False
        if hunter.species == "omnivore":
            # Grazers while they are common enough to switch to, and other omnivores only in an
            # overcrowded territory, once hungry past its reluctance as that rivalry wears it down.
            # Predators only when it would win, blow for blow.
            return ((other.species == "grazer" and hunter.hunts_grazers)
                    or (other.species == "predator" and hunter.hunts_predators and cls.would_win(hunter, other)) or (
                other.species == "omnivore" and hunter.own_rivalry > 0 and _wanting(hunter)
                and hunter.hunger / 100 > cls.cannibal_reluctance(hunter) * (1 - RIVALRY_WEAR * hunter.own_rivalry)))
        if hunter.species != "predator":
            return False
        if other.species == "grazer":
            return hunter.hunts_grazers
        if other.species == "omnivore":  # only one it would beat, blow for blow
            return hunter.hunts_omnivores and cls.would_win(hunter, other)
        if other.species != "predator":
            return False
        # Other kinds of predator only when hungry past its reluctance, which a territory overcrowded with predators
        # wears away, and so does a world glutted with them or running out of prey; its own kind only once that is
        # twice as bad.
        reluctance = cls.cannibal_reluctance(hunter) * (1 - RIVALRY_WEAR * (hunter.own_rivalry if _wanting(hunter) else 0.0))
        if cls._same_kind(hunter, other):
            own = min(1.0, max(0.0, hunter.glut - 1))
            return own > 0 and hunter.hunger / 100 > reluctance * (1 - own)
        return hunter.hunger / 100 > reluctance * (1 - min(1.0, hunter.glut))

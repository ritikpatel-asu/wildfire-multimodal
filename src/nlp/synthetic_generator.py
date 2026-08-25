"""Synthetic Reddit-style wildfire post generator.

*** ALL OUTPUT OF THIS MODULE IS SYNTHETIC DATA (Provenance.SYNTHETIC). ***
No real user ever wrote these posts. They are template-and-slot-filled sentences with randomized
lexical/orthographic noise, generated because no real, freely-redistributable, full-text Reddit
wildfire corpus with the label taxonomy this project needs exists (see docs/data.md for the
dataset-selection writeup and the CrisisLexT26 real-data comparison used to sanity-check
generalization in docs/experiments.md).

Design goals, matching the project's NLP error-analysis requirements (section 16):
  - cover all 6 relevance/context labels with genuine lexical variety, not one template each
  - deliberately inject the HARD cases that a real classifier would struggle with: sarcasm,
    hypothetical statements, stale/old news, non-local references, unrelated "wildfire" mentions
    (metaphor, video games, wildfire-themed brands), and near-duplicate posts
  - every generated post carries a `subtype` tag so hard cases can be pulled out specifically for
    docs/error_analysis.md rather than being anonymous noise in the training set
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

PLACES = [
    # far-away places -- kept sparse, used mainly for "wrong place" decoy generation
    ("Flagstaff", "city", "Arizona"),
    ("Boulder", "city", "Colorado"),
    ("Spokane", "city", "Washington"),
    ("Missoula", "city", "Montana"),
    ("Reno", "city", "Nevada"),
    ("Santa Fe", "city", "New Mexico"),
    ("Boise", "city", "Idaho"),
    ("Coconino National Forest", "park_or_forest", "Arizona"),
    ("Eagle Canyon", "landmark", "Colorado"),
    ("California", "state", "California"),
    ("Oregon", "state", "Oregon"),
    ("Colorado", "state", "Colorado"),
    # California -- dense coverage of real wildfire-prone towns/regions, so a "nearest curated
    # place" to an arbitrary real FIRMS event coordinate is actually close (see docs/data.md,
    # the original 22-place list left median event-to-place distance at ~150km, which made
    # spatial_compatibility near-zero even for genuinely linked posts -- a real, documented finding)
    ("Paradise", "city", "California"),
    ("Redding", "city", "California"),
    ("Chico", "city", "California"),
    ("Oroville", "city", "California"),
    ("Susanville", "city", "California"),
    ("Quincy", "city", "California"),
    ("Weed", "city", "California"),
    ("Yreka", "city", "California"),
    ("Ukiah", "city", "California"),
    ("Willits", "city", "California"),
    ("Clearlake", "city", "California"),
    ("Lakeport", "city", "California"),
    ("Middletown", "city", "California"),
    ("Calistoga", "city", "California"),
    ("Big Sur", "landmark", "California"),
    ("Julian", "city", "California"),
    ("Idyllwild", "city", "California"),
    ("Lake Arrowhead", "city", "California"),
    ("Running Springs", "city", "California"),
    ("Wrightwood", "city", "California"),
    ("Frazier Park", "city", "California"),
    ("Tehachapi", "city", "California"),
    ("Kernville", "city", "California"),
    ("Three Rivers", "city", "California"),
    ("Mariposa", "city", "California"),
    ("Groveland", "city", "California"),
    ("Sonora", "city", "California"),
    ("Placerville", "city", "California"),
    ("Grass Valley", "city", "California"),
    ("Nevada City", "city", "California"),
    ("Truckee", "city", "California"),
    ("South Lake Tahoe", "city", "California"),
    ("Markleeville", "city", "California"),
    ("Sonoma County", "county", "California"),
    ("Los Angeles County", "county", "California"),
    ("Angeles National Forest", "park_or_forest", "California"),
    ("Sequoia National Park", "park_or_forest", "California"),
    ("Bear Ridge", "landmark", "California"),
    # Oregon -- same idea
    ("Bend", "city", "Oregon"),
    ("Ashland", "city", "Oregon"),
    ("Medford", "city", "Oregon"),
    ("Grants Pass", "city", "Oregon"),
    ("Roseburg", "city", "Oregon"),
    ("Prineville", "city", "Oregon"),
    ("Sisters", "city", "Oregon"),
    ("La Pine", "city", "Oregon"),
    ("Klamath Falls", "city", "Oregon"),
    ("John Day", "city", "Oregon"),
    ("Lakeview", "city", "Oregon"),
    ("Burns", "city", "Oregon"),
    ("Sweet Home", "city", "Oregon"),
    ("Detroit", "city", "Oregon"),
    ("Estacada", "city", "Oregon"),
    ("Jackson County", "county", "Oregon"),
    ("Deschutes National Forest", "park_or_forest", "Oregon"),
]

_ACTIVE_REPORT_TEMPLATES = [
    "There's an active fire burning right now near {place}, you can see the flames from the highway.",
    "Fire crews are on scene near {place} — flames visible from my backyard, this is not a drill.",
    "BREAKING: wildfire has jumped the ridge near {place}, spreading fast in this wind.",
    "Watching a wall of fire move down the hillside near {place} right now, terrifying.",
    "Just drove past {place} and there's an active blaze, at least 20 acres already.",
    "Fire is moving fast toward {place}, embers blowing across the road already.",
    "Helicopters dropping water near {place} right now, the fire is really moving.",
    "You can hear the fire crackling from here, it's that close to {place} now.",
    "Whole ridge near {place} is lit up, never seen flames this big before.",
    "Neighbors near {place} are hosing down their roofs, fire's getting close.",
]
_SMOKE_TEMPLATES = [
    "Smoke is really thick over {place} this morning, can barely see the mountains.",
    "Sky turned orange over {place} again, smoke rolling in from somewhere.",
    "Air quality near {place} is awful today, definitely smoke from a fire nearby.",
    "Woke up to ash falling on my car near {place}, smoke everywhere.",
    "Haze over {place} got noticeably worse in the last hour, smells like smoke.",
    "Can smell smoke from miles away near {place}, hope it's not close.",
    "Sun looks blood red through the smoke over {place} right now.",
    "Air quality index near {place} just spiked, definitely a fire somewhere upwind.",
    "Ash is falling like snow near {place}, everything's covered in a thin gray layer.",
    "Visibility near {place} dropped to almost nothing because of the smoke today.",
]
_EVACUATION_TEMPLATES = [
    "Evacuation order just issued for {place}, everyone please leave now if you're in the zone.",
    "We had to evacuate our house near {place} last night, staying with family for now.",
    "Red Cross shelter opened near {place} for people displaced by the fire.",
    "Road closures around {place} because of evacuations, avoid the area if you can.",
    "Lost power near {place} after the evacuation started, hope everyone gets out safe.",
    "Packed the car and got out of {place} as soon as the evac order came through.",
    "Shelter-in-place lifted to full evacuation near {place}, pack up now.",
    "Highway out of {place} is bumper to bumper with everyone evacuating at once.",
    "Animal shelter near {place} is taking in pets from evacuated households.",
    "Evacuation zone near {place} expanded again, check the map before you leave.",
]
_GENERAL_DISCUSSION_TEMPLATES = [
    "Does anyone know how the fire season near {place} compares to last year?",
    "Reading about wildfire risk near {place}, are the new forest thinning programs helping at all?",
    "My cousin lives near {place} and says the fire risk maps have been updated again.",
    "Interesting article about how climate change is affecting fire behavior around {place}.",
    "What's the historical wildfire frequency like around {place}? Trying to understand the risk.",
    "Curious what the defensible-space rules look like for homes near {place} these days.",
    "Anyone know if insurance rates near {place} went up again because of fire risk?",
    "Local council near {place} is debating a new prescribed-burn schedule, thoughts?",
    "Trying to understand the fuel-load situation around {place} this year.",
    "Does the fire department near {place} publish their response time stats anywhere?",
]
_FALSE_ALARM_TEMPLATES = [
    "False alarm near {place}, turned out to be a controlled burn, nothing to worry about.",
    "That 'fire' near {place} everyone was posting about was just fog, my bad for the panic.",
    "Update: the smoke near {place} was from a bonfire, not a wildfire. All clear.",
    "Scanner said fire near {place} but fire dept confirmed it was a false report.",
    "Never mind, the haze near {place} was dust, not smoke. Sorry for the confusion.",
    "Turns out the orange sky near {place} was just sunset lighting, not a fire.",
    "False report near {place} retracted, sensors picked up dust not smoke.",
    "Confirmed with local fire dept: no active fire near {place}, just a prescribed burn.",
    "That smoke column near {place} was from a factory, not wildland fire.",
    "Panic over nothing, {place} sighting was just low clouds, not smoke.",
]
_NOT_WILDFIRE_TEMPLATES = [
    "Anyone have recommendations for a good campfire grill for the backyard?",
    "My fireplace insert finally arrived, so excited to use it this winter.",
    "Just finished binge watching a show about firefighters, really well done series.",
    "Looking for a new phone case, mine cracked last week.",
    "Grabbed coffee downtown this morning, traffic was actually not bad for once.",
    "Anyone know a good mechanic near downtown? My car's making a weird noise.",
    "Finally organized my garage this weekend, feels so much better.",
    "Trying out a new recipe for dinner tonight, wish me luck.",
    "My dog learned a new trick today, so proud of her.",
    "Anyone have a good podcast recommendation for a long drive?",
]

# --- HARD subtypes, matching section 16 error-analysis requirements ---
_SARCASM_TEMPLATES = [
    "Oh great, ANOTHER 'once in a lifetime' fire near {place}, so original at this point.",
    "Cool cool cool, smoke over {place} again, love breathing this every single summer.",
    "Wow, orange sky over {place} again, totally normal and fine, love it here.",
    "Sure, 'air quality advisory' near {place}, that's one way to put it.",
]
_HYPOTHETICAL_TEMPLATES = [
    "If a wildfire ever started near {place} I honestly don't know if we'd be ready for it.",
    "What would you even do if fire broke out that close to {place}? Genuinely curious.",
    "Wondering what the evacuation plan near {place} would even look like if it came to that.",
    "Hypothetically, if smoke ever rolled into {place} like it did elsewhere, are we prepared?",
]
_STALE_NEWS_TEMPLATES = [
    "Remembering the big fire near {place} back in 2018, that smoke lasted for weeks.",
    "Throwback to when {place} had that huge evacuation a few years ago, wild times.",
    "Anniversary of the fire that hit {place} a few years back, still can't believe it.",
    "Found old photos from the {place} fire a couple years ago, crazy how bad it got.",
]
_NON_LOCAL_TEMPLATES = [
    "So sad to see the fire coverage near {place} on the news, praying for everyone there from across the country.",
    "Watching the {place} wildfire news from overseas, hope you all are safe over there.",
    "Following the {place} fire coverage from another state, thoughts are with everyone there.",
    "Saw the {place} fire on the national news tonight, hope it gets contained soon.",
]
_UNRELATED_WILDFIRE_MENTION_TEMPLATES = [
    "Finally beat the last boss in Wildfire Realms, that final level near {place} in-game was brutal.",
    "New Wildfire-branded energy drink just dropped, tastes like citrus, nothing to do with actual fires.",
    "Our band's new album 'Wildfire' drops near {place} this Friday, so hyped.",
    "That new 'Wildfire' movie trailer near {place} theaters looks intense.",
]


@dataclass
class SyntheticPost:
    post_id: str
    text: str
    label: str
    subtype: str
    place_mentioned: str | None
    place_type: str | None
    created_at: datetime
    template: str  # the raw, un-filled template sentence -- used for template-disjoint splitting
    provenance: str = "SYNTHETIC"


_NOISE_SUFFIXES = ["", " 🔥", " 😷", " #wildfire", " smh", " ...", " ??", " !!", " (updated)"]

_OPENERS = [
    "",
    "Ugh, ",
    "Ok so ",
    "Update: ",
    "Hey all, ",
    "PSA: ",
    "Not gonna lie, ",
    "Just saw this: ",
    "Heads up, ",
]
_CLOSERS = [
    "",
    " Stay safe everyone.",
    " Will update if I hear more.",
    " Anyone else seeing this?",
    " Praying for everyone in the area.",
    " Take care out there.",
    " More info as I get it.",
]


def _apply_noise(text: str, rng: random.Random) -> str:
    opener = rng.choice(_OPENERS)
    if opener:
        text = opener + text[0].lower() + text[1:]
    text = text + rng.choice(_CLOSERS)
    text = text + rng.choice(_NOISE_SUFFIXES)
    if rng.random() < 0.15:
        text = text.lower()
    if rng.random() < 0.1:
        text = text.replace(".", "")
    return text


_LABEL_TEMPLATE_MAP: dict[str, list[str]] = {
    "active_report": _ACTIVE_REPORT_TEMPLATES,
    "smoke_observation": _SMOKE_TEMPLATES,
    "evacuation_impact": _EVACUATION_TEMPLATES,
    "general_discussion": _GENERAL_DISCUSSION_TEMPLATES,
    "false_alarm_noise": _FALSE_ALARM_TEMPLATES,
    "not_wildfire": _NOT_WILDFIRE_TEMPLATES,
}

_HARD_SUBTYPE_MAP: dict[str, tuple[str, list[str]]] = {
    "sarcasm": ("smoke_observation", _SARCASM_TEMPLATES),
    "hypothetical": ("not_wildfire", _HYPOTHETICAL_TEMPLATES),
    "stale_news": ("general_discussion", _STALE_NEWS_TEMPLATES),
    "non_local": ("general_discussion", _NON_LOCAL_TEMPLATES),
    "unrelated_wildfire_mention": ("not_wildfire", _UNRELATED_WILDFIRE_MENTION_TEMPLATES),
}


def generate_one_post(
    label: str,
    rng: random.Random,
    place_name: str | None = None,
    post_id: str = "syn_0",
    created_at: datetime | None = None,
) -> SyntheticPost:
    """Generate a single post for a specific label, optionally forcing the place mentioned.

    Used by src/etl/build_demo_events.py to attach text evidence to a specific real-world event
    (with a specific place and timestamp) rather than drawing from the free-running generator's
    own randomized place/time assignment used by generate_posts().
    """
    templates = _LABEL_TEMPLATE_MAP[label]
    template = rng.choice(templates)
    if "{place}" in template:
        if place_name is None:
            place_name, place_type, _ = rng.choice(PLACES)
        else:
            place_type = next((pt for n, pt, _ in PLACES if n == place_name), "unknown")
        text = template.format(place=place_name)
    else:
        place_type = None
        text = template
    text = _apply_noise(text, rng)
    created_at = created_at or datetime(2023, 1, 1)
    return SyntheticPost(
        post_id=post_id,
        text=text,
        label=label,
        subtype="clean",
        place_mentioned=place_name if "{place}" in template else None,
        place_type=place_type if "{place}" in template else None,
        created_at=created_at,
        template=template,
    )


def generate_posts(
    n_posts: int,
    seed: int = 42,
    hard_fraction: float = 0.12,
    start_date: datetime | None = None,
    span_days: int = 365,
) -> list[SyntheticPost]:
    """Generate `n_posts` synthetic labeled wildfire-related posts.

    `hard_fraction` controls how many posts are drawn from the deliberately-hard subtypes
    (sarcasm/hypothetical/stale/non-local/unrelated-mention) rather than the clean templates --
    these are the cases docs/error_analysis.md draws its concrete failure examples from.
    """
    rng = random.Random(seed)
    start_date = start_date or datetime(2023, 1, 1)
    posts: list[SyntheticPost] = []

    n_hard = int(n_posts * hard_fraction)
    n_clean = n_posts - n_hard

    labels = list(_LABEL_TEMPLATE_MAP.keys())
    for i in range(n_clean):
        label = labels[i % len(labels)]
        template = rng.choice(_LABEL_TEMPLATE_MAP[label])
        place_name, place_type, _state = rng.choice(PLACES)
        text = template.format(place=place_name) if "{place}" in template else template
        text = _apply_noise(text, rng)
        created_at = start_date + timedelta(days=rng.uniform(0, span_days), hours=rng.uniform(0, 24))
        posts.append(
            SyntheticPost(
                post_id=f"syn_{i:06d}",
                text=text,
                label=label,
                subtype="clean",
                place_mentioned=place_name if "{place}" in template else None,
                place_type=place_type if "{place}" in template else None,
                created_at=created_at,
                template=template,
            )
        )

    hard_subtypes = list(_HARD_SUBTYPE_MAP.keys())
    for j in range(n_hard):
        subtype = hard_subtypes[j % len(hard_subtypes)]
        label, templates = _HARD_SUBTYPE_MAP[subtype]
        template = rng.choice(templates)
        place_name, place_type, _state = rng.choice(PLACES)
        text = template.format(place=place_name) if "{place}" in template else template
        text = _apply_noise(text, rng)
        created_at = start_date + timedelta(days=rng.uniform(0, span_days), hours=rng.uniform(0, 24))
        posts.append(
            SyntheticPost(
                post_id=f"syn_hard_{j:06d}",
                text=text,
                label=label,
                subtype=subtype,
                place_mentioned=place_name if "{place}" in template else None,
                place_type=place_type if "{place}" in template else None,
                created_at=created_at,
                template=template,
            )
        )

    rng.shuffle(posts)
    return posts

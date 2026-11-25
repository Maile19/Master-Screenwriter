"""Idempotent Tier-0 18-Style Craft Mastery Seeder (`#Style 01`..`#Style 18`).

Populates 7 exact-style records per style (126 total):
  - 2 craft_rules
  - 2 scene_beats (1x 5s_max14, 1x 10s_max28 or 15s_max42)
  - 2 dialogue_micro_patterns (strictly verified compressed subtext_after < verbose_before)
  - 1 character_voice_arcs
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from polia_screenwriter.config import settings
from polia_screenwriter.parser import count_dialogue_metrics
from polia_screenwriter.vector_store import ScreenwriterVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("seed_18style_mastery")

SOURCE_TAG = "Polya 18-Style Craft Mastery"
MASTERY_YEAR = 2024
MASTERY_PRESTIGE = 95.0

# Per-style high-craft specs: (style_code, title_prefix, act_stage_1, func_1, slug_1, action_1, dlg_5s, trans_1,
#   slug_2, action_2, dlg_long, trans_2,
#   rule1_title, rule1_text, rule1_anti, rule2_title, rule2_text, rule2_anti,
#   dlg1_type, dlg1_verbose, dlg1_subtext, dlg1_note,
#   dlg2_type, dlg2_verbose, dlg2_subtext, dlg2_note,
#   role_arch, cadence, voice_dna, contrast_rule, s1, s2, s3, s4, s5)
STYLE_SPECS: list[dict[str, Any]] = [
    {
        "style_code": "#Style 01",
        "awards_tags": "Blockbuster Kinetic Action Craft",
        "rule1": ("Countdown Physical Clock", "3_act", 2, "pacing", "Anchor kinetic setpieces to a visible mechanical or ballistic countdown so every cut escalates spatial urgency.", "Generic gunfights with infinite ammo and zero geographical stakes."),
        "rule2": ("Propulsion Over Backstory", "universal", 1, "action_grammar", "Deliver tactical stakes mid-motion through clipped radio/cockpit calls rather than halting for briefing room exposition.", "Stopping a chase for a two-minute chalkboard monologue."),
        "beat5": ("Act 1", "inciting_incident", "Routine -> Detonation", "EXT. AIRBASE TARMAC - GOLDEN HOUR", "Jet wash rattles hangar glass. Pilot snaps visor down.", "Engines hot. Thirty seconds.", "J_CUT", "Establishes hard mechanical clock in four words."),
        "beat_long": ("Act 3", "climax", "Disarray -> Lock-In", "INT. ARMORED CONVOY - DAY", "Sparks shower the windshield as rotors scream overhead. Driver wrenches the wheel into the tunnel.", "Forget the escort—punch through the barrier before the bridge drops. Nobody looks back once we cross.", "HARD_CUT", "Propulsive command drives action beats through environmental collapse."),
        "dlg1": ("tactical_override", "J_CUT", 1.2, "We really need to abort the mission right now because the radar shows missiles incoming.", "Break left. Radar's hot.", "Strips panic into four-word cockpit command."),
        "dlg2": ("defiant_resolve", "HARD_CUT", 0.0, "Even though the odds are completely against us, I am not going to leave my team behind.", "I don't leave wingmen.", "Replaces speechifying with terse code of honor."),
        "arc": ("PROTAGONIST", "Clipped cockpit imperatives, zero wasted syllables", "Throttle up. Don't blink.", "Terse tactical rhythm vs verbose desk commander.", "Cocky soloist", "Humbled tactician", "Exposed under fire", "Selfless shield", "Earned wingman"),
    },
    {
        "style_code": "#Style 02",
        "awards_tags": "IMAX 70mm Prestige Drama Craft",
        "rule1": ("Monumental Scale vs Micro-Expression", "5_act", 3, "staging", "Juxtapose vast architectural or cosmic scale with silent facial micro-decisions so human conscience carries IMAX weight.", "Spectacle landscapes devoid of internal moral conflict."),
        "rule2": ("Cross-Cut Thematic Convergence", "5_act", 4, "structure", "Braid parallel timelines through shared acoustic motifs and rhythmic L-cuts until moral consequences collide.", "Chronological trivia captions explaining timeline jumps."),
        "beat5": ("Act 3", "turning_point", "Certainty -> Moral Dread", "INT. TEST BUNKER - NIGHT", "Steel shutters slam. Scientist stares at the stopwatch.", "Zero. Watch the horizon.", "L_CUT", "Acoustic hush before detonation maximizes 70mm tension."),
        "beat_long": ("Act 5", "denouement", "Denial -> Reckoning", "INT. HEARING ROOM - DAY", "Fluorescent buzz hums over stacked transcripts. Witness folds hands flat on oak.", "You wanted an answer in black and white, but every equation we wrote had blood in the margins. Ask yourself what you signed.", "L_CUT", "Measured intellectual indictment sustains prestige courtroom gravity."),
        "dlg1": ("moral_deflection", "L_CUT", 1.5, "I honestly had no idea that my invention would ever be used to destroy entire cities.", "Theory never asks permission.", "Distills historical guilt into aphoristic deflection."),
        "dlg2": ("quiet_ultimatum", "J_CUT", 1.0, "If you choose to testify against me tomorrow, your own career will be completely finished too.", "Bring a mirror tomorrow.", "Implies mutual destruction in four words."),
        "arc": ("PROTAGONIST", "Measured declarative poise laced with buried dread", "Numbers don't lie. People do.", "Restrained precision vs bureaucratic evasion.", "Detached visionary", "Compromised architect", "Publicly celebrated", "Cornered witness", "Haunted conscience"),
    },
    {
        "style_code": "#Style 03",
        "awards_tags": "Bollywood Grand & Indian Prestige Craft",
        "rule1": ("Operatic Emotional Pivot", "3_act", 2, "emotional_arc", "Earn heightened theatrical emotion by grounding grand declarations in intimate family duty or suppressed sacrifice.", "Melodrama shouting without earned personal stakes."),
        "rule2": ("Motif Prop & Musical Pre-Lap", "universal", 0, "audio_bridge", "Use recurring heirloom props and rhythmic J-cut percussion swells to bridge intimate betrayal into epic public reckoning.", "Abrupt music-video cuts disconnected from plot turn."),
        "beat5": ("Act 2", "midpoint_turn", "Submission -> Defiance", "EXT. PALACE COURTYARD - DUSK", "Silk banner catches warm wind. She lifts her chin.", "Keep the crown. Return my name.", "J_CUT", "Dignified five-word refusal flips power hierarchy."),
        "beat_long": ("Act 3", "climax", "Grief -> Triumph", "EXT. VILLAGE STADIUM - GOLDEN HOUR", "Dust rises around mud-caked cleats. Captain glances toward the silent stands.", "Every mile we ran in the dark was for this single breath. Stand tall—today nobody leaves this field bowing their head.", "J_CUT", "Rhythmic communal rally marries personal pride with collective uplift."),
        "dlg1": ("filial_reproach", "L_CUT", 1.5, "You sacrificed my entire future just to protect your own family reputation in front of everyone.", "Your pride cost my voice.", "Compresses generational wound into five pointed words."),
        "dlg2": ("vow_of_return", "J_CUT", 1.2, "I promise you that one day I will come back stronger and reclaim everything they stole from us.", "Watch the gates at dawn.", "Turns vow into concrete visual threat."),
        "arc": ("PROTAGONIST", "Lyrical cadence swinging from quiet devotion to thunderous resolve", "Respect isn't begged. It's forged.", "Poetic metaphor vs antagonist's cold entitlement.", "Obedient outsider", "Wounded dreamer", "Exiled rebel", "Sacrificial anchor", "Crowned champion"),
    },
    {
        "style_code": "#Style 04",
        "awards_tags": "Xianxia & Wuxia Historical Craft",
        "rule1": ("Stillness Before the Blade", "5_act", 3, "action_grammar", "Write martial and spiritual confrontations as tests of poise: three beats of wind, bamboo, or ink silence before one decisive stroke.", "Chaotic blow-by-blow choreography listing every punch."),
        "rule2": ("Honor vs Forbidden Attachment", "3_act", 2, "theme", "Root jianghu/xianxia conflict in the tragic collision between sworn sect duty and unspoken personal devotion.", "Generic power-level escalation without moral cost."),
        "beat5": ("Act 1", "establish_world", "Serenity -> Hidden Threat", "EXT. MISTY BAMBOO PAVILION - DAWN", "Tea steams beside an unsheathed jade flute. Leaves stop falling.", "Your blade already spoke.", "L_CUT", "Captures wuxia stillness and lethal subtext in four words."),
        "beat_long": ("Act 3", "climax", "Illusion -> Sacrifice", "EXT. CLOUD BRIDGE - TWILIGHT", "White silk ribbons whip through mountain fog. Swordsman lowers his guard.", "Three lifetimes of sect law cannot outweigh one debt of blood. Strike now, or let the mountain remember both our names.", "L_CUT", "Classical wuxia cadence balances fatalism with poetic dignity."),
        "dlg1": ("courtesy_blade", "L_CUT", 1.6, "Even though we are old friends from the same sect, today I must kill you for betraying our master.", "Tea is cold. Draw steel.", "Masks mortal grief behind formal tea etiquette."),
        "dlg2": ("unspoken_devotion", "J_CUT", 1.2, "I cannot tell you that I love you because our sects are sworn enemies forever.", "The wind knows my vow.", "Indirect lyrical implication over literal confession."),
        "arc": ("MENTOR/ALLY", "Economical aphoristic poise, tranquil even under mortal wound", "A true blade rests in its scabbard.", "Serene understatement vs arrogant young disciples.", "Detached immortal", "Reluctant witness", "Secret protector", "Shattered oath", "Transcendent departure"),
    },
    {
        "style_code": "#Style 05",
        "awards_tags": "K-Drama High-End & Korean Prestige Craft",
        "rule1": ("Polite Honorifics Masking Venom", "5_act", 2, "subtext", "Weaponize formal courtesy and everyday hospitality—meals, umbrella offers, polite titles—to expose razor-sharp class or revenge hostility.", "Characters screaming insults openly at first meeting."),
        "rule2": ("Melancholic Ending Freeze & L-Cut", "universal", 0, "scene_exit", "End emotional turning points on an unspoken micro-expression held over ambient rain, crosswalk bells, or train hum.", "Over-explaining feelings after a confession lands."),
        "beat5": ("Act 2", "complication", "Politeness -> Chilling Threat", "INT. SEOUL PENTHOUSE FOYER - NIGHT", "She sets warm barley tea neatly beside the glass.", "Drink slowly. It's your last.", "L_CUT", "Domestic hospitality turns chilling in six quiet words."),
        "beat_long": ("Act 4", "dark_night", "Warmth -> Quiet Rupture", "EXT. RAINY BUS STOP - NIGHT", "Yellow umbrella tilts toward him, leaving her shoulder soaked. Buses hiss past.", "You always walk ahead so you won't see me stop. Don't turn around tonight—just take the umbrella and go home.", "L_CUT", "Quintessential K-Drama bittersweet restraint and tactile prop gesture."),
        "dlg1": ("class_microaggression", "L_CUT", 1.8, "People from your poor neighborhood never really belong in a luxury company like ours.", "Your shoes left mud on marble.", "Cuts deeper through concrete class observation."),
        "dlg2": ("suppressed_confession", "J_CUT", 1.4, "I miss you every single day even though I pretend I have moved on completely.", "Did you eat dinner yet?", "Classic Korean warmth masking unspoken longing."),
        "arc": ("PROTAGONIST", "Polite surface restraint cracking under dry vulnerability", "I'm fine. Really. Go inside.", "Quiet self-erasure vs privileged antagonist's smugness.", "Guarded survivor", "Warming reluctant ally", "Mask slipping", "Quiet breakdown", "Hard-won tenderness"),
    },
    {
        "style_code": "#Style 06",
        "awards_tags": "Donghua 3D & Modern Cultivation Craft",
        "rule1": ("Elemental Metaphor for Inner Breakthrough", "3_act", 2, "visual_storytelling", "Tie every cultivation or magical breakthrough to an internal philosophical realization rather than raw mana numbers.", "Video-game stat callouts replacing emotional growth."),
        "rule2": ("Kinetic Verticality & Spirit Foreshadowing", "universal", 1, "staging", "Stage 3D donghua action across multi-tiered vertical arenas—floating cliffs, lantern towers, spirit arrays—with crisp spatial anchors.", "Floaty weightless CGI beams with no physical stakes."),
        "beat5": ("Act 1", "catalyst", "Mockery -> Awakening", "EXT. STONE ARENA - DUSK", "Cracked jade talisman flares gold in the boy's palm.", "My fate isn't written in stone.", "HARD_CUT", "Defiant six-word thesis defines protagonist's cultivation creed."),
        "beat_long": ("Act 3", "climax", "Defeat -> Ascension", "EXT. SHATTERED LOTUS PEAK - NIGHT", "Lightning coils around black armor. Spirit seals shatter like glass across the sky.", "Heaven demanded I kneel to survive, yet every scar taught me to stand. Break the seal—let the storm answer me!", "J_CUT", "Rhythmic mythic defiance built for high-particle 3D ascension."),
        "dlg1": ("arrogant_dismissal", "HARD_CUT", 0.0, "You are just a talentless mortal who will never reach the immortal realm in a million years.", "Ants shouldn't stare at clouds.", "Punchy cultivator scorn in five words."),
        "dlg2": ("mentor_warning", "J_CUT", 1.0, "If you absorb that demonic flame right now, your soul will burn away completely.", "Fire remembers who lit it.", "Cryptic spiritual warning over literal mechanics."),
        "arc": ("PROTAGONIST", "Sharp underdog defiance maturing into serene cosmic command", "If heaven bars the gate, I climb.", "Defiant brevity vs elders' archaic condescension.", "Mocked outcast", "Obsessed seeker", "Scarred heretic", "Selfless guardian", "Unbound sovereign"),
    },
    {
        "style_code": "#Style 07",
        "awards_tags": "Epic High Fantasy & Historical Saga Craft",
        "rule1": ("Oath Cost & Political Friction", "5_act", 2, "worldbuilding", "Make every prophecy, crown, or magical relic carry an immediate political faction cost and personal betrayal.", "Info-dumping 3,000 years of kingdom lore in Act I."),
        "rule2": ("Mud-and-Steel Grounding", "universal", 0, "action_grammar", "Ground mythic fantasy in tactile weight—wet wool, cold iron, ration scarcity, horse breath—so magic feels awe-inspiring when it strikes.", "Weightless superhero banter inside medieval armor."),
        "beat5": ("Act 2", "betrayal", "Alliance -> Trap", "INT. STONE COUNCIL HALL - NIGHT", "Torchlight catches wax seals. Commander slides a dagger onto the map.", "The north never sent riders.", "HARD_CUT", "Five cold words shatter false security instantly."),
        "beat_long": ("Act 5", "climax", "Despair -> Fellowship", "EXT. MUDDY CITADEL GATE - DAWN", "Horn echoes off wet basalt walls. Mud-streaked archers lock eyes down the line.", "No banner will save us before noon, and no song will flatter our graves. Hold this gate for the ones still breathing.", "J_CUT", "Earthy stoic battle speech grounded in human cost."),
        "dlg1": ("royal_threat", "L_CUT", 1.5, "If you refuse to bend the knee to my house today, I will burn your entire province.", "Winter remembers stubborn lords.", "Veiled feudal menace using seasonal metaphor."),
        "dlg2": ("reluctant_crown", "J_CUT", 1.2, "I never wanted to be king because ruling people only leads to corruption and bloodshed.", "Crowns bruise the brow.", "Tactile four-word rejection of power."),
        "arc": ("ANTAGONIST", "Regal measured cadence dripping with ancestral certainty", "Bloodlines outlive mercy.", "Measured aristocratic coldness vs desperate rebels.", "Polite diplomat", "Calculating heir", "Ruthless usurper", "Paranoid tyrant", "Fallen monument"),
    },
    {
        "style_code": "#Style 08",
        "awards_tags": "Sinema Nusantara & SE Asian Realism Craft",
        "rule1": ("Tropical Atmosphere as Silent Witness", "3_act", 1, "atmosphere", "Use tropical rain, gamelan echo, clove smoke, and humid silence as active emotional pressure rather than passive wallpaper.", "Sterile studio dialogue ignoring local social texture."),
        "rule2": ("Communal Gaze & Unspoken Shame", "universal", 2, "subtext", "Dramatize Indonesian/Nusantara social tension through polite neighborhood euphemisms, averted gazes, and quiet domestic rituals.", "Westernized yelling matches that break cultural authenticity."),
        "beat5": ("Act 1", "inciting_incident", "Routine -> Unease", "EXT. WOODEN VERANDA - DUSK", "Mosquito coils smoke in humid air. Neighbour stops sweeping.", "Your father's letter came back.", "L_CUT", "Quiet neighborly observation signals impending social storm."),
        "beat_long": ("Act 4", "dark_night", "Secrecy -> Exposure", "INT. DAMP TEAK KITCHEN - NIGHT", "Oil lamp flickers against rain-lashed shutters. Mother folds batik cloth without looking up.", "Everyone in the village already counted our footsteps before dawn. Eat while it's warm—tomorrow we face their eyes together.", "L_CUT", "Intimate Nusantara warmth fused with social resilience."),
        "dlg1": ("polite_gossip", "L_CUT", 1.6, "The whole neighborhood is talking behind your back because you came home late last night.", "Lights stayed on late, didn't they?", "Classic indirect Nusantara neighborly probe."),
        "dlg2": ("silent_grief", "J_CUT", 1.2, "Please stop crying right now because the guests are going to hear us through the thin wall.", "Boil more water. Guests are watching.", "Domestic duty masking raw grief."),
        "arc": ("PROTAGONIST", "Gentle grounded cadence carrying quiet stubborn dignity", "Wait till the rain stops.", "Soft-spoken endurance vs loud patriarchal authority.", "Dutiful child", "Quiet observer", "Cornered scapegoat", "Steeled truth-teller", "Unbroken survivor"),
    },
    {
        "style_code": "#Style 09",
        "awards_tags": "Pixar / Disney 3D Animation Craft",
        "rule1": ("High-Concept What-If Emotional Core", "3_act", 1, "premise", "Pair every whimsical 3D premise (toys, emotions, afterlife) with a universal human wound—grief, growing up, fear of irrelevance.", "Cute gag parades without an emotional spine."),
        "rule2": ("Physical Squash-and-Stretch Subtext", "universal", 0, "action_grammar", "Express emotional shifts through tactile prop comedy and character posture beats before speaking a single line.", "Talking-head exposition while characters stand idle."),
        "beat5": ("Act 1", "hook", "Pride -> Humiliation", "INT. SUNLIT BEDROOM - DAY", "Plastic astronaut pops his helmet open, sniffing carpet fibers.", "Wait—this isn't Sector Four.", "HARD_CUT", "Delivers comedic delusion and premise hook in five words."),
        "beat_long": ("Act 3", "dark_night", "Stubbornness -> Letting Go", "INT. WARM ATTIC - GOLDEN HOUR", "Dust motes drift over a scuffed cowboy hat. Kid reaches into the cardboard box.", "You don't need to be their favorite forever to matter today. Let go of the shelf—someone else is waiting to play.", "L_CUT", "Bittersweet Pixar emotional turn bridging humor and heartache."),
        "dlg1": ("comedic_denial", "HARD_CUT", 0.0, "I refuse to admit that I am lost because I have an exact map in my head.", "We're taking the scenic detour!", "Bouncy denial masking panic."),
        "dlg2": ("gentle_farewell", "L_CUT", 1.8, "I am going to miss you so much when you grow up and leave for college.", "Go make a mess out there.", "Warm parental release without sentimentality."),
        "arc": ("PROTAGONIST", "Expressive rhythmic warmth, snappy when anxious", "Okay—plan B! Think fast!", "Over-eager optimism vs deadpan realist partner.", "Control freak", "Frazzled partner", "Humbled failure", "Brave protector", "Generous mentor"),
    },
    {
        "style_code": "#Style 10",
        "awards_tags": "DreamWorks / Illumination 3D Craft",
        "rule1": ("Rule of Three Comedic Escalation", "3_act", 2, "comedy", "Build visual gags in crisp threes—setup, subversion, catastrophic payoff—anchored in character flaw rather than random slapstick.", "Pop-culture jokes detached from character motivation."),
        "rule2": ("Earnest Heart Inside Sarcastic Shell", "universal", 3, "character_arc", "Strip away snarky armor at the Act III low point so the comedic anti-hero makes a genuine, un-ironic sacrifice.", "Cynical quips undermining the emotional climax."),
        "beat5": ("Act 1", "introduce_flaw", "Peace -> Chaos", "EXT. MUDDY SWAMP - MORNING", "Ogre slams outhouse door, swatting a fairy-tale map.", "Off my lawn. Now.", "HARD_CUT", "Punchy four-word comedic boundary establishes gruff anti-hero."),
        "beat_long": ("Act 3", "climax", "Isolation -> Trust", "EXT. WINDY SEA STACK - DAY", "Dragon lowers scarred snout toward the boy's trembling palm. Clouds part overhead.", "You had every reason to strike and you chose to wait. Looks like neither of us is flying home alone tonight.", "J_CUT", "Earns heartfelt warmth after kinetic aerial comedy."),
        "dlg1": ("snarky_deflection", "HARD_CUT", 0.0, "I don't want to talk about my childhood trauma because it makes me uncomfortable.", "Layers. Onions have layers. Bye.", "Iconic prickly deflection via absurd metaphor."),
        "dlg2": ("buddy_truce", "J_CUT", 0.9, "I guess you are actually pretty good at this even though I teased you earlier.", "Not terrible, tiny human.", "Grudging comedic affection."),
        "arc": ("SHADOW/WILDCARD", "Rapid-fire deadpan sarcasm cracking into loyal goofiness", "Technically, that explosion wasn't my fault.", "Fast-talking improvisation vs uptight hero.", "Selfish trickster", "Loud liability", "Exposed fraud", "Loyal wingman", "Heroic wildcard"),
    },
    {
        "style_code": "#Style 11",
        "awards_tags": "Arcane 2.5D Steampunk & Painterly Craft",
        "rule1": ("Parallel Class Mirrors", "5_act", 1, "structure", "Construct twin storylines—privileged spires vs neon undercity—where every technological triumph upstairs triggers an immediate human cost below.", "One-dimensional villains without systemic tragedy."),
        "rule2": ("Painterly Impact Frames & Foley Pre-Lap", "universal", 2, "audio_bridge", "Bridge volatile trauma transitions with distorted J-cut clockwork ticks, breath gasps, and stark painterly silhouette beats.", "Smooth sitcom pacing during psychological fracture."),
        "beat5": ("Act 2", "fracture", "Loyalty -> Betrayal", "INT. HEX-FORGE CATWALK - NIGHT", "Blue sparks rain past painted steel. Sister steps backward into neon shadow.", "You changed. Not me.", "HARD_CUT", "Four devastating words crystallize sibling ideological split."),
        "beat_long": ("Act 4", "dark_night", "Hope -> Ruin", "EXT. RAIN-SLICKED BRIDGE - NIGHT", "Violet fissures pulse beneath cobblestones. Gauntlet hisses steam in the dark.", "We built a bridge out of their promises and wondered why it burned. Don't call me sister when the smoke clears.", "J_CUT", "Gritty steampunk poeticism charged with tragic inevitability."),
        "dlg1": ("class_resentment", "J_CUT", 1.1, "People living in the rich upper city have no idea how much we suffer down here.", "Topside breathes clean air.", "Cuts exposition down to four bitter sensory words."),
        "dlg2": ("manic_fracture", "L_CUT", 1.5, "I am hearing voices in my head and I think I am losing my mind.", "Stop talking. All of you.", "Visceral internal fracture without clinical explanation."),
        "arc": ("SHADOW/WILDCARD", "Volatile singsong irony snapping into raw wounded fury", "Oops. Did that break?", "Playful chaos masking abandonment terror.", "Inventive orphan", "Haunted tinkerer", "Volatile weapon", "Fractured legend", "Tragic catalyst"),
    },
    {
        "style_code": "#Style 12",
        "awards_tags": "UE5 Metahuman & Interactive Cinema Craft",
        "rule1": ("Environmental Forensic Storytelling", "3_act", 1, "worldbuilding", "Plant micro-clues in rooms, logs, and silent facial tics so observant audiences deduce backstory without voiceover.", "Endless audio-log monologues halting momentum."),
        "rule2": ("Intimate Oner Breath & Choice Tension", "universal", 2, "performance_capture", "Write performance-capture scenes around continuous physical movement, eye-line shifts, and moral hesitation under quiet room tone.", "Cutscene stiffness with characters reciting lore."),
        "beat5": ("Act 1", "discovery", "Quiet -> Dread", "INT. FLOODED SUBWAY - NIGHT", "Flashlight beam catches fresh spore scratches on steel.", "Masks on. Don't breathe.", "J_CUT", "Crisp four-word tactical warning triggers instant immersion."),
        "beat_long": ("Act 4", "dark_night", "Duty -> Mercy", "INT. OPERATING CORRIDOR - NIGHT", "Fluorescent tube flickers over bloodied tile. Soldier lowers rifle an inch.", "Fourteen cities fell because someone followed a clean order without looking at who paid. Take the kid and run before backup arrives.", "L_CUT", "Grounded performance-capture moral pivot."),
        "dlg1": ("survivor_shorthand", "HARD_CUT", 0.0, "I don't trust strangers anymore because everyone I cared about got killed.", "Keep your hands visible.", "Terse survival habit conveying trauma."),
        "dlg2": ("quiet_absolution", "L_CUT", 1.8, "I know you lied to me to save my life, and I still can't forgive you yet.", "I'd like to try.", "Understated six-word emotional grace."),
        "arc": ("PROTAGONIST", "Weathered laconic murmur, haunted pauses before answers", "Don't ask what it cost.", "Hardened brevity vs idealistic companion.", "Hollow survivor", "Reluctant escort", "Fierce protector", "Morally damned", "Fragile redemption"),
    },
    {
        "style_code": "#Style 13",
        "awards_tags": "Stop-Motion & Tactile Miniature Craft",
        "rule1": ("Deadpan Brevity & Miniature Tactility", "3_act", 1, "dialogue", "Keep dialogue dry, eccentric, and concise so deliberate 12fps head-tilts and handcrafted prop rituals carry the humor or unease.", "Rapid-fire loud chatter drowning miniature craft."),
        "rule2": ("Uncanny Cozy-to-Creepy Inversion", "universal", 2, "tone", "Start inside warm stitched domesticity and tilt one tiny detail—a button eye, a hidden latch—to trigger fairy-tale dread.", "Explaining supernatural rules via clunky lore dumps."),
        "beat5": ("Act 1", "uncanny_discovery", "Curiosity -> Chill", "INT. TINY ATTIC DOORWAY - NIGHT", "Felt mouse freezes beside a spool of black thread.", "Buttons don't blink twice.", "HARD_CUT", "Uncanny four-word miniature observation hooks dread."),
        "beat_long": ("Act 3", "climax", "Captivity -> Wit", "INT. SEWING PARLOR - NIGHT", "Clockwork needles click in rhythm. Girl palms a smooth river stone inside her pocket.", "You stitched a bright world out of borrowed scraps, yet never noticed the seams unraveling. Catch this—and keep your needles!", "HARD_CUT", "Tactile miniature confrontation rooted in physical props."),
        "dlg1": ("deadpan_absurdity", "HARD_CUT", 0.0, "I think our eccentric plan to rob the three farmers is extremely dangerous and foolish.", "Cider's worth the risk.", "Dry Wes Anderson / Aardman brevity."),
        "dlg2": ("uncanny_temptation", "L_CUT", 1.5, "If you stay here with us forever, we will sew buttons into your eyes.", "Same eyes. Better thread.", "Chilling fairy-tale euphemism in four words."),
        "arc": ("PROTAGONIST", "Curious deadpan precision with stubbornly polite defiance", "That door wasn't bricked yesterday.", "Observant quietness vs sugary false-mother charm.", "Restless explorer", "Seduced guest", "Cornered captive", "Clever escapist", "Wise caretaker"),
    },
    {
        "style_code": "#Style 14",
        "awards_tags": "Classic 2D Cartoon & Serialized 2D Craft",
        "rule1": ("Pose-to-Pose Visual Punchlines", "3_act", 1, "action_grammar", "Write 2D action lines as bold silhouette keyframes—anticipation, smear, hold—so visual clarity drives comedy and adventure.", "Wall-of-text prose describing microscopic realism."),
        "rule2": ("Multi-Episode Mystery & Redemption Architecture", "5_act", 3, "character_arc", "Plant visual symbols early in light 2D episodes that pay off as devastating character reckonings in later seasons.", "Resetting character growth to zero every episode."),
        "beat5": ("Act 1", "hook", "Bluster -> Prank", "EXT. TREEHOUSE ROOF - DAY", "Kid sketches a glowing six-fingered hand in red ink.", "Found journal number three.", "J_CUT", "Instant five-word serialized mystery hook."),
        "beat_long": ("Act 3", "redemption", "Shame -> Honor", "INT. TEA SHOP KITCHEN - DAWN", "Steam curls from porcelain cups. Scarred prince sets his twin broadswords on the table.", "Chasing someone else's crown nearly burned every bridge behind me. Pour the tea, Uncle—I'm finally done running.", "L_CUT", "Classic serialized 2D character turn anchored in tea ritual."),
        "dlg1": ("snappy_banter", "HARD_CUT", 0.0, "This crazy plan is never going to work because the guards are everywhere.", "Relax. I brought grapple hooks.", "Crisp cartoon optimism in five words."),
        "dlg2": ("earned_apology", "L_CUT", 1.4, "I am sorry that I betrayed you when I was trying to win my father's approval.", "I chose wrong. Help me?", "Compact sincere remorse fitting 2D pacing."),
        "arc": ("ANTAGONIST", "Brittle theatrical intensity softening into honest humility", "Honor isn't handed out.", "Rigid pride vs mentor's patient warmth.", "Obsessed hunter", "Conflicted exile", "Tormented betrayer", "Humbled learner", "True ally"),
    },
    {
        "style_code": "#Style 15",
        "awards_tags": "Anime (Shinkai / Ufotable) Craft",
        "rule1": ("Ma (Purposeful Stillness) Before Explosion", "3_act", 2, "pacing", "Hold 2-second atmospheric silence—cicadas, train crossings, drifting snow—immediately before a razor-sharp emotional or blade burst.", "Non-stop shouting monologues over every action cut."),
        "rule2": ("Sky/Train/Weather as Emotional Distance", "universal", 1, "subtext", "Externalize unspoken longing or mortality through celestial shifts, missed trains, and falling petals rather than blunt declarations.", "Characters naming their feelings clinically mid-battle."),
        "beat5": ("Act 1", "yearning", "Mundane -> Wonder", "EXT. TOKYO PEDESTRIAN BRIDGE - TWILIGHT", "Comet streaks magenta clouds. Two strangers freeze mid-step.", "Have we met before?", "L_CUT", "Iconic Shinkai four-word recognition beat over twilight L-cut."),
        "beat_long": ("Act 3", "climax", "Duty -> Transcendence", "EXT. SNOWY TRAIN CAR ROOF - NIGHT", "Flame breath ignites swirling ember rings across dark steel. Swordsman plants his stance.", "Protecting the weak isn't a burden—it's the reason I drew breath! Set your heart ablaze and push past the limit!", "HARD_CUT", "High-contrast anime resolve balancing stillness and kinetic burst."),
        "dlg1": ("ephemeral_distance", "L_CUT", 2.0, "Even though we are separated by time and distance, I will never forget your name.", "What's your name again?", "Poignant four-word longing over lingering L-cut."),
        "dlg2": ("staccato_resolve", "HARD_CUT", 0.0, "I refuse to give up fighting this demon even though my sword is broken.", "Breathe. One last form.", "Razor-sharp four-word anime combat focus."),
        "arc": ("PROTAGONIST", "Quiet introspective cadence flaring into fierce lyrical conviction", "Even ashes remember fire.", "Gentle empathy vs demon's nihilistic coldness.", "Grief-struck youth", "Disciplined trainee", "Tested comrade", "Shattered survivor", "Luminous protector"),
    },
    {
        "style_code": "#Style 16",
        "awards_tags": "Studio Ghibli & Painterly Anime Craft",
        "rule1": ("Everyday Chore Rituals Build Wonder", "3_act", 1, "worldbuilding", "Ground magical worlds in tactile human chores—sweeping bathhouse floors, kneading bread, stoking boilers—before unveiling cosmic spirits.", "Rushing straight to magic battles without lived-in warmth."),
        "rule2": ("Moral Ambiguity Without Pure Villains", "universal", 3, "theme", "Avoid cartoonish evil; give spirits, witches, and industrialists understandable survival motives so empathy resolves the conflict.", "Two-dimensional evil overlord monologues."),
        "beat5": ("Act 1", "threshold", "Fear -> Wonder", "EXT. WOODEN BATHHOUSE BRIDGE - DUSK", "Lanterns bloom over dark water. Girl holds her breath.", "Don't look back yet.", "L_CUT", "Gentle four-word threshold whisper entering spirit realm."),
        "beat_long": ("Act 3", "reconciliation", "Greed -> Release", "EXT. FLOODED TRAIN TRACKS - GOLDEN HOUR", "Knee-deep water reflects cumulus clouds. Silent train glides past a lone lamppost.", "Once you forget your own name, you can never find the road home. Hold onto this paper charm until the sea clears.", "L_CUT", "Serene Ghibli lyricism carried by watercolor horizon and quiet L-cut."),
        "dlg1": ("childlike_courage", "J_CUT", 1.0, "I am scared of working in this strange spirit bathhouse, but I will save my parents.", "Give me a job, please.", "Earnest simple determination over melodrama."),
        "dlg2": ("quiet_forgiveness", "L_CUT", 1.8, "Even though you cursed me and stole my youth, I forgive you completely.", "Sit down. Have tea.", "Ghibli warmth resolving conflict through hospitality."),
        "arc": ("PROTAGONIST", "Unselfconscious earnestness growing into calm maternal/courageous poise", "I remember your real name.", "Gentle attentiveness vs spirit world's transactional greed.", "Timid drifter", "Hardworking apprentice", "Compassionate friend", "Fearless rescuer", "Quietly transformed"),
    },
    {
        "style_code": "#Style 17",
        "awards_tags": "Dark Graphic Novel & Modern Neo-Noir Craft",
        "rule1": ("Chiaroscuro Silhouettes & Hard-Boiled Economy", "3_act", 2, "subtext", "Write dialogue as barbed verbal chess—short declarative sentences, cynical deflections, zero emotional begging—matched to stark rain shadows.", "Chatty sitcom explanations inside noir alleys."),
        "rule2": ("Complicity Trap in Act II", "5_act", 3, "structure", "Make the detective or vigilante discover they are personally implicated in the systemic rot they set out to expose.", "Clean moral victory leaving corrupt institutions untouched."),
        "beat5": ("Act 1", "hook", "Control -> Obsession", "INT. RAIN-LASHED GOTHAM ALLEY - NIGHT", "Sodium flare paints wet asphalt crimson. Boot crushes glass.", "Two years. Still watching.", "J_CUT", "Stark nocturnal monologue fragment sets noir dread."),
        "beat_long": ("Act 4", "dark_night", "Truth -> Bleakness", "INT. FLOODED POLICE ARCHIVE - NIGHT", "Flashlight sweeps damp ledgers. Detective drops the photograph onto wet concrete.", "Every badge in this precinct signed the same receipt, and my father held the pen. Burn the file—or join the line.", "L_CUT", "Hard-boiled systemic disillusionment in neo-noir register."),
        "dlg1": ("noir_cynicism", "L_CUT", 1.5, "Do not try to solve this corruption case because the powerful people will destroy you.", "Forget it. Rain washes nothing.", "Sparse fatalistic warning."),
        "dlg2": ("interrogation_trap", "HARD_CUT", 0.0, "I know that you were at the crime scene last night because your alibi is fake.", "Funny. Your shoes are still wet.", "Sharp observational trap."),
        "arc": ("PROTAGONIST", "Gravelly fatalistic minimalism, cynical metaphors", "Shadows don't lie. Witnesses do.", "Sparse weary precision vs corrupt official's smooth spin.", "Vengeful phantom", "Obsessive sleuth", "Compromised witness", "Broken avenger", "Reluctant beacon"),
    },
    {
        "style_code": "#Style 18",
        "awards_tags": "Modern Analog / 1970s-Emulated Prestige Craft",
        "rule1": ("Behavioral Subtext Over Plot Mechanics", "5_act", 2, "character", "Let character contradictions surface through messy overlapping pauses, flawed manners, and analog environment friction rather than neat plot exposition.", "Sterile exposition speeches summarizing theme."),
        "rule2": ("Ironic Period Americana & Slow Burn", "universal", 3, "tone", "Use period music, diners, boarding halls, and unhurried 35mm takes to let moral decay or lonely tenderness simmer before the snap.", "Hyper-cut music-video montage skipping human discomfort."),
        "beat5": ("Act 2", "standoff", "Mundane -> Mortal", "INT. DUSTY COUNTRY STORE - DAY", "Coin spins across scarred wood. Killer rests one palm over it.", "Call it. Right now.", "HARD_CUT", "Iconic analog minimalist menace in four words."),
        "beat_long": ("Act 5", "denouement", "Cynicism -> Grace", "EXT. SNOWY PREP CAMPUS - MORNING", "Breath plumes in pale winter sunlight. Teacher hands his flask across the sedan window.", "Half the men who taught you pride never survived their own winters. Drive west—and don't waste the second chance I couldn't take.", "L_CUT", "Bittersweet humanist analog warmth without sentimentality."),
        "dlg1": ("menacing_politeness", "HARD_CUT", 0.0, "I am going to flip this coin and if you guess wrong I will kill you.", "What's the most you ever lost?", "Chilling calm turning mundane wager lethal."),
        "dlg2": ("lonely_confession", "L_CUT", 1.8, "I pretend to hate all my students because I am afraid of failing at life.", "We're both stuck in snow.", "Wry period understatement carrying deep loneliness."),
        "arc": ("PROTAGONIST", "Sardonic lived-in cadence concealing bruised tenderness", "Read the syllabus. Keep warm.", "Dry literary wit vs privileged youth's arrogance.", "Bitter pedant", "Reluctant guardian", "Honest confessor", "Self-sacrificing shield", "Quietly liberated"),
    },
]


def seed_all_18_styles(db_path: Path | None = None) -> dict[str, int]:
    tax = json.loads(Path(settings.TAXONOMY_PATH).read_text(encoding="utf-8"))
    style_catalog = tax["style_catalog"]
    store = ScreenwriterVectorStore(db_path=db_path)

    counts = {"craft_rules": 0, "scene_beats": 0, "dialogue_micro_patterns": 0, "character_voice_arcs": 0}
    seen_codes: set[str] = set()

    for spec in STYLE_SPECS:
        code = spec["style_code"]
        seen_codes.add(code)
        family = style_catalog[code]["family"]
        style_name = style_catalog[code]["name"]
        num = code.replace("#Style", "").strip().zfill(2)
        base_meta = {
            "style_family": family,
            "style_code": code,
            "prestige_score": MASTERY_PRESTIGE,
            "awards_tags": spec["awards_tags"],
            "audience_rating": 8.6,
            "release_year": MASTERY_YEAR,
            "source": f"{SOURCE_TAG} ({style_name})",
        }

        # 2 Craft Rules
        for r_idx, r_key in enumerate(("rule1", "rule2"), 1):
            r_title, s_type, act_num, r_cat, r_text, r_anti = spec[r_key]
            store.upsert_craft_rule({
                "rule_code": f"MASTERY-S{num}-R{r_idx:02d}",
                "title": f"{style_name}: {r_title}",
                "structure_type": s_type,
                "act_number": act_num,
                "rule_category": r_cat,
                "rule_text": r_text,
                "anti_pattern": r_anti,
                **base_meta,
            })
            counts["craft_rules"] += 1

        # 2 Scene Beats (beat5 <= 14w, beat_long <= 42w)
        for b_idx, b_key in enumerate(("beat5", "beat_long"), 1):
            act_stage, n_func, v_shift, slug, action, dlg, trans, why = spec[b_key]
            metrics = count_dialogue_metrics(dlg)
            assert metrics["duration_tier"] != "over_limit", f"{code} {b_key} over 42w: {metrics}"
            if b_key == "beat5":
                assert metrics["word_count"] <= 14, f"{code} beat5 > 14w: {metrics}"
            store.upsert_scene_beat({
                "beat_code": f"MASTERY-S{num}-B{b_idx:02d}",
                "title": f"{style_name} {n_func.replace('_', ' ').title()}",
                "act_stage": act_stage,
                "narrative_function": n_func,
                "value_shift": v_shift,
                "duration_bucket": metrics["duration_tier"],
                "slugline": slug,
                "action_beat": action,
                "dialogue_sample": dlg,
                "transition_type": trans,
                "why_it_works": why,
                **base_meta,
            })
            counts["scene_beats"] += 1

        # 2 Dialogue Micro-Patterns (strict spoken_words(subtext) < spoken_words(verbose))
        for d_idx, d_key in enumerate(("dlg1", "dlg2"), 1):
            s_type, trans, lead, verbose, subtext, note = spec[d_key]
            vm = count_dialogue_metrics(verbose)
            sm = count_dialogue_metrics(subtext)
            assert sm["duration_tier"] != "over_limit"
            assert 0 < sm["word_count"] < vm["word_count"], f"{code} {d_key} not compressed: {sm['word_count']} >= {vm['word_count']}"
            store.upsert_dialogue_pattern({
                "pattern_code": f"MASTERY-S{num}-D{d_idx:02d}",
                "subtext_type": s_type,
                "duration_tier": sm["duration_tier"],
                "transition_type": trans,
                "audio_lead_seconds": lead,
                "verbose_before": verbose,
                "subtext_after": subtext,
                "craft_note": note,
                **base_meta,
            })
            counts["dialogue_micro_patterns"] += 1

        # 1 Character Voice Arc
        role, cadence, voice_dna, contrast, s1, s2, s3, s4, s5 = spec["arc"]
        store.upsert_character_voice_arc({
            "arc_code": f"MASTERY-S{num}-A01",
            "role_archetype": role,
            "cadence_signature": cadence,
            "voice_dna_example": voice_dna,
            "contrast_rule": contrast,
            "state_01": s1,
            "state_02": s2,
            "state_03": s3,
            "state_04": s4,
            "state_05": s5,
            **base_meta,
        })
        counts["character_voice_arcs"] += 1

    assert len(seen_codes) == 18, f"Expected 18 styles, got {len(seen_codes)}"
    return counts


if __name__ == "__main__":
    summary = seed_all_18_styles()
    logger.info("Seeded 18-Style Tier-0 Mastery: %s (total=%d)", summary, sum(summary.values()))
    print(json.dumps({"seeded": summary, "total": sum(summary.values())}, indent=2))

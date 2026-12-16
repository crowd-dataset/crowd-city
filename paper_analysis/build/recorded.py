"""Facts the Methods state that no input table holds. Each was read once from the record named beside it.

They describe how the footage was selected and reviewed before any table of this analysis existed.
"""
# The selection of footage took at most this many hours per locality (also in inputs/footage/selection_draw.json).
SELECTION_HOURS = 200
# 17 of the 1,000 listed localities have no analysed segment: only footage from other vehicle types than cars, or car
# footage without a detection file when the analysis started.
LOCALITIES_OTHER_VEHICLES = 8
LOCALITIES_NO_DETECTION_FILE = 9
# Segments with crossing candidates in all parts of the run; those left out are listed in
# inputs/footage/segments_left_out.txt.
CANDIDATE_SEGMENTS = 28025
SEGMENTS_LEFT_OUT = 461
# Manual review of the crossing rule: every crossing the rule counted in fully watched videos, and how many were real.
REVIEWED_VIDEOS = 6
REVIEWED_COUNTED = 244
REVIEWED_REAL = 244
# The GHSL urban centre population is the primary city size if at least this percentage of the localities is matched.
# Fixed before the matching was run.
GHSL_MATCH_RULE_PCT = 90

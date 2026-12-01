"""Which MOT16 sequences are used for what.

Three training sequences are held out from *all* training -- detector and
re-identification alike -- so that every number reported on them measures
generalisation rather than memory. They cover a static elevated camera
(MOT16-02, also the midterm sequence), a static street-level camera
(MOT16-09) and a moving camera (MOT16-11), as the test split does.
"""

TRAIN = ("MOT16-04", "MOT16-05", "MOT16-10", "MOT16-13")
VALIDATION = ("MOT16-02", "MOT16-09", "MOT16-11")
TEST = ("MOT16-01", "MOT16-03", "MOT16-06", "MOT16-07", "MOT16-08", "MOT16-12", "MOT16-14")

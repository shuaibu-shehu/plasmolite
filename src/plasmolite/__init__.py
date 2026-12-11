"""PlasmoLite: offline, phone-first malaria thick-smear microscopy assistant.

Research prototype. Not a medical device. No clinical claims.
"""

__version__ = "0.1.0"

CLASSES = ("parasite", "wbc")
SPECIES = ("Pf", "Pv")
WBC_PER_UL = 8000.0  # WHO convention used to convert parasites/WBC to parasites/uL

"""Shared method encodings for all v6-pb charts."""

# Use both hue and a distinct stroke/marker so coincident curves and grayscale
# prints can still be read against the same legend.
METHOD_STYLES = {
    "Muon": ("#191B18", (0, (5, 2.4)), "o"),
    "SignMuon": ("#8E3486", "-", "^"),
    "MuonUSign": ("#227F43", (0, (8, 2.2)), "v"),
    "MuonSign": ("#B86206", (0, (6, 2, 1.2, 2)), "D"),
    "EF21-MuonUSign": ("#087D83", (0, (3, 1.4, 1, 1.4)), "s"),
    "EF21-MuonSign": ("#2654B7", (2.5, (2.5, 1.4)), "*"),
    "EF21-SignMuon": ("#C0323F", (0, (1.8, 1.15, 1.8, 2.4)), "h"),
    "SignSGD": ("#626D73", ":", "P"),
}

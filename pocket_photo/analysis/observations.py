"""Positions read off the reference photo by eye, used to start the tracing.

These only tell the tracer which line is which. The final geometry comes from
sub-pixel measurements of the photo, not from these rounded values.

Strands are numbered by strobe flash, from the upper left (0) down the left
side, around the bottom corner (32) and away to the right (62).
"""

import numpy as np

from pocket_photo.arrays import FloatArray

#: Where each strand ends: the tip of every rung and tick. The first two and
#: the last eleven lie outside the frame and continue the neighbouring spacing.
STRAND_TIPS: tuple[tuple[int, int], ...] = (
    (292, -78), (316, -35), (340, 8), (363, 50), (389, 93), (413, 137), (437, 180),
    (461, 222), (485, 265), (511, 308), (535, 351), (559, 394), (583, 436), (607, 478),
    (631, 519), (655, 560), (680, 601), (704, 642), (728, 683), (751, 723), (775, 763),
    (798, 802), (822, 841), (845, 880), (868, 919), (891, 957), (914, 995), (937, 1033),
    (960, 1071), (983, 1108), (1006, 1145), (1028, 1182), (1052, 1218), (1083, 1235),
    (1122, 1224), (1162, 1210), (1203, 1195), (1245, 1181), (1288, 1167), (1334, 1153),
    (1381, 1137), (1430, 1121), (1478, 1105), (1530, 1087), (1584, 1070), (1640, 1051),
    (1697, 1030), (1761, 1010), (1824, 990), (1890, 967), (1958, 945), (2028, 922),
    (2100, 899), (2172, 876), (2244, 853), (2316, 830), (2388, 807), (2460, 784),
    (2532, 761), (2604, 738), (2676, 715), (2748, 692), (2820, 669),
)  # fmt: skip

#: Two neighbouring strands on the left, listed from the tip upwards.
LEFT_GUIDES: dict[int, tuple[tuple[int, int], ...]] = {
    26: (
        (913, 997), (871, 1046), (821, 1085), (762, 1109), (699, 1115), (647, 1079),
        (612, 1026), (593, 965), (584, 902), (578, 838), (573, 774), (566, 711), (558, 647),
        (549, 584), (541, 520), (533, 457), (525, 393), (514, 330), (498, 268), (477, 208),
        (449, 150), (416, 95), (381, 42), (346, -12), (313, -66), (280, -121), (247, -176),
        (213, -230),
    ),
    27: (
        (937, 1033), (896, 1082), (847, 1123), (789, 1149), (726, 1155), (676, 1116),
        (643, 1061), (626, 1000), (618, 936), (613, 872), (608, 809), (602, 745), (595, 681),
        (588, 618), (581, 554), (575, 490), (569, 427), (559, 363), (545, 301), (525, 240),
        (498, 182), (466, 126), (431, 72), (396, 19), (363, -36), (329, -90), (296, -145),
        (261, -199),
    ),
}  # fmt: skip

#: Two neighbouring strands on the right, listed from the tip upwards.
RIGHT_GUIDES: dict[int, tuple[tuple[int, int], ...]] = {
    42: (
        (1479, 1105), (1444, 1159), (1396, 1201), (1334, 1207), (1274, 1187), (1229, 1143),
        (1197, 1088), (1166, 1032), (1143, 972), (1128, 910), (1119, 847), (1112, 783),
        (1107, 720), (1103, 656), (1101, 592), (1101, 528), (1103, 464), (1107, 400),
        (1110, 336), (1111, 272), (1109, 208), (1103, 144), (1090, 82), (1075, 19),
        (1057, -42), (1040, -104), (1023, -165), (1006, -227),
    ),
    43: (
        (1529, 1089), (1495, 1143), (1445, 1183), (1383, 1189), (1322, 1170), (1277, 1127),
        (1243, 1072), (1211, 1017), (1185, 958), (1169, 896), (1159, 833), (1152, 770),
        (1147, 706), (1143, 642), (1141, 578), (1142, 514), (1144, 450), (1149, 386),
        (1154, 322), (1157, 259), (1158, 195), (1154, 131), (1145, 67), (1132, 5),
        (1115, -57), (1097, -119), (1078, -180), (1058, -240),
    ),
}  # fmt: skip

#: Last strand before the hand changed direction at the bottom corner.
CORNER_STROBE = 32

#: The strand that is followed from the left near its tip and from the right above.
JOINT_STROBE = 37


def strand_tips() -> FloatArray:
    """Return the observed tips as a (strobes, 2) array."""
    return np.array(STRAND_TIPS, np.float64)

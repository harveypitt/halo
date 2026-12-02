COCO_VERSION = "coco-2017"
COCO_CATEGORIES = dict(
    zip(
        (
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            27,
            28,
            31,
            32,
            33,
            34,
            35,
            36,
            37,
            38,
            39,
            40,
            41,
            42,
            43,
            44,
            46,
            47,
            48,
            49,
            50,
            51,
            52,
            53,
            54,
            55,
            56,
            57,
            58,
            59,
            60,
            61,
            62,
            63,
            64,
            65,
            67,
            70,
            72,
            73,
            74,
            75,
            76,
            77,
            78,
            79,
            80,
            81,
            82,
            84,
            85,
            86,
            87,
            88,
            89,
            90,
        ),
        (
            "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|fire hydrant|"
            "stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|elephant|bear|zebra|giraffe|"
            "backpack|umbrella|handbag|tie|suitcase|frisbee|skis|snowboard|sports ball|kite|baseball bat|"
            "baseball glove|skateboard|surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|"
            "bowl|banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|chair|couch|"
            "potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|keyboard|cell phone|microwave|"
            "oven|toaster|sink|refrigerator|book|clock|vase|scissors|teddy bear|hair drier|toothbrush"
        ).split("|"),
        strict=True,
    )
)
MEVA_FROM_COCO = {
    "1": "person",
    "2": "bike",
    "3": "vehicle",
    "4": "vehicle",
    "6": "vehicle",
    "8": "vehicle",
    "41": "bike",
}

ACTIVITIES = tuple(
    """
person_opens_facility_door person_closes_facility_door person_enters_scene_through_structure
person_exits_scene_through_structure person_opens_vehicle_door person_closes_vehicle_door
person_enters_vehicle person_exits_vehicle person_opens_trunk person_closes_trunk person_loads_vehicle
person_unloads_vehicle person_talks_to_person person_talks_on_phone person_texts_on_phone
person_rides_bicycle vehicle_turns_left vehicle_turns_right vehicle_makes_u_turn person_sits_down
person_stands_up person_reads_document person_transfers_object person_picks_up_object
person_puts_down_object person_carries_heavy_object hand_interacts_with_person person_embraces_person
person_purchases person_interacts_with_laptop vehicle_stops vehicle_starts vehicle_reverses
vehicle_picks_up_person vehicle_drops_off_person person_abandons_package person_steals_object
""".split()
)


def class_catalog(mode, definitions=None):
    if mode == "coco" and definitions is None:
        return {str(identifier): name for identifier, name in COCO_CATEGORIES.items()}
    if (
        mode == "custom"
        and isinstance(definitions, dict)
        and definitions
        and all(
            isinstance(key, str) and key.strip() and isinstance(value, str) and value.strip()
            for key, value in definitions.items()
        )
    ):
        return dict(definitions)
    raise ValueError("choose coco without overrides or custom with nonempty class definitions")

"""Within-subject ULTra speed hypothesis experiments."""

# SHA-256 before and after sharing the trainers and archiving the exploratory models.
# Use these pairs only to read finished experiments. New runs always hash the live files.
_SOURCE_REVISIONS = {
    'src/ultra_speed_decoding/gtca_ablation_models.py': (
        '6a3549c64d4c1ef3496420192eb460701f8946f21c4e4fe01fbe92dbc72361e3',
        '3d283b2ca2b7f40e4e54ab053c660653f7430af2596ae4eeab09431fa6853f9b',
    ),
    'src/ultra_speed_decoding/additional_models.py': (
        'b8cd1dd9fc6ba2164db22f740f1bfd7a488bf8047b1f9e1dc409f1bd49228aeb',
        '6a21e05af4f3ca3f2f47d7fa890a3cadb058e448e53630b8dc197aae3ddd25f3',
    ),
    'src/ultra_speed_decoding/control_models.py': (
        '560df041baf5fd0663df725daeae656ae4e536c138fe460b2432f6eefc197b79',
        '543abaa8bd6bf278ed5cfd67df0c7f01ef8cc89a04d0f2aa91344a06e352ae30',
    ),
    'src/ultra_speed_decoding/raw_ablation.py': (
        'e73ac22ff54a3e60375afd156da518eb1e1efa79383b8009fd8fa0f2729e7063',
        'cc11703d826af0e4d5b378ae197bee6e707fa8799a87e139868f5b4d57c0f888',
    ),
    'src/ultra_speed_decoding/extended_evaluation.py': (
        '8a3f56aec594f25eb2750a33b7c227b45a9149d2cb39500ca3ce21a76e549746',
        '58ae88e74ccfad8e8afb7d0d4f1f34a82031ba7fe30672bf27ffb575fca310a3',
    ),
    'src/ultra_speed_decoding/gtca_loss_evaluation.py': (
        '5ff34e6868f2938aafc54942f6494976f8ba37683a9d2c269aec5494500dfceb',
        '4feb457c262818f65ccbf15c7fa4255839d09a0d15a2884f94addc270d0e7cd8',
    ),
    'src/ultra_speed_decoding/raw_sat.py': (
        'e9ce7ddebd0fb0983db834f2177e24cdc2ac5d9c1aaa12d1dfbee0e49481678d',
        'cc5cf18c0b545a8e57c95a2cbe2951d9dcbf33670b60d82c78d48d0f18ab7f71',
    ),
    'src/ultra_speed_decoding/raw_sat_study.py': (
        '808f24f6bcebb02c41f6e061b94c124341ba9f184b9d9a0677303c67cc512b4f',
        '3917c8ab93ae5ae23d8e3207e20be20773bb7a2ac5524d6c4f77ada69c2d80ec',
    ),
}


def previous_sources(current):
    """Return the complete pre-refactor signature only for the verified successor files."""
    previous = current.copy()
    for name, (before, after) in _SOURCE_REVISIONS.items():
        if name in current:
            if current[name] != after:
                return None
            previous[name] = before
    return previous


def matches_sources(saved, current):
    """Accept one complete revision, never a mixture of old and new sources."""
    return saved == current or (saved is not None and saved == previous_sources(current))

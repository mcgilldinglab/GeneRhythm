"""Seed-only copies of the native scSTEM jar; never modify the archived jar.

STEM_DataSet hard-codes its candidate and permutation RNG seeds. Replace only
the exact Java constant-pool entries, leaving settings and algorithm bytecode
unchanged. The separate 2211 K-means seed is deliberately not changed.
"""
import hashlib
import struct
import zipfile
from pathlib import Path


def seeded_scstem_jar(source: Path, destination: Path, seed: int):
    if Path(source).resolve() == Path(destination).resolve():
        raise ValueError('Refuse to overwrite the native jar')
    if not 0 <= seed < 2**31 - 1:
        raise ValueError('seed must be a nonnegative signed 32-bit integer')
    target = 'edu/cmu/cs/sb/stem/STEM_DataSet.class'
    replacements = {3733246: seed, 9873287: seed + 1}
    changed = {}
    with zipfile.ZipFile(source) as zin:
        data = bytearray(zin.read(target))
        if data[:4] != b'\xca\xfe\xba\xbe':
            raise ValueError('Invalid Java class')
        count = struct.unpack_from('>H', data, 8)[0]
        offset, index = 10, 1
        while index < count:
            tag = data[offset]; offset += 1
            if tag == 1:
                size = struct.unpack_from('>H', data, offset)[0]
                offset += 2 + size
            elif tag in (3, 5):
                fmt = '>i' if tag == 3 else '>q'
                value = struct.unpack_from(fmt, data, offset)[0]
                if value in replacements:
                    struct.pack_into(fmt, data, offset, replacements[value])
                    changed[value] = changed.get(value, 0) + 1
                offset += 4 if tag == 3 else 8
                if tag == 5: index += 1
            elif tag in (4, 6):
                offset += 4 if tag == 4 else 8
                if tag == 6: index += 1
            elif tag in (7, 8, 16, 19, 20): offset += 2
            elif tag in (9, 10, 11, 12, 17, 18): offset += 4
            elif tag == 15: offset += 3
            else: raise ValueError(f'Unsupported Java constant tag {tag}')
            index += 1
        if changed != {3733246: 1, 9873287: 1}:
            raise ValueError(f'Expected exactly two native RNG constants: {changed}')
        with zipfile.ZipFile(destination, 'w') as zout:
            for info in zin.infolist():
                zout.writestr(info, bytes(data) if info.filename == target else zin.read(info.filename))
    return {'seed': seed, 'candidate_seed': seed, 'permutation_seed': seed + 1,
            'original_constants': [3733246, 9873287], 'modified_class': target,
            'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
            'seeded_jar_sha256': hashlib.sha256(Path(destination).read_bytes()).hexdigest()}

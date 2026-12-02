"""Build the binary32-safe headers for the pinned CWIDA/ALP revision.

Usage: python alp_f32_headers.py UPSTREAM_INCLUDE OUTPUT_INCLUDE
"""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


REVISION = "31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce"
UPSTREAM_DIGEST = "5ef8300e68ba0f568b4d74b0b832518cdb324c563c12a8dcd3f9014218dfecf6"


def read_headers(root):
    return {f.relative_to(root).as_posix(): f.read_bytes().replace(b"\r\n", b"\n")
            for f in root.rglob("*") if f.is_file()}


def digest(headers):
    h = sha256()
    for name, data in sorted(headers.items()):
        h.update(name.encode() + b"\0" + sha256(data).digest())
    return h.hexdigest()


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Expected one occurrence of: " + old)
    return text.replace(old, new)


def build(source, destination, variant="simd-friendly"):
    source, destination = source.resolve(), destination.resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("The upstream and output include trees must be separate")
    kernels = {
        "fastlanes_ffor.cpp": "26de38c080f7936f21bf95f8eab9e2eea0e69ffba0c30dbb4d1b3ff005a0fafa",
        "fastlanes_unffor.cpp": "29835cad8de080df62adb9367c7ca301cbd897080b2c275e19833884aa65d2f9",
        "fastlanes_generated_ffor.cpp": "0dfdd1757675bec963a19d1ba9b392ac097a655c35dd2cbd52bc996eac51c95c",
        "fastlanes_generated_unffor.cpp": "e0a15e0c8ac8fea96d0aabc14c48451e679491fca1e412e54f4faac2c121b5ca",
    }
    for name, expected in kernels.items():
        data = (source.parent / "src" / name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"{name} differs from CWIDA/ALP {REVISION}")
    headers = read_headers(source)
    if digest(headers) != UPSTREAM_DIGEST:
        raise ValueError(f"Input headers differ from CWIDA/ALP {REVISION}")
    enc = headers["alp/encoder.hpp"].decode()
    enc = replace_once(enc, "for (int8_t factor_idx = exp_ref; factor_idx >= 0; factor_idx--) {", """// binary32 provides factors 10^0..10^9 and exponents 10^0..10^10.
            int8_t first_factor = exp_ref;
            if constexpr (std::is_same_v<PT, float>) {
                first_factor = std::min<int8_t>(first_factor, std::size(Constants<PT>::FACT_ARR) - 1);
            }
            for (int8_t factor_idx = first_factor; factor_idx >= 0; factor_idx--) {""")
    old = """if constexpr (SAFE) {
			if (is_impossible_to_encode(tmp_encoded_value)) { return ENCODING_UPPER_LIMIT; }
		}
		tmp_encoded_value = tmp_encoded_value + Constants<PT>::MAGIC_NUMBER - Constants<PT>::MAGIC_NUMBER;
		return static_cast<ST>(tmp_encoded_value);"""
    enc = replace_once(enc, old, """if constexpr (std::is_same_v<PT, float>) {
            // Preserve binary32 magic rounding, then check the *rounded* cast operand.
            const float rounded = tmp_encoded_value + Constants<PT>::MAGIC_NUMBER - Constants<PT>::MAGIC_NUMBER;
            bool valid = rounded >= -0x1p31f && rounded < 0x1p31f;
            if constexpr (SAFE) {
                valid = valid && !(tmp_encoded_value == 0.0f && std::signbit(tmp_encoded_value));
            }
            // Mask before conversion so even a speculative vector conversion is in range.
            const ST encoded = static_cast<ST>(valid ? rounded : 0.0f);
            return valid ? encoded : std::numeric_limits<ST>::max();
        } else {
            """ + old + """
        }""")
    dec = headers["alp/decoder.hpp"].decode()
    old = "const PT decoded_value = encoded_value * Constants<PT>::FACT_ARR[factor] * Constants<PT>::FRAC_ARR[exponent];"
    dec = replace_once(dec, old, """if constexpr (std::is_same_v<PT, float>) {
            // Exact product (|int32 * 10^9| fits int64), then the original float rounding.
            const int64_t product = static_cast<int64_t>(encoded_value) * Constants<PT>::FACT_ARR[factor];
            return static_cast<float>(product) * Constants<PT>::FRAC_ARR[exponent];
        }
        """ + old)
    if variant == "simd-friendly":
        # For f<=9, int32 * 5^f has at most 52 significant bits. Multiplying
        # by the remaining 2^f is exact, so binary64 holds the exact integer
        # product. AVX2 supports int32 -> double -> float vector conversion.
        dec = replace_once(dec,
            "const int64_t product = static_cast<int64_t>(encoded_value)",
            "const double product = static_cast<double>(encoded_value)")
        # Keep the same predicate and INT_MAX sentinel using integer masks.
        # 0x4f000000 is +2^31 and 0xcf000000 is the valid endpoint -2^31.
        enc = "#include <cstring>\n" + replace_once(enc, """bool valid = rounded >= -0x1p31f && rounded < 0x1p31f;
            if constexpr (SAFE) {
                valid = valid && !(tmp_encoded_value == 0.0f && std::signbit(tmp_encoded_value));
            }
            // Mask before conversion so even a speculative vector conversion is in range.
            const ST encoded = static_cast<ST>(valid ? rounded : 0.0f);
            return valid ? encoded : std::numeric_limits<ST>::max();""", """uint32_t word;
            std::memcpy(&word, &rounded, sizeof(word));
            bool valid = ((word & 0x7fffffffu) < 0x4f000000u) | (word == 0xcf000000u);
            if constexpr (SAFE) {
                uint32_t original;
                std::memcpy(&original, &tmp_encoded_value, sizeof(original));
                valid = valid & (original != 0x80000000u);
            }
            const uint32_t mask = 0u - static_cast<uint32_t>(valid);
            word &= mask;
            float guarded;
            std::memcpy(&guarded, &word, sizeof(guarded));
            return static_cast<int32_t>(guarded) | static_cast<int32_t>(~mask & 0x7fffffffu);""")
    headers["alp/encoder.hpp"] = enc.encode()
    headers["alp/decoder.hpp"] = dec.encode()

    build_id = digest(headers)
    marker = "alp_f32_build_id.hpp"
    marker_contents = f'#pragma once\n#define ALP_F32_BUILD_ID "{build_id}"\n'.encode()
    if destination.is_dir() and read_headers(destination) == headers:
        # Upgrade an identical, already generated tree which predates the marker.
        with TemporaryDirectory(dir=destination.parent) as tmp:
            staged_marker = Path(tmp) / marker
            staged_marker.write_bytes(marker_contents)
            staged_marker.replace(destination / marker)
    headers[marker] = marker_contents

    def matches():
        return destination.is_dir() and read_headers(destination) == headers

    if not matches():
        if destination.exists():
            raise ValueError(f"Output directory already exists with different contents: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as tmp:
            staged = Path(tmp) / "include"
            for name, data in headers.items():
                f = staged / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(data)
            try:
                staged.rename(destination)
            except OSError:
                if not matches():
                    raise
    print(f"{REVISION} binary32-safe {variant} include SHA-256 {build_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream_include", type=Path)
    parser.add_argument("output_include", type=Path)
    parser.add_argument("--variant", choices=("simd-friendly", "exact"), default="simd-friendly")
    args = parser.parse_args()
    build(args.upstream_include, args.output_include, args.variant)

import json
import struct
import sys

GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 30: "BF16",
}
GGML_TYPE_BYTES = {0: 4, 1: 2, 24: 1, 25: 2, 26: 4, 27: 8, 28: 8, 30: 2}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def read_val(f, t):
    if t == 0:
        return struct.unpack("<B", f.read(1))[0]
    if t == 1:
        return struct.unpack("<b", f.read(1))[0]
    if t == 2:
        return struct.unpack("<H", f.read(2))[0]
    if t == 3:
        return struct.unpack("<h", f.read(2))[0]
    if t == 4:
        return struct.unpack("<I", f.read(4))[0]
    if t == 5:
        return struct.unpack("<i", f.read(4))[0]
    if t == 6:
        return struct.unpack("<f", f.read(4))[0]
    if t == 7:
        return bool(struct.unpack("<B", f.read(1))[0])
    if t == 8:
        return read_str(f)
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        cnt = struct.unpack("<Q", f.read(8))[0]
        return [read_val(f, et) for _ in range(cnt)]
    if t == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if t == 11:
        return struct.unpack("<q", f.read(8))[0]
    if t == 12:
        return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"Unknown kv type {t}")


def inspect(path):
    with open(path, "rb") as f:
        magic = f.read(4).decode("ascii")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        kvs = {}
        for _ in range(n_kv):
            k = read_str(f)
            vt = struct.unpack("<I", f.read(4))[0]
            kvs[k] = read_val(f, vt)
        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            tt = struct.unpack("<I", f.read(4))[0]
            off = struct.unpack("<Q", f.read(8))[0]
            n_el = 1
            for d in dims:
                n_el *= d
            nbytes = n_el * GGML_TYPE_BYTES[tt] if tt in GGML_TYPE_BYTES else None
            tensors.append({
                "name": name,
                "dims": dims,
                "dtype": GGML_TYPES.get(tt, str(tt)),
                "type_id": tt,
                "n_elements": n_el,
                "nbytes": nbytes,
                "offset": off,
            })
        align = kvs.get("general.alignment", 32)
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align
        loop_info = None
        for t in tensors:
            if t["name"] == "loop.info.weight":
                f.seek(data_start + t["offset"])
                loop_info = list(struct.unpack(f"<{t['n_elements']}f", f.read(4 * t["n_elements"])))
    return {
        "path": path,
        "magic": magic,
        "version": ver,
        "n_tensors": n_tensors,
        "kv": kvs,
        "loop_info_values": loop_info,
        "total_tensor_bytes": sum(t["nbytes"] or 0 for t in tensors),
        "tensors": tensors,
    }


if __name__ == "__main__":
    data = inspect(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == "--summary":
        print(json.dumps({k: v for k, v in data.items() if k != "tensors"}, indent=2))
        print(f"Tensors ({len(data['tensors'])}):")
        for t in data["tensors"]:
            print(f"  {t['name']:44s} dims={str(t['dims']):22s} dtype={t['dtype']:4s} bytes={t['nbytes']}")
    else:
        print(json.dumps(data, indent=2))

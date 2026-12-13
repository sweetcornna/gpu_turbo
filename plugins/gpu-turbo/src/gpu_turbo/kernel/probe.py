import csv
import re

_DEVICE_UUID = re.compile(r"(?:GPU|NPU)-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*")
_NPU_CHIP_UUID = re.compile(r"NPU-(\d+)-(\d+)-(\d+)")
_BAD_NAMES = (None, "", "[N/A]", "[Not Supported]", "NA", "-")
_SLASH_PAIR = re.compile(r"([^\s/]+)\s*/\s*([^\s/]+)")
_BORDER = re.compile(r"^\+[-=+ ]+\+$")


def _valid_uuid(uuid):
    return uuid is not None and _DEVICE_UUID.fullmatch(uuid) is not None


def _npu_uuid(npu_id, chip_id, logic_id):
    if npu_id is not None and chip_id is not None and logic_id is not None:
        return "NPU-%d-%d-%d" % (npu_id, chip_id, logic_id)
    if logic_id is not None:
        return "NPU-%d" % logic_id
    return None


def _fields(line):
    try:
        return [s.strip() for s in next(csv.reader([line], skipinitialspace=True, strict=True))]
    except csv.Error:
        # 损坏的 CSV 仍可能保有卡号或 UUID。
        return [s.strip() for s in line.split(",", 2)[:2]]


def _number(text):
    return int(text) if text.isascii() and text.isdecimal() else None


def _apps(text):
    samples, bad = {}, set()
    for line in text.splitlines():
        if not line.strip():
            continue
        fields = _fields(line)
        uuid = fields[0]
        if len(fields) != 3:
            bad.add(uuid)
            continue
        pid, used = map(_number, fields[1:])
        if pid is None or used is None:
            bad.add(uuid)
            continue
        samples[uuid, pid] = used
    return samples, bad


def _pmon(text):
    values = {}
    for line in (text or "").splitlines():
        fields = line.split()
        if len(fields) >= 4:
            index, pid = map(_number, fields[:2])
            if index is not None and pid is not None:
                values[index, pid] = _number(fields[3])
    return values


def parse_gpus(apps1, gpu, apps2, pmon, previous=()):
    first, bad_first = _apps(apps1 or "")
    second, bad_second = _apps(apps2 or "")
    bad = bad_first | bad_second
    utils = _pmon(pmon)
    by_index = {g["index"]: g for g in previous}
    by_uuid = {g["uuid"]: g for g in previous}
    cards = {}
    for line in (gpu or "").splitlines():
        if not line.strip():
            continue
        fields = _fields(line)
        uuid = fields[1] if len(fields) > 1 else None
        index = _number(fields[0])
        valid_index = index is not None
        if not valid_index:
            if uuid not in by_uuid:
                continue
            index = by_uuid[uuid]["index"]
        valid_uuid = _valid_uuid(uuid)
        name = fields[2] if len(fields) > 2 else None
        numbers = list(map(_number, fields[3:])) if len(fields) == 7 else [None] * 4
        total, used, free, util = numbers
        healthy = (valid_index and index not in cards and valid_uuid and name not in _BAD_NAMES
                   and "�" not in line and None not in numbers and total > 0
                   and used + free <= total and util <= 100)
        if not valid_uuid:
            uuid = by_index[index]["uuid"] if index in by_index else None
        cards[index] = dict(index=index, uuid=uuid, name=name,
                            total_mib=total or None, used_mib=used, free_mib=free, util=util,
                            healthy=healthy and uuid not in bad and apps1 is not None and apps2 is not None)
    return _complete_cards(cards, by_index, by_uuid, first, second, utils)


def _complete_cards(cards, by_index, by_uuid, first, second, utils):
    """Preserve missing leases and join paired process samples for both backends."""
    seen = {}
    for card in cards.values():
        uuid = card["uuid"]
        if uuid in seen:
            seen[uuid]["healthy"] = card["healthy"] = False
        seen[uuid] = card
    for index, old in by_index.items():
        if index not in cards and old["uuid"] not in seen:
            cards[index] = dict(index=index, uuid=old["uuid"], name=old["name"], total_mib=old["total_mib"],
                                used_mib=None, free_mib=None, util=None, healthy=False)
        elif index in cards and cards[index]["uuid"] == old["uuid"] and cards[index]["total_mib"] is None:
            cards[index]["total_mib"] = old["total_mib"]

    # A process seen on just one side of a sample cannot offset a reservation.
    apps = {}
    for key in sorted(first.keys() | second.keys()):
        uuid, pid = key
        apps.setdefault(uuid, []).append((pid, min(first.get(key, 0), second.get(key, 0))))
    for index, card in cards.items():
        card["drain_job"] = by_uuid.get(card["uuid"], {}).get("drain_job")
        card["apps"] = [dict(pid=pid, used_mib=used, util=utils.get((index, pid)))
                        for pid, used in apps.get(card["uuid"], ())]
    return [cards[i] for i in sorted(cards)]


def _pipe_cells(line):
    stripped = line.strip()
    if len(stripped) >= 2 and stripped[0] == "|" and stripped[-1] == "|":
        return [c.strip() for c in stripped[1:-1].split("|")]
    return None


def _parse_npu_map(text):
    if text is None:
        return [], False
    if not text.strip():
        return [], True
    entries = []
    has_phy = False
    seen_header = False
    seen_logic = {}
    seen_chip = {}
    ok = True
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower()
        if "npu" in low and "chip" in low and "logic" in low:
            seen_header = True
            if "phy-id" in low or "phy_id" in low:
                has_phy = True
            continue
        tokens = line.split()
        if len(tokens) < 4:
            ok = False
            continue
        npu_id = _number(tokens[0])
        chip_id = _number(tokens[1])
        logic_id = _number(tokens[2])
        phy_column = len(tokens) >= 5 and (has_phy or _number(tokens[3]) is not None)
        name = " ".join(tokens[4:] if phy_column else tokens[3:])
        if tokens[2] == "-" and name.lower() in ("mcu", "nic", "switch"):
            continue
        if logic_id is None:
            ok = False
            continue
        corrupt = ("\ufffd" in raw or name in _BAD_NAMES
                   or (npu_id is None and tokens[0] != "-")
                   or (chip_id is None and tokens[1] != "-"))
        entry = dict(npu_id=npu_id, chip_id=chip_id, logic_id=logic_id,
                     uuid=_npu_uuid(npu_id, chip_id, logic_id), name=name, corrupt=corrupt)
        if logic_id in seen_logic:
            seen_logic[logic_id]["corrupt"] = True
            entry["corrupt"] = True
            ok = False
        else:
            seen_logic[logic_id] = entry
        if npu_id is not None and chip_id is not None:
            chip_key = (npu_id, chip_id)
            if chip_key in seen_chip:
                seen_chip[chip_key]["corrupt"] = True
                entry["corrupt"] = True
                ok = False
            else:
                seen_chip[chip_key] = entry
        entries.append(entry)
    if not entries and not seen_header:
        ok = False
    return entries, ok


def _parse_npu_info(text):
    if text is None:
        return {}, {}, [], {}, set(), False
    if not text.strip():
        return {}, {}, [], {}, set(), True
    devs, devs_by_phy, devs_order = {}, {}, []
    apps, bad = {}, set()
    state = "init"
    seen_device_header = False
    block = []
    pid_col, mem_col, expected_proc_cols = 1, -1, 4
    ok = True

    def flush_block():
        nonlocal ok
        if not block:
            return
        lines = list(block)
        block.clear()
        if len(lines) != 2:
            ok = False
            return
        line1, line2 = lines
        c1, c2 = _pipe_cells(line1), _pipe_cells(line2)
        if not c1 or not c2 or len(c1) < 3 or len(c2) < 3:
            ok = False
            return
        corrupt = "\ufffd" in line1 or "\ufffd" in line2
        npu_parts = c1[0].split(None, 1)
        npu_id = _number(npu_parts[0]) if npu_parts else None
        name = npu_parts[1].strip() if len(npu_parts) == 2 else None
        health = c1[1].strip()
        chip_parts = c2[0].split()
        chip_id = _number(chip_parts[0]) if chip_parts else None
        phy_id = _number(chip_parts[1]) if len(chip_parts) >= 2 else None
        if len(chip_parts) >= 2 and phy_id is None and chip_parts[1] != "-":
            corrupt = True
        m_parts = c2[2].strip().split(None, 1)
        util = _number(m_parts[0]) if m_parts else None
        remainder = m_parts[1] if len(m_parts) == 2 else ""
        matches = list(_SLASH_PAIR.finditer(remainder))
        trailing = remainder[matches[-1].end():].strip() if matches else remainder.strip()
        used = total = free = None
        if matches and not trailing:
            parsed = [(_number(m.group(1)), _number(m.group(2))) for m in matches]
            last_u, last_t = parsed[-1]
            if (len(parsed) >= 2 and last_u == 0 and last_t == 0
                    and parsed[0][0] is not None and parsed[0][1] is not None and parsed[0][1] > 0):
                used, total = parsed[0]
            else:
                used, total = last_u, last_t
        if used is not None and total is not None and total > 0 and 0 <= used <= total:
            free = total - used
        else:
            used = total = free = None
        healthy = (not corrupt and npu_id is not None and chip_id is not None
                   and health.upper() == "OK" and util is not None and 0 <= util <= 100
                   and total is not None and used is not None and free is not None)
        dev = dict(npu_id=npu_id, chip_id=chip_id, phy_id=phy_id, name=name, health=health,
                   util=util, total_mib=total, used_mib=used, free_mib=free, healthy=healthy)
        if npu_id is not None and chip_id is not None:
            if (npu_id, chip_id) in devs:
                bad.add((npu_id, chip_id))
            devs[(npu_id, chip_id)] = dev
        else:
            ok = False
        if phy_id is not None:
            devs_by_phy[phy_id] = dev
        devs_order.append(dev)

    def parse_proc_row(raw, cells):
        if pid_col == 1:
            head = cells[0].split()
            npu_id = _number(head[0]) if head else None
            chip_id = _number(head[1]) if len(head) >= 2 else (0 if len(head) == 1 and npu_id is not None else None)
            if len(head) > 2:
                npu_id = chip_id = None
        elif pid_col >= 2 and len(cells) >= 2:
            npu_id = _number(cells[0])
            chip_id = _number(cells[1])
        else:
            npu_id = chip_id = None
        key_chip = (npu_id, chip_id) if npu_id is not None and chip_id is not None else None
        if "\ufffd" in raw or len(cells) != expected_proc_cols or key_chip is None:
            bad.add(key_chip)
            return
        pid = _number(cells[pid_col])
        used = _number(cells[mem_col])
        if pid is None or used is None:
            bad.add(key_chip)
            return
        k = (npu_id, chip_id, pid)
        apps[k] = apps.get(k, 0) + used

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if _BORDER.match(line):
            if state == "device_header" and "=" in line:
                state = "devices"
            elif state == "devices":
                flush_block()
            elif state == "process_header":
                state = "processes"
            continue
        cells = _pipe_cells(raw)
        if cells is None:
            if state == "devices":
                flush_block()
                ok = False
            elif state == "processes":
                bad.add(None)
                ok = False
            continue
        low = [c.lower() for c in cells]
        if any("process id" in c for c in low):
            flush_block()
            pid_col = next(i for i, c in enumerate(low) if "process id" in c)
            mem_cols = [i for i, c in enumerate(low) if "memory" in c]
            mem_col = mem_cols[-1] if mem_cols else len(cells) - 1
            expected_proc_cols = len(cells)
            state = "process_header"
            continue
        if state == "init":
            if len(cells) >= 2 and "health" in low[1]:
                seen_device_header = True
                state = "device_header"
            continue
        if state == "device_header":
            continue
        if state == "devices":
            if len(block) == 2:
                flush_block()
            block.append(raw)
            continue
        if state == "process_header":
            state = "processes"
        if state == "processes":
            if "no running processes" in line.lower():
                continue
            parse_proc_row(raw, cells)

    flush_block()
    if not seen_device_header:
        ok = False
    return devs, devs_by_phy, devs_order, apps, bad, ok


def npu_empty(info_m, info1, info2):
    if info_m is None or info1 is None or info2 is None:
        return False
    entries, map_ok = _parse_npu_map(info_m)
    devs1, _, _, _, bad1, ok1 = _parse_npu_info(info1)
    devs2, _, _, _, bad2, ok2 = _parse_npu_info(info2)
    return map_ok and ok1 and ok2 and not entries and not devs1 and not devs2 and not bad1 and not bad2


def parse_npus(info_m, info1, info2, previous=()):
    entries, _ = _parse_npu_map(info_m)
    devs1, phy1, order1, apps1, bad1, _ = _parse_npu_info(info1)
    devs2, phy2, order2, apps2, bad2, _ = _parse_npu_info(info2)
    bad = bad1 | bad2
    by_index = {g["index"]: g for g in previous}
    by_uuid = {g["uuid"]: g for g in previous}
    chip_to_uuid = {}
    for entry in entries:
        if entry["npu_id"] is not None and entry["chip_id"] is not None and entry["uuid"] is not None:
            chip_to_uuid[(entry["npu_id"], entry["chip_id"])] = entry["uuid"]
    for g in previous:
        m = _NPU_CHIP_UUID.fullmatch(g["uuid"] or "")
        if m:
            chip_to_uuid.setdefault((int(m.group(1)), int(m.group(2))), g["uuid"])

    def find_dev(entry, devs, by_phy, order):
        if entry["npu_id"] is not None and entry["chip_id"] is not None:
            return devs.get((entry["npu_id"], entry["chip_id"]))
        idx = entry["logic_id"]
        if idx in by_phy:
            return by_phy[idx]
        return order[idx] if 0 <= idx < len(order) else None

    cards = {}
    for entry in entries:
        index = entry["logic_id"]
        uuid = entry["uuid"]
        valid_uuid = _valid_uuid(uuid)
        d1 = find_dev(entry, devs1, phy1, order1)
        d2 = find_dev(entry, devs2, phy2, order2)
        d = d2 if d2 is not None else d1
        chip_key = (entry["npu_id"], entry["chip_id"]) if entry["npu_id"] is not None and entry["chip_id"] is not None else None
        if chip_key is None and d is not None and d["npu_id"] is not None and d["chip_id"] is not None:
            chip_key = (d["npu_id"], d["chip_id"])
            if uuid is not None:
                chip_to_uuid[chip_key] = uuid
        name = entry["name"] if entry["name"] not in _BAD_NAMES else (d["name"] if d else None)
        total = d["total_mib"] if d else None
        used = d["used_mib"] if d else None
        free = d["free_mib"] if d else None
        util = d["util"] if d else None
        healthy = (info_m is not None and info1 is not None and info2 is not None
                   and not entry["corrupt"] and valid_uuid and name not in _BAD_NAMES
                   and d1 is not None and d1["healthy"]
                   and d2 is not None and d2["healthy"]
                   and chip_key not in bad and None not in bad)
        if not valid_uuid:
            uuid = by_index[index]["uuid"] if index in by_index else None
        cards[index] = dict(index=index, uuid=uuid, name=name,
                            total_mib=total, used_mib=used, free_mib=free, util=util,
                            healthy=healthy)

    def processes(samples):
        result = {}
        for (npu_id, chip_id, pid), mem in samples.items():
            uuid = chip_to_uuid.get((npu_id, chip_id))
            if uuid is not None:
                result[uuid, pid] = result.get((uuid, pid), 0) + mem
        return result

    return _complete_cards(cards, by_index, by_uuid, processes(apps1), processes(apps2), {})


def parse_meminfo(text):
    values = {}
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0] in ("MemTotal:", "MemAvailable:"):
            values[fields[0]] = int(fields[1]) // 1024
    return dict(total_mib=values["MemTotal:"], available_mib=values["MemAvailable:"])


def parse_stat(cpu_line, ncores):
    # guest 与 guest_nice 已包含在 user 与 nice 里。
    ticks = list(map(int, cpu_line.split()[1:9]))
    return dict(ncores=ncores, ticks=sum(ticks), idle=sum(ticks[3:5]))


def cpu_sample(previous, current, busy_ema, alpha):
    elapsed = current["ticks"] - previous["ticks"]
    if elapsed > 0:
        busy = current["ncores"] * (1 - (current["idle"] - previous["idle"]) / elapsed)
        busy = min(current["ncores"], max(0, busy))
        busy_ema += alpha * (busy - busy_ema)
        return dict(ncores=current["ncores"], busy=busy, busy_ema=busy_ema)
    return dict(ncores=current["ncores"], busy_ema=busy_ema)
